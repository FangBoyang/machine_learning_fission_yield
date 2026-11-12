"""Extract complete analytic charge formulas from learned KAN edge functions.

All fitted targets are queries to the saved numerical network or its edges.
Reference yields are used only for reporting. Every active edge is replaced;
no B-spline remains in the exported executable formula.
"""
from __future__ import annotations
import copy
import json
import shutil
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .charge_pilot import load_checkpoint, predict, prepare_arrays, d3_values, sha256
from .symbolic import fit_univariate, evaluate, fidelity, expression


def native_samples(model,x,n=301):
    model.save_act=True
    with torch.no_grad():
        model(x)
        acts=[v.detach().clone() for v in model.acts]
    records=[]
    for layer in range(2):
        for i in range(model.width_in[layer]):
            for j in range(model.width_in[layer+1]):
                if float(model.act_fun[layer].mask[i,j])==0:
                    continue
                grid=torch.linspace(float(acts[layer][:,i].min()),float(acts[layer][:,i].max()),n,dtype=torch.float64)
                query=acts[layer][:1].repeat(n,1);query[:,i]=grid
                with torch.no_grad():
                    values=model.act_fun[layer](query)[2][:,j,i].numpy()
                records.append(dict(layer=layer,input=i,output=j,x=grid.numpy(),y=values))
    model.save_act=False
    return records


class AnalyticEdge(torch.nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.spec=copy.deepcopy(spec)
        if spec['kind']=='sum':
            self.terms=torch.nn.ModuleList([AnalyticEdge(term) for term in spec['terms']])
            return
        self.coefficients=torch.nn.Parameter(torch.tensor(spec['coefficients'],dtype=torch.float64))
        self.parameters_=torch.nn.Parameter(torch.tensor(spec['parameters'],dtype=torch.float64))
    def forward(self,x):
        if self.spec['kind']=='sum':return sum(term(x) for term in self.terms)
        s=self.spec;t=(x-s['center'])/s['scale'];p=self.parameters_
        values=[t**i for i in range(int(s['degree'])+1)]
        kind=s['kind']
        if kind=='harmonic':values += [torch.sin(p[0]*t),torch.cos(p[0]*t)]
        elif kind in ('gaussian','tanh','lorentzian'):
            u=(t-p[0])/p[1]
            values += [torch.exp(-u*u) if kind=='gaussian' else torch.tanh(u) if kind=='tanh' else 1/(1+u*u)]
        elif kind=='gaussian_sum':values += [torch.exp(-((t-c)/w)**2) for c,w in zip(p[::2],p[1::2])]
        elif kind=='harmonic_gaussian':
            values += [torch.sin(p[0]*t),torch.cos(p[0]*t),torch.exp(-((t-p[1])/p[2])**2)]
        return torch.stack(values,dim=-1)@self.coefficients
    def project(self):
        if self.spec['kind']=='sum':
            for term in self.terms:term.project()
            return
        with torch.no_grad():
            p=self.parameters_;kind=self.spec['kind']
            if kind in ('harmonic','harmonic_gaussian'):p[0].clamp_(.1,100.)
            if kind in ('gaussian','tanh','lorentzian'):p[1].clamp_(.015,5.)
            if kind=='gaussian_sum':p[1::2].clamp_(.015,5.)
            if kind=='harmonic_gaussian':p[2].clamp_(.015,5.)
    def export(self):
        s=copy.deepcopy(self.spec)
        if s['kind']=='sum':
            s['terms']=[term.export() for term in self.terms]
            return s
        s['coefficients']=self.coefficients.detach().numpy().tolist()
        s['parameters']=self.parameters_.detach().numpy().tolist()
        return s


class AnalyticKAN(torch.nn.Module):
    def __init__(self,specs,affines,hidden):
        super().__init__();self.hidden=int(hidden)
        self.edges=torch.nn.ModuleDict({key:AnalyticEdge(spec) for key,spec in specs.items()})
        self.affines=torch.nn.ParameterDict({name:torch.nn.Parameter(torch.tensor(value,dtype=torch.float64))
                                            for name,value in affines.items()})
    def forward(self,x):
        h=torch.stack([self.edges[f'L0_I0_O{j}'](x[:,0])+self.edges[f'L0_I1_O{j}'](x[:,1])
                       for j in range(self.hidden)],dim=1)
        h=h*self.affines['hidden_scale']+self.affines['hidden_bias']
        y=sum(self.edges[f'L1_I{j}_O0'](h[:,j]) for j in range(self.hidden))
        return y*self.affines['output_scale'][0]+self.affines['output_bias'][0]
    def export(self,transform):
        return dict(hidden=self.hidden,transform=transform,
                    edges={key:edge.export() for key,edge in self.edges.items()},
                    affines={key:value.detach().numpy().tolist() for key,value in self.affines.items()})


def evaluate_formula(formula,z,e,physical=True):
    z,e=np.broadcast_arrays(np.asarray(z,float),np.asarray(e,float));shape=z.shape
    transform=formula['transform'];lo=np.array(transform['lower']);hi=np.array(transform['upper'])
    x=2*(np.column_stack([z.ravel(),e.ravel()])-lo)/(hi-lo)-1
    a=formula['affines'];s=formula['edges']
    hidden=[a['hidden_scale'][j]*(evaluate(s[f'L0_I0_O{j}'],x[:,0])+evaluate(s[f'L0_I1_O{j}'],x[:,1]))+a['hidden_bias'][j]
            for j in range(formula['hidden'])]
    result=a['output_scale'][0]*sum(evaluate(s[f'L1_I{j}_O0'],h) for j,h in enumerate(hidden))+a['output_bias'][0]
    if physical:result=transform['yield_scale']*np.maximum(result,0)**(1/transform['power'])
    return result.reshape(shape)


def export_standalone(folder,formula):
    # Only NumPy and the adjacent JSON are required; no project module, torch,
    # KAN package, checkpoint or spline library is loaded by this evaluator.
    source='''"""Complete elementary-function formula, extracted from KAN edges."""
import json
from pathlib import Path
import numpy as np
FORMULA=json.loads(Path(__file__).with_name('formula.json').read_text(encoding='utf-8'))
def edge(s,x):
    if s['kind']=='sum':return sum(edge(term,x) for term in s['terms'])
    t=(x-s['center'])/s['scale'];p=s['parameters'];k=s['kind']
    v=[t**i for i in range(s['degree']+1)]
    if k=='harmonic':v += [np.sin(p[0]*t),np.cos(p[0]*t)]
    elif k in ('gaussian','tanh','lorentzian'):
        u=(t-p[0])/p[1]
        v += [np.exp(-u*u) if k=='gaussian' else np.tanh(u) if k=='tanh' else 1/(1+u*u)]
    elif k=='gaussian_sum':v += [np.exp(-((t-c)/w)**2) for c,w in zip(p[::2],p[1::2])]
    elif k=='harmonic_gaussian':v += [np.sin(p[0]*t),np.cos(p[0]*t),np.exp(-((t-p[1])/p[2])**2)]
    return sum(c*w for c,w in zip(s['coefficients'],v))
def yield_ze(Z,E):
    Z,E=np.broadcast_arrays(np.asarray(Z,float),np.asarray(E,float));f=FORMULA;t=f['transform'];a=f['affines'];s=f['edges']
    z=2*(Z-t['lower'][0])/(t['upper'][0]-t['lower'][0])-1
    e=2*(E-t['lower'][1])/(t['upper'][1]-t['lower'][1])-1
    h=[a['hidden_scale'][j]*(edge(s[f'L0_I0_O{j}'],z)+edge(s[f'L0_I1_O{j}'],e))+a['hidden_bias'][j] for j in range(f['hidden'])]
    y=a['output_scale'][0]*sum(edge(s[f'L1_I{j}_O0'],v) for j,v in enumerate(h))+a['output_bias'][0]
    return t['yield_scale']*np.maximum(y,0)**(1/t['power'])
'''
    (folder/'formula_numpy.py').write_text(source,encoding='utf-8')
    import sympy as sp
    z,e=sp.symbols('Z E');tr=formula['transform'];a=formula['affines']
    zn=2*(z-tr['lower'][0])/(tr['upper'][0]-tr['lower'][0])-1
    en=2*(e-tr['lower'][1])/(tr['upper'][1]-tr['lower'][1])-1
    lines=['# Complete formula from learned KAN edges','',
           'All edge functions below are elementary expressions; no numerical spline remains.',
           'Constants shown here are rounded for readability. formula.json and formula_numpy.py use full precision.','']
    for j in range(formula['hidden']):
        for i,(variable,name) in enumerate([(zn,'Z'),(en,'E')]):
            ex=expression(formula['edges'][f'L0_I{i}_O{j}'],variable)
            lines.append(f'phi_{name}{j+1} = {sp.N(ex,7)}\n')
        ex=expression(formula['edges'][f'L1_I{j}_O0'],sp.Symbol(f'h{j+1}'))
        lines.append(f'psi_{j+1} = {sp.N(ex,7)}\n')
        lines.append(f'h{j+1} = {a["hidden_scale"][j]:.9g} * (phi_Z{j+1} + phi_E{j+1}) + {a["hidden_bias"][j]:.9g}\n')
    lines += [f'f = {a["output_scale"][0]:.9g} * ('+' + '.join(f'psi_{j+1}' for j in range(formula['hidden']))+f') + {a["output_bias"][0]:.9g}',
              f'Y(Z,E) = {tr["yield_scale"]:.12g} * max(f, 0) ** {1/tr["power"]:.12g}']
    (folder/'formula.md').write_text('\n'.join(lines),encoding='utf-8')


def extract(checkpoint,frame,folder,*,gaussian_terms=4,joint_steps=1500,calibration='training',residual_terms=0):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    model,saved=load_checkpoint(checkpoint);transform=saved['transform']
    x,target,training,actual_transform=prepare_arrays(frame)
    assert transform==actual_transform
    manifest=dict(status='running',checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
                  gaussian_terms=gaussian_terms,joint_steps=joint_steps,residual_terms=residual_terms,
                  fitting_targets='Native edge and native model queries only; no reference-yield gradient',
                  calibration=calibration,
                  source_hash=sha256(__file__))
    def write():
        (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    write();start=time.perf_counter()
    try:
        shutil.copy2(__file__,folder/'charge_formula_source.py')
        shutil.copy2(Path(__file__).with_name('symbolic.py'),folder/'symbolic_source.py')
        if calibration=='continuous':
            # Shifted noninteger Z queries plus synthetic energies, with no
            # reference labels. Original validation coordinates remain absent.
            z=23+(np.arange(257)+.31)*48/257
            coordinate=pd.MultiIndex.from_product([z,sorted(frame.E.unique())],names=['Z','E']).to_frame(index=False)
            rng=np.random.default_rng(142)
            extra=pd.DataFrame(dict(Z=rng.uniform(23,71,256),E=rng.uniform(0,14,256)))
            coordinate=pd.concat([coordinate,extra],ignore_index=True)
            lo,hi=np.array(transform['lower']),np.array(transform['upper'])
            synthetic=torch.tensor(2*(coordinate[['Z','E']].to_numpy()-lo)/(hi-lo)-1,dtype=torch.float64)
            tx=torch.cat([x[training],synthetic])
            samples=native_samples(model,tx)
        elif calibration=='training':
            tx=x[training];samples=native_samples(model,tx)
        else:raise ValueError('Unknown symbolic calibration design')
        pd.DataFrame(tx.numpy(),columns=['Z_norm','E_norm']).to_csv(folder/'teacher_calibration_inputs.csv',index=False)
        specs={};edge_rows=[]
        for record in samples:
            key=f'L{record["layer"]}_I{record["input"]}_O{record["output"]}'
            xx,yy=record['x'],record['y'];fit=np.arange(len(xx))%3!=1
            spec,candidates=fit_univariate(xx[fit],yy[fit],xx[~fit],yy[~fit],max_degree=5,
                max_frequency=80.,complexity_weight=1e-4,background_degree=1,
                gaussian_terms=gaussian_terms,harmonic_with_gaussian=True,
                max_condition_number=1e10,max_component_ratio=100.)
            terms=[spec];residual_history=[]
            for residual_index in range(residual_terms):
                before=fidelity(yy[~fit],evaluate(spec,xx[~fit]))
                if before['normalized_rmse']<=.012:break
                residual=yy-evaluate(spec,xx)
                term,alternatives=fit_univariate(xx[fit],residual[fit],xx[~fit],residual[~fit],
                    max_degree=3,max_frequency=80.,complexity_weight=1e-4,background_degree=0,
                    gaussian_terms=2,harmonic_with_gaussian=True,
                    max_condition_number=1e10,max_component_ratio=100.)
                proposed=dict(kind='sum',terms=terms+[term],complexity=sum(t['complexity'] for t in terms+[term]))
                after=fidelity(yy[~fit],evaluate(proposed,xx[~fit]))
                accepted=after['rmse']<.85*before['rmse']
                residual_history.append(dict(iteration=residual_index+1,accepted=accepted,
                    before=before,after=after,candidates=alternatives))
                if not accepted:break
                terms.append(term);spec=proposed
                spec['selection']=after
            (folder/f'{key}_residual_search.json').write_text(json.dumps(residual_history,indent=2),encoding='utf-8')
            specs[key]=spec
            (folder/f'{key}_candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
            edge_rows.append(dict(edge=key,kind=spec['kind'],complexity=spec['complexity'],
                                 initial_nrmse=spec['selection']['normalized_rmse']))
            print(json.dumps(dict(edge=key,kind=spec['kind'],nrmse=spec['selection']['normalized_rmse'])),flush=True)
        with torch.no_grad():
            affines=dict(hidden_scale=(model.node_scale[0]*model.subnode_scale[0]).numpy().tolist(),
                         hidden_bias=(model.node_bias[0]+model.node_scale[0]*model.subnode_bias[0]).numpy().tolist(),
                         output_scale=(model.node_scale[1]*model.subnode_scale[1]).numpy().tolist(),
                         output_bias=(model.node_bias[1]+model.node_scale[1]*model.subnode_bias[1]).numpy().tolist())
        analytic=AnalyticKAN(specs,affines,model.width_in[1])
        initial=analytic.export(transform)
        (folder/'formula_initial.json').write_text(json.dumps(initial,indent=2),encoding='utf-8')
        teacher_y,teacher_f=predict(model,x,transform)
        calibration_y,calibration_f=predict(model,tx,transform)
        tf=torch.tensor(calibration_f,dtype=torch.float64)
        ty=torch.tensor(calibration_y/transform['yield_scale'],dtype=torch.float64)
        edge_calibration={f'L{r["layer"]}_I{r["input"]}_O{r["output"]}':
                          (torch.tensor(r['x'][::3],dtype=torch.float64),torch.tensor(r['y'][::3],dtype=torch.float64))
                          for r in samples}
        loss_history=[];best=None;best_loss=float('inf')
        def objective():
            prediction=analytic(tx)
            loss=torch.mean((prediction-tf)**2)+torch.mean((prediction.clamp_min(0)**(1/transform['power'])-ty)**2)
            edge_loss=sum(torch.mean((analytic.edges[key](xx)-yy)**2) for key,(xx,yy) in edge_calibration.items())
            return loss+.02*edge_loss
        def keep(step):
            nonlocal best,best_loss
            with torch.no_grad():loss=float(objective())
            loss_history.append(dict(step=step,teacher_objective=loss))
            if np.isfinite(loss) and loss<best_loss:
                best_loss=loss;best={k:v.detach().clone() for k,v in analytic.state_dict().items()}
        keep(0)
        optimizer=torch.optim.Adam(analytic.parameters(),lr=.002)
        for step in range(1,joint_steps+1):
            optimizer.zero_grad();loss=objective()
            if not torch.isfinite(loss):break
            loss.backward();torch.nn.utils.clip_grad_norm_(analytic.parameters(),2.);optimizer.step()
            for edge in analytic.edges.values():edge.project()
            if step%20==0:keep(step)
        analytic.load_state_dict(best)
        optimizer=torch.optim.LBFGS(analytic.parameters(),lr=.2,max_iter=10,history_size=20,line_search_fn='strong_wolfe',tolerance_change=1e-12)
        for step in range(30):
            def closure():
                optimizer.zero_grad();loss=objective();loss.backward();return loss
            optimizer.step(closure)
            for edge in analytic.edges.values():edge.project()
            keep(joint_steps+step+1)
        analytic.load_state_dict(best)
        formula=analytic.export(transform)
        (folder/'formula.json').write_text(json.dumps(formula,indent=2),encoding='utf-8')
        export_standalone(folder,formula)
        pd.DataFrame(loss_history).to_csv(folder/'joint_history.csv',index=False)
        prediction=evaluate_formula(formula,frame.Z,frame.E)
        with torch.no_grad():
            direct=transform['yield_scale']*analytic(x).clamp_min(0).numpy()**(1/transform['power'])
        np.testing.assert_allclose(prediction,direct,atol=1e-10,rtol=1e-10)
        # Edge assessment points are disjoint from the final joint edge grid.
        for r,row in zip(samples,edge_rows):
            index=np.arange(len(r['x']))%3==1
            row['final_nrmse']=fidelity(r['y'][index],evaluate(formula['edges'][row['edge']],r['x'][index]))['normalized_rmse']
        pd.DataFrame(edge_rows).to_csv(folder/'edge_fits.csv',index=False)
        scores={}
        for label,mask in [('train',training),('validation',~training),('all',np.ones(len(frame),bool))]:
            scores[label+'_teacher']=fidelity(teacher_y[mask],prediction[mask])
            scores[label+'_reference_rmse']=float(np.sqrt(np.mean((prediction[mask]-frame.Yield.to_numpy()[mask])**2)))
        dense=pd.MultiIndex.from_product([np.arange(23,72),np.linspace(.1,13.9,31)],names=['Z','E']).to_frame(index=False)
        lo,hi=np.array(transform['lower']),np.array(transform['upper'])
        dx=torch.tensor(2*(dense[['Z','E']].to_numpy()-lo)/(hi-lo)-1,dtype=torch.float64)
        dense_teacher,_=predict(model,dx,transform)
        scores['continuous_energy_teacher']=fidelity(dense_teacher,evaluate_formula(formula,dense.Z,dense.E))
        scores['d3_teacher_rmse']=float(np.sqrt(np.mean((d3_values(frame,prediction).D3-d3_values(frame,teacher_y).D3)**2)))
        scores['d3_reference_rmse']=float(np.sqrt(np.mean((d3_values(frame,prediction).D3-d3_values(frame,frame.Yield).D3)**2)))
        scores['accepted_on_observed_support']=bool(scores['all_teacher']['normalized_rmse']<=.05 and scores['validation_teacher']['normalized_rmse']<=.05)
        output=frame.copy();output['teacher']=teacher_y;output['symbolic_initial']=evaluate_formula(initial,frame.Z,frame.E);output['symbolic']=prediction
        output.to_csv(folder/'predictions.csv',index=False)
        manifest.update(status='complete',scores=scores,edge_count=len(specs),
                        fitted_constants=sum(p.numel() for p in analytic.parameters()),
                        elapsed_seconds=time.perf_counter()-start,export_equality_max_error=float(np.max(np.abs(direct-prediction))))
        write();print(json.dumps(dict(folder=str(folder),scores=scores)),flush=True)
    except Exception as error:
        manifest.update(status='failed',error=repr(error));write();raise
    return manifest
