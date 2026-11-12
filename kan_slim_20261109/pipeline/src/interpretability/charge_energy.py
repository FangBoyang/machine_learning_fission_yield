"""Energy formulas derived from frozen KAN edges, anchored at thermal energy."""
from __future__ import annotations
import copy
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .charge_pilot import load_checkpoint,predict,sha256
from .charge_formula import AnalyticEdge
from .symbolic import fit_univariate,evaluate,fidelity,expression


def hidden_origin(model,z):
    query=torch.column_stack([z,torch.full_like(z,-1.)])
    with torch.no_grad():
        first=model.act_fun[0](query)[2].sum(dim=2)
        return (first*model.subnode_scale[0]+model.subnode_bias[0])*model.node_scale[0]+model.node_bias[0]


def tail(model,hidden):
    value=model.act_fun[1](hidden)[2].sum(dim=2)
    value=(value*model.subnode_scale[1]+model.subnode_bias[1])*model.node_scale[1]+model.node_bias[1]
    return value[:,0]


def native_shifts(model,energy):
    query=torch.column_stack([torch.zeros_like(energy),energy])
    baseline=torch.tensor([[0.,-1.]],dtype=torch.float64)
    with torch.no_grad():
        edges=model.act_fun[0](query)[2][:,:,1]
        origin=model.act_fun[0](baseline)[2][0,:,1]
        scale=model.node_scale[0]*model.subnode_scale[0]
        return (edges-origin)*scale


class EnergyFormula(torch.nn.Module):
    def __init__(self,model,specs):
        super().__init__();self.native=model
        for p in model.parameters():p.requires_grad_(False)
        self.edges=torch.nn.ModuleList([AnalyticEdge(spec) for spec in specs])
    def shifts(self,e):
        scale=self.native.node_scale[0]*self.native.subnode_scale[0]
        return torch.stack([edge(e)-edge(torch.full_like(e,-1.)) for edge in self.edges],dim=1)*scale
    def forward(self,h0,e):return tail(self.native,h0+self.shifts(e))


def numpy_shifts(spec,e):
    e=np.asarray(e,float).reshape(-1)
    return np.column_stack([(evaluate(edge,e)-evaluate(edge,np.array([-1.]))[0])*scale
                            for edge,scale in zip(spec['energy_edges'],spec['hidden_scale'])])


def section_yield(spec,z,energy):
    energy=np.asarray(energy,float);shape=energy.shape
    e=2*(energy.ravel()-spec['lower_energy'])/(spec['upper_energy']-spec['lower_energy'])-1
    section=spec['sections'][str(int(z))]
    h=np.array(section['hidden_origin'])[None,:]+numpy_shifts(spec,e)
    raw=spec['output_scale']*sum(evaluate(edge,h[:,j]) for j,edge in enumerate(section['output_edges']))+section.get('output_bias',spec['output_bias'])
    return (spec['yield_scale']*np.maximum(raw,0)**2).reshape(shape)


def export_numpy(folder):
    source='''"""Fixed-Z energy formulas from learned edge functions; NumPy only."""
import json
from pathlib import Path
import numpy as np
SPEC=json.loads(Path(__file__).with_name('energy_formula.json').read_text(encoding='utf-8'))
def edge(s,x):
    t=(x-s['center'])/s['scale'];p=s['parameters'];k=s['kind']
    v=[t**i for i in range(s['degree']+1)]
    if k=='harmonic':v += [np.sin(p[0]*t),np.cos(p[0]*t)]
    elif k in ('gaussian','tanh','lorentzian'):
        u=(t-p[0])/p[1];v += [np.exp(-u*u) if k=='gaussian' else np.tanh(u) if k=='tanh' else 1/(1+u*u)]
    elif k=='gaussian_sum':v += [np.exp(-((t-c)/w)**2) for c,w in zip(p[::2],p[1::2])]
    elif k=='harmonic_gaussian':v += [np.sin(p[0]*t),np.cos(p[0]*t),np.exp(-((t-p[1])/p[2])**2)]
    return sum(c*v for c,v in zip(s['coefficients'],v))
def yield_at_z(Z,E):
    Z,E=np.broadcast_arrays(np.asarray(Z),np.asarray(E,float));result=np.empty(Z.shape)
    if np.any(Z!=np.round(Z)):raise ValueError('Only exported integer-Z sections are supported')
    for z in np.unique(Z):
        key=str(int(z))
        if key not in SPEC['sections']:raise ValueError('No formula for this Z')
        mask=Z==z;en=2*(E[mask]-SPEC['lower_energy'])/(SPEC['upper_energy']-SPEC['lower_energy'])-1
        s=SPEC['sections'][key]
        h=[v+scale*(edge(f,en)-edge(f,-1.)) for v,scale,f in zip(s['hidden_origin'],SPEC['hidden_scale'],SPEC['energy_edges'])]
        raw=SPEC['output_scale']*sum(edge(f,v) for f,v in zip(s['output_edges'],h))+s.get('output_bias',SPEC['output_bias'])
        result[mask]=SPEC['yield_scale']*np.maximum(raw,0)**2
    return result
'''
    (folder/'energy_formula_numpy.py').write_text(source,encoding='utf-8')


def extract_energy(checkpoint,folder,*,joint_steps=600,charges=(38,40,46,50,54,56)):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    model,saved=load_checkpoint(checkpoint);tr=saved['transform'];hidden=model.width_in[1]
    model.save_act=False
    energy=torch.linspace(-1,1,401,dtype=torch.float64)
    query=torch.column_stack([torch.zeros_like(energy),energy])
    with torch.no_grad():values=model.act_fun[0](query)[2][:,:,1].numpy()
    x=energy.numpy();fit=np.arange(len(x))%3!=1;specs=[];records=[]
    for j in range(hidden):
        y=values[:,j]-values[0,j]
        spec,candidates=fit_univariate(x[fit],y[fit],x[~fit],y[~fit],max_degree=5,max_frequency=40,
            complexity_weight=5e-4,gaussian_terms=2,harmonic_with_gaussian=True,max_condition_number=1e8,max_component_ratio=50.)
        specs.append(spec);records.append(dict(node=j,kind=spec['kind'],degree=spec['degree'],initial_nrmse=spec['selection']['normalized_rmse']))
        (folder/f'energy_edge_{j}_candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
    analytic=EnergyFormula(model,specs)
    # Original network is frozen; only energy-expression constants are fitted.
    ee=(np.arange(101)+.23)*2/101-1
    coordinates=np.array([(z,e) for z in np.linspace(-1,1,49) for e in ee])
    xx=torch.tensor(coordinates,dtype=torch.float64);h0=hidden_origin(model,xx[:,0])
    yy,ff=predict(model,xx,tr);tf=torch.tensor(ff,dtype=torch.float64);ty=torch.tensor(yy/tr['yield_scale'],dtype=torch.float64)
    params=[p for p in analytic.parameters() if p.requires_grad];optimizer=torch.optim.Adam(params,lr=.0015)
    best=None;best_loss=float('inf');history=[]
    def objective():
        value=analytic(h0,xx[:,1]);return (value-tf).square().mean()+(value.clamp_min(0).square()-ty).square().mean()
    def keep(step):
        nonlocal best,best_loss
        with torch.no_grad():loss=float(objective())
        history.append(dict(step=step,teacher_loss=loss))
        if np.isfinite(loss) and loss<best_loss:
            best_loss=loss;best=copy.deepcopy(analytic.edges.state_dict())
    keep(0)
    for step in range(1,joint_steps+1):
        optimizer.zero_grad();loss=objective();loss.backward();torch.nn.utils.clip_grad_norm_(params,2.);optimizer.step()
        for edge in analytic.edges:edge.project()
        if step%20==0:keep(step)
    analytic.edges.load_state_dict(best)
    optimizer=torch.optim.LBFGS(params,lr=.25,max_iter=10,line_search_fn='strong_wolfe',history_size=20)
    for step in range(20):
        def closure():optimizer.zero_grad();loss=objective();loss.backward();return loss
        optimizer.step(closure)
        for edge in analytic.edges:edge.project()
        keep(joint_steps+step+1)
    analytic.edges.load_state_dict(best)
    with torch.no_grad():
        hs=(model.node_scale[0]*model.subnode_scale[0]).numpy().tolist()
        outscale=float(model.node_scale[1][0]*model.subnode_scale[1][0]);outbias=float(model.node_bias[1][0]+model.node_scale[1][0]*model.subnode_bias[1][0])
    result=dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),hidden=hidden,
        lower_energy=tr['lower'][1],upper_energy=tr['upper'][1],yield_scale=tr['yield_scale'],
        energy_edges=[edge.export() for edge in analytic.edges],hidden_scale=hs,output_scale=outscale,output_bias=outbias,sections={})
    pd.DataFrame(history).to_csv(folder/'energy_joint_history.csv',index=False)
    # Energy-grid assessment points differ from the joint fit grid.
    assess_e=np.linspace(-1,1,282);assess_x=torch.tensor(np.array([(z,e) for z in np.linspace(-1,1,49) for e in assess_e]),dtype=torch.float64)
    original,raw=predict(model,assess_x,tr);ah=hidden_origin(model,assess_x[:,0])
    with torch.no_grad():approx=tr['yield_scale']*analytic(ah,assess_x[:,1]).clamp_min(0).numpy()**2
    energy_fidelity=fidelity(original,approx)
    physical_e=tr['lower'][1]+(assess_e+1)/2*(tr['upper'][1]-tr['lower'][1])
    curves=[];section_scores=[]
    with torch.no_grad():
        base_h=hidden_origin(model,torch.tensor([(z-47)/24 for z in charges],dtype=torch.float64)).numpy()
    for z,base in zip(charges,base_h):
        xsection=torch.tensor(np.column_stack([np.full(len(assess_e),(z-47)/24),assess_e]),dtype=torch.float64)
        native_y,_=predict(model,xsection,tr)
        true_hidden=base[None,:]+native_shifts(model,torch.tensor(assess_e,dtype=torch.float64)).numpy()
        proposed_hidden=base[None,:]+numpy_shifts(result,assess_e)
        outputs=[]
        for j in range(hidden):
            lo=min(true_hidden[:,j].min(),proposed_hidden[:,j].min());hi=max(true_hidden[:,j].max(),proposed_hidden[:,j].max())
            u=np.linspace(lo,hi,301);query=torch.tensor(np.tile(base,(len(u),1)),dtype=torch.float64);query[:,j]=torch.tensor(u)
            with torch.no_grad():y=model.act_fun[1](query)[2][:,0,j].numpy()
            k=np.arange(len(u))%3!=1
            spec,candidates=fit_univariate(u[k],y[k],u[~k],y[~k],max_degree=5,max_frequency=40,
                complexity_weight=1e-4,gaussian_terms=2,harmonic_with_gaussian=True,max_condition_number=1e8,max_component_ratio=50.)
            outputs.append(spec)
            (folder/f'Z{z}_output_{j}_candidates.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
        result['sections'][str(z)]=dict(hidden_origin=base.tolist(),output_edges=outputs)
        symbolic=section_yield(result,z,physical_e);score=fidelity(native_y,symbolic)
        score.update(Z=z,accepted=score['normalized_rmse']<=.05,output_constants=sum(len(s['parameters'])+len(s['coefficients']) for s in outputs))
        section_scores.append(score)
        curves.append(pd.DataFrame(dict(Z=z,E=physical_e,native=native_y,symbolic=symbolic)))
    for j,row in enumerate(records):
        actual=values[:,j]-values[0,j];p=evaluate(result['energy_edges'][j],x)-evaluate(result['energy_edges'][j],np.array([-1.]))[0]
        row['final_nrmse']=fidelity(actual,p)['normalized_rmse']
    pd.DataFrame(records).to_csv(folder/'energy_edge_fits.csv',index=False)
    pd.DataFrame(section_scores).to_csv(folder/'section_scores.csv',index=False)
    pd.concat(curves,ignore_index=True).to_csv(folder/'section_predictions.csv',index=False)
    (folder/'energy_formula.json').write_text(json.dumps(result,indent=2),encoding='utf-8');export_numpy(folder)
    import sympy as sp
    E=sp.Symbol('E');en=2*(E-tr['lower'][1])/(tr['upper'][1]-tr['lower'][1])-1
    lines=['# Energy formulas from frozen KAN edges','',
           'The six energy shifts are shared across Z. Output-edge formulas below are local to each listed Z.',
           'Acceptance and fidelity are in section_scores.csv. Rounded constants below; JSON uses full precision.','']
    for j,(s,scale) in enumerate(zip(result['energy_edges'],hs)):
        ex=scale*(expression(s,en)-expression(s,sp.Float(-1.)))
        lines.append(f'delta_h{j+1}(E) = {sp.N(ex,8)}\n')
    for z,section in result['sections'].items():
        lines += [f'## Z = {z}','']
        for j,(base,s) in enumerate(zip(section['hidden_origin'],section['output_edges'])):
            lines += [f'h{j+1} = {base:.10g} + delta_h{j+1}(E)\n',f'psi_{j+1}(u) = {sp.N(expression(s,sp.Symbol("u")),8)}\n']
        lines += [f'Y({z},E) = {tr["yield_scale"]:.12g} * max({outscale:.10g} * ('+' + '.join(f'psi_{j+1}(h{j+1})' for j in range(hidden))+f') + {outbias:.10g}, 0)**2','']
    (folder/'energy_formula.md').write_text('\n'.join(lines),encoding='utf-8')
    assert sha256(checkpoint)==result['checkpoint_sha256']
    manifest=dict(status='complete',checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
        scope='Energy functions and fixed-Z elementary sections; not a global elementary Y(Z,E)',
        teacher_only_fitting=True,energy_replacement_fidelity=energy_fidelity,
        energy_fitted_constants=sum(p.numel() for p in analytic.edges.parameters()),section_scores=section_scores,
        source_sha256=sha256(__file__))
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');shutil.copy2(__file__,folder/'charge_energy_source.py')
    print(json.dumps(manifest),flush=True)
    return manifest
