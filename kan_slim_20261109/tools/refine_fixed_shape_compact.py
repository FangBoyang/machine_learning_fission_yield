"""Bounded stage-one joint distillation; never uses the 147 target labels."""
from pathlib import Path
import argparse
import copy
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from torch import nn
from interpretability.fixed_shape_edges import PriorSource, FixedModel, features, tensor, numpy_predict, export_standalone
from interpretability.charge_depth import AnalyticDepthKAN
from interpretability.symbolic import fidelity, expression
from run_modified_edge_study import predict, grid, write_json, sha
from run_fixed_shape_study import OUT


class JointSource(nn.Module):
    def __init__(self, formula):
        super().__init__()
        specs={f'L{l}_I{i}_O{j}':s for l,layer in enumerate(formula['layers'])
               for j,row in enumerate(layer['specs']) for i,s in enumerate(row)}
        affines=[dict(scale=[1.]*len(layer['bias']),bias=layer['bias']) for layer in formula['layers']]
        self.core=AnalyticDepthKAN([3,4,2,1],specs,affines)

    def forward(self,x):
        return 20*torch.nn.functional.softplus(self.core(features(x)))

    def project(self):
        for edge in self.core.edges.values():edge.project()

    def export(self):
        layers=[]
        for l,(ni,no) in enumerate(zip([3,4,2],[4,2,1])):
            specs=[]
            for j in range(no):
                row=[]
                for i in range(ni):
                    s=self.core.edges[f'L{l}_I{i}_O{j}'].export()
                    s['coefficients']=(np.asarray(s['coefficients'])*float(self.core.scales[l][j].detach())).tolist()
                    row.append(s)
                specs.append(row)
            layers.append(dict(specs=specs,bias=self.core.biases[l].detach().tolist()))
        return dict(format='compact_fixed_edges_v1',width=[3,4,2,1],scale=20.,layers=layers,
            calibration='stage-one full-graph distillation from saved GEF source; zero target labels used')


def run(seed):
    folder=OUT/f'seed{seed}'/'source/joint_compact';folder.mkdir(exist_ok=False)
    source_path=folder.parent/'selected.pth'
    saved=torch.load(source_path,map_location='cpu',weights_only=False)
    teacher=PriorSource(**saved['config']);teacher.load_state_dict(saved['state'])
    initial=json.loads((folder.parent/'compact/formula.json').read_text())
    model=JointSource(initial)
    # Teacher queries are synthetic distillation samples, not new GEF labels.
    query=grid(np.linspace(0,14,57));x=tensor(query[['Z','E']].to_numpy())
    with torch.no_grad():truth=teacher(x).reshape(57,49)
    scale=float(truth.max());curve_scale=truth.std(0).clamp_min(.02*scale)
    d3=lambda y: y[:,:-3]-3*y[:,1:-2]+3*y[:,2:-1]-y[:,3:]
    dscale=d3(truth).square().mean().sqrt().clamp_min(.05*scale)
    protocol=dict(seed=seed,target_labels_used=0,teacher_queries=len(query),teacher_sha256=sha(source_path),
        initial_formula_sha256=sha(folder.parent/'compact/formula.json'),
        code_sha256=sha(Path(__file__)),adam_steps=2000,lbfgs_outer=60,
        objective='normalized point+sqrt error + .05 per-Z variation-scaled error + .01 D3 error',
        gate='same predeclared whole-graph/per-slice/six-energy-curve .05 and D3 .10; no relaxed gate',
        designation='bounded exploratory repair of failed local symbolic replacement; stage one only',status='running')
    write_json(folder/'protocol.json',protocol)
    best=None;score=float('inf');history=[];start=time.perf_counter()
    def objective():
        p=model(x).reshape(57,49)
        point=((p-truth)/scale).square().mean()+((p.clamp_min(1e-30)/scale).sqrt()-(truth/scale).sqrt()).square().mean()
        return point+.05*((p-truth)/curve_scale).square().mean()+.01*((d3(p)-d3(truth))/dscale).square().mean()
    def record(step):
        nonlocal best,score
        with torch.no_grad():
            value=float(objective());rmse=float((model(x).reshape(57,49)-truth).square().mean().sqrt())
        if np.isfinite(value) and value<score:score=value;best=copy.deepcopy(model.state_dict())
        history.append(dict(step=step,objective=value,teacher_rmse=rmse))
        if step%500==0:print('JOINT '+json.dumps(history[-1]),flush=True)
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2000,eta_min=.0001)
    record(0)
    for k in range(1,2001):
        opt.zero_grad();objective().backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step();model.project();sch.step()
        if k%25==0:record(k)
    model.load_state_dict(best)
    opt=torch.optim.LBFGS(model.parameters(),lr=.3,max_iter=10,history_size=30,
        line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12)
    for k in range(60):
        def closure():
            opt.zero_grad();v=objective();v.backward();return v
        opt.step(closure);model.project();record(2001+k)
    model.load_state_dict(best)
    formula=model.export();replacement=FixedModel('modified','modified',seed,formula)
    dense=grid(np.linspace(0,14,141));a=predict(teacher,dense).reshape(141,49);b=predict(replacement,dense).reshape(141,49)
    np.testing.assert_allclose(predict(model,dense),b.ravel(),atol=1e-8,rtol=1e-9)
    np.testing.assert_allclose(numpy_predict(replacement.export(),dense.Z,dense.E),b.ravel(),atol=1e-8,rtol=1e-9)
    checks=fidelity(a.ravel(),b.ravel())
    checks['max_energy_slice_nrmse']=float(np.max(np.sqrt(np.mean((b-a)**2,1))/np.maximum(a.std(1),.01)))
    checks['energy_curve_nrmse']=[float(np.sqrt(np.mean((b[:,z-23]-a[:,z-23])**2))/max(a[:,z-23].std(),.02*a.max())) for z in [38,40,46,50,54,56]]
    checks['d3_relative_error']=float(np.sqrt(np.mean((d3(b)-d3(a))**2))/max(np.sqrt(np.mean(d3(a)**2)),.01))
    checks['accepted']=bool(np.isfinite(b).all() and max(checks['normalized_rmse'],checks['max_energy_slice_nrmse'],*checks['energy_curve_nrmse'])<=.05 and checks['d3_relative_error']<=.10)
    checks['distillation_trainable_parameters']=sum(p.numel() for p in model.parameters())
    write_json(folder/'source_formula.json',formula);write_json(folder/'fidelity.json',checks)
    export_standalone(folder,replacement.export())
    torch.save(model.state_dict(),folder/'selected.pth')
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    dense.assign(source=a.ravel(),compact=b.ravel()).to_csv(folder/'predictions.csv',index=False)
    texts=[f'L{l}_I{i}_O{j} = '+str(expression(s)) for l,layer in enumerate(formula['layers']) for j,row in enumerate(layer['specs']) for i,s in enumerate(row)]
    (folder/'expressions.txt').write_text('\n\n'.join(texts),encoding='utf-8')
    protocol.update(status='complete',elapsed_seconds=time.perf_counter()-start,checks=checks)
    write_json(folder/'protocol.json',protocol)
    print('JOINT_COMPLETE '+json.dumps(checks),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run(a.seed)
