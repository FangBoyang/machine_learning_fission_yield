"""Bounded posthoc repair: frozen entire energy response, free baseline/gain.

Warm-starts baseline from the already fitted both-GEF arm. All 147 target
labels are reused, without a split. This is a repair diagnostic, not a fresh
parameter-matched main experiment or independent energy validation.
"""
from pathlib import Path
import copy
import inspect
import json
import os
import sys
import argparse
ROOT=Path(__file__).resolve().parents[1]
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from torch import nn
from interpretability.two_input_edges import (
    load_model, FixedModel, tensor, shape_digest, numpy_core, numpy_edge,
    tree_value, tree_evaluate)
from run_modified_edge_study import grid, write_json, sha

SOURCE=ROOT/'pipeline/output/interpretability/two_input_compositional_20261020_01'
OUT=ROOT/'pipeline/output/interpretability/frozen_energy_repair_20261020_01'


class Readout(nn.Module):
    def __init__(self,baseline,normalize):
        super().__init__()
        self.baseline=copy.deepcopy(baseline)
        self.gain=nn.Parameter(tensor(1.))
        self.normalize=normalize

    def forward(self,ref,delta):
        raw=self.baseline(ref)[None,:]+self.gain*delta
        y=20*torch.nn.functional.softplus(raw)
        return 200*y/y.sum(-1,keepdim=True) if self.normalize else y


def numpy_repair(formula,z,e):
    z,e=np.broadcast_arrays(np.asarray(z,float),np.asarray(e,float))
    zs=z.ravel(); es=e.ravel()
    ref=np.column_stack([zs,np.full(zs.size,14.)])
    def unnormalized(zv,ev):
        r=np.column_stack([zv,np.full(zv.size,14.)])
        x=np.column_stack([zv,ev])
        u=numpy_core(formula['baseline'],r)+formula['gain']*(
            numpy_core(formula['energy'],x)-numpy_core(formula['energy'],r))
        return 20*np.logaddexp(0,u)
    y=unnormalized(zs,es)
    if formula['normalize']:
        eu,inverse=np.unique(es,return_inverse=True)
        ez,zz=np.meshgrid(eu,np.arange(23,72),indexing='ij')
        total=unnormalized(zz.ravel(),ez.ravel()).reshape(len(eu),49).sum(1)
        y=200*y/total[inverse]
    return y.reshape(z.shape)


def run(seed):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    folder=OUT/f'seed{seed}';folder.mkdir(exist_ok=False)
    target=pd.read_csv(SOURCE/'target.csv')
    dense=grid(np.linspace(0,14,141))
    initial,_=load_model(SOURCE/f'seed{seed}/both/selected.pth')
    sf=json.loads((SOURCE/f'seed{seed}/source/selected_edges.json').read_text())
    source=FixedModel('modified','modified',seed,formula=sf)
    ref=tensor(np.column_stack([np.arange(23,72),np.full(49,14.)]))
    def delta(frame):
        ze=tensor(frame[['Z','E']].to_numpy())
        anchor=torch.stack([ze[:,0],torch.full_like(ze[:,1],14.)],-1)
        with torch.no_grad():
            return (source.energy(ze)-source.energy(anchor)).reshape(-1,49).detach()
    dt,dd=delta(target),delta(dense)
    yt=tensor(target.Yield.to_numpy().reshape(3,49));scale=yt.max()
    rows=[]
    for normalize in [False,True]:
        name='fixed_energy_normalized' if normalize else 'fixed_energy_raw'
        dest=folder/name;dest.mkdir()
        model=Readout(initial.baseline,normalize)
        digest=shape_digest(model)
        source_digest=shape_digest(source)
        assert sum(p.numel() for p in model.parameters())==26
        def loss():
            p=model(ref,dt)/scale;y=yt/scale
            return (p-y).square().mean()+(p.clamp_min(1e-30).sqrt()-y.clamp_min(0).sqrt()).square().mean()
        history=[];best=float('inf');state=None
        def assess(step):
            nonlocal best,state
            with torch.no_grad():
                value=float(loss())
                rmse=float((model(ref,dt)-yt).square().mean().sqrt())
            if not np.isfinite(value+rmse):raise FloatingPointError(name)
            history.append(dict(step=step,loss=value,fit_rmse=rmse,gain=float(model.gain.detach())))
            if value<best:
                best=value;state=copy.deepcopy(model.state_dict())
            if step%500==0:print(seed,name,step,rmse,flush=True)
        assess(0)
        opt=torch.optim.Adam(model.parameters(),lr=.003)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1500,eta_min=.0001)
        for step in range(1,1501):
            opt.zero_grad();loss().backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step();sched.step()
            if step%25==0:assess(step)
        opt=torch.optim.LBFGS(model.parameters(),lr=.5,max_iter=10,history_size=30,
            line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12)
        for k in range(60):
            def closure():
                opt.zero_grad();l=loss();l.backward();return l
            opt.step(closure);assess(1501+k)
        model.load_state_dict(state)
        assert shape_digest(model)==digest and shape_digest(source)==source_digest
        with torch.no_grad():
            p=model(ref,dt).numpy();y=model(ref,dd).numpy()
        formula=dict(format='frozen_energy_repair_v1',baseline=model.baseline.export(),
            energy=source.energy.export(),gain=float(model.gain.detach()),normalize=normalize,
            features=['(Z-47)/24','(E-7)/7'],charge_support=[23,71],normalization_total=200)
        prediction=numpy_repair(formula,dense.Z,dense.E)
        np.testing.assert_allclose(prediction,y.ravel(),atol=1e-9,rtol=1e-9)
        if normalize:
            np.testing.assert_allclose(y.sum(1),200,atol=1e-10,rtol=0)
        row=dict(seed=seed,arm=name,parameters=26,fit_rmse=float(np.sqrt(np.mean((p-yt.numpy())**2))),
            total_min=float(y.sum(1).min()),total_max=float(y.sum(1).max()),
            gain=formula['gain'],frozen_shapes_unchanged=True,
            numpy_max_error=float(abs(prediction-y.ravel()).max()),
            warm_start='baseline from prior both-GEF target model; source energy response fully restored and frozen')
        write_json(dest/'formula.json',formula)
        torch.save(dict(state=model.state_dict(),source_formula=sf,metadata=row),dest/'selected.pth')
        fresh=Readout(initial.baseline,normalize)
        fresh.load_state_dict(torch.load(dest/'selected.pth',weights_only=False)['state'])
        with torch.no_grad():torch.testing.assert_close(fresh(ref,dd),tensor(y),atol=0,rtol=0)
        code='import json\nfrom pathlib import Path\nimport numpy as np\n\n'
        code+='\n\n'.join(inspect.getsource(f) for f in [tree_value,tree_evaluate,numpy_edge,numpy_core,numpy_repair])
        code+="\nFORMULA=json.loads(Path(__file__).with_name('formula.json').read_text())\ndef yield_ze(Z,E):\n    return numpy_repair(FORMULA,Z,E)\n"
        (dest/'formula_numpy.py').write_text(code,encoding='utf-8')
        pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
        target.assign(prediction=p.ravel()).to_csv(dest/'target_predictions.csv',index=False)
        dense.assign(prediction=y.ravel()).to_csv(dest/'dense_predictions.csv',index=False)
        write_json(dest/'metrics.json',row);rows.append(row)
        print('REPAIR '+json.dumps(row),flush=True)
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    write_json(folder/'status.json',dict(status='complete',source_run=str(SOURCE),seed=seed,
        target_rows=147,target_holdout=0,steps=1500,lbfgs_outer=60,
        code_sha256=sha(Path(__file__)),source_checkpoint_sha256=sha(SOURCE/f'seed{seed}/both/selected.pth')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=[1,2,3])
    run(p.parse_args().seed)
