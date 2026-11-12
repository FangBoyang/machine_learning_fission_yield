"""One bounded source-resolution correction after the unrestricted trial failed."""
from pathlib import Path
from argparse import ArgumentParser,Namespace
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.split_grid_source import SplitGridSource
from interpretability.modified_edges import AnchoredModel,compile_exact,save_model,load_model,export_standalone,numpy_predict
from interpretability.gef_guided import metrics,diagnostics
from probe_modified_edge_failures import FrozenEnergy
from run_modified_edge_study import train,predict,grid,write_json,sha,compact_probe


def run(seed,run_id):
    out=ROOT/'pipeline/output/interpretability'/run_id;out.mkdir(exist_ok=False)
    original=ROOT/f'pipeline/output/interpretability/modified_edge_transfer_s{seed}_20261019_01'
    target=pd.read_csv(original/'target.csv');gef=pd.read_csv(original/'source.csv')
    args=Namespace(steps=3000,lbfgs=60,refine_steps=3000,refine_lbfgs=60)
    info=dict(status='running',seed=seed,change='first-layer energy spline intervals 24 -> 3; charge remains 24; hidden layers remain grid 5',
        reason='post-hoc diagnostic repair, not an independent preregistered test',
        source_holdout_energies=[4.,10.],all_147_targets=True,arms=['both','fixed_energy'],
        code_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'pipeline/src/interpretability/split_grid_source.py',
            ROOT/'pipeline/src/interpretability/modified_edges.py',ROOT/'tools/probe_modified_edge_failures.py']})
    write=lambda:write_json(out/'manifest.json',info)
    write();start=time.perf_counter()
    try:
        held=np.isclose(gef.E,4.,atol=1e-6)|np.isclose(gef.E,10.,atol=1e-6)
        model=SplitGridSource(seed)
        selected,_=train(model,gef.loc[~held].reset_index(drop=True),out/'source_holdout',args,f's{seed}/split_holdout',source=True)
        gp=predict(model,gef)
        hr=dict(**selected,**metrics(gef,gp,{'training':~held,'heldout':held}),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        write_json(out/'source_holdout/metrics.json',hr)
        gef.assign(prediction=gp,heldout=held).to_csv(out/'source_holdout/predictions.csv',index=False)
        torch.save(dict(config=model.config,state=model.state_dict()),out/'source_holdout/selected.pth')
        print('SPLIT_HOLDOUT '+json.dumps(hr),flush=True)
        source=SplitGridSource(seed)
        selected,_=train(source,gef,out/'source',args,f's{seed}/split_source',source=True)
        torch.save(dict(config=source.config,state=source.state_dict()),out/'source/selected.pth')
        source_metrics=dict(**selected,**metrics(gef,predict(source,gef),{'fit':np.ones(441,bool)}),
            trainable_parameters=sum(p.numel() for p in source.parameters() if p.requires_grad))
        write_json(out/'source/metrics.json',source_metrics)
        f=compile_exact(source);write_json(out/'source/exact_edges.json',f)
        dense=grid(np.linspace(0,14,141));dense['prediction']=predict(source,dense)
        dense.to_csv(out/'source/dense_predictions.csv',index=False)
        exact=AnchoredModel('modified','modified',seed,f)
        err=float(np.max(abs(predict(exact,dense)-dense.prediction)))
        assert err<1e-8
        write_json(out/'source/replacement_audit.json',dict(max_error=err))
        compact=compact_probe(source,gef,out/'source/compact')
        rows=[]
        for arm in ['both','fixed_energy']:
            m=AnchoredModel('modified','modified',seed,f) if arm=='both' else FrozenEnergy(source,seed)
            selected,baseline=train(m,target,out/arm,args,f's{seed}/split_{arm}')
            yp=predict(m,target)
            row=dict(seed=seed,arm=arm,**selected,**metrics(target,yp,{'fit':np.ones(147,bool)}),
                trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),baseline_rmse=baseline['fit_rmse'])
            q=grid(np.linspace(0,14,141));q['prediction']=predict(m,q)
            q.to_csv(out/arm/'dense_predictions.csv',index=False)
            target.assign(prediction=yp).to_csv(out/arm/'target_predictions.csv',index=False)
            pd.DataFrame(diagnostics(target,yp)).to_csv(out/arm/'diagnostics.csv',index=False)
            total=q.groupby('E').prediction.sum()
            row.update(total_min=float(total.min()),total_max=float(total.max()),total_rms_deviation_200=float(np.sqrt(np.mean((total-200)**2))))
            if arm=='both':
                save_model(out/arm/'selected.pth',m,row);export_standalone(out/arm,m.export())
                loaded,_=load_model(out/arm/'selected.pth')
                np.testing.assert_array_equal(predict(loaded,q),q.prediction)
                np.testing.assert_allclose(numpy_predict(m.export(),q.Z,q.E),q.prediction,atol=1e-8,rtol=1e-9)
            else:
                row['gain']=float(m.gain.detach())
                torch.save(dict(state=m.state_dict(),source_config=source.config,seed=seed,metadata=row),out/arm/'selected.pth')
                loaded=FrozenEnergy(SplitGridSource(**source.config),seed)
                loaded.load_state_dict(torch.load(out/arm/'selected.pth',weights_only=False)['state'])
                np.testing.assert_array_equal(predict(loaded,q),q.prediction)
            rows.append(row);write_json(out/arm/'metrics.json',row)
            print('SPLIT_TARGET '+json.dumps(row),flush=True)
        assert all(sha(ROOT/p)==h for p,h in info['code_hashes'].items())
        info.update(status='complete',elapsed_seconds=time.perf_counter()-start,source_holdout=hr,
                    source_fit=source_metrics,compact=compact,targets=rows);write()
    except Exception as e:
        info.update(status='failed',error=repr(e));write();raise


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True);p.add_argument('--run-id',required=True)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);run(a.seed,a.run_id)
