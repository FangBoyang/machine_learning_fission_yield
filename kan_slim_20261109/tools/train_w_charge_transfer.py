"""Matched scratch and GEF-warm-start two-input KAN training and pruning."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.charge_pilot import (aggregate_charge, prepare_arrays, make_model,
    fit_model, snapshot, metrics, choose_node_to_remove, prune_hidden, save_checkpoint,
    load_checkpoint, predict, sha256)


def state_digest(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        h.update(name.encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def encode(frame,transform):
    lower,upper=np.array(transform['lower']),np.array(transform['upper'])
    x=2*(frame[['Z','E']].to_numpy()-lower)/(upper-lower)-1
    y=(frame.Yield.to_numpy()/transform['yield_scale'])**transform['power']
    return torch.tensor(x,dtype=torch.float64),torch.tensor(y[:,None],dtype=torch.float64)


def run(folder,seeds,adam_steps,lbfgs_steps):
    folder.mkdir(parents=True,exist_ok=False)
    paths=dict(target=ROOT/'pipeline/output/interpretability/w_charge_pilot_20261018_01/charge_data.csv',
               gef=ROOT/'pipeline/output/interpretability/quant_20261018_01/predictions/w1_gef_isomer__gef.csv',
               raw_gef=ROOT/'data/GEF_isomer_merged.csv')
    inputs={str(p.relative_to(ROOT)):sha256(p) for p in paths.values()}
    frame=pd.read_csv(paths['target'])
    x,y,training,transform=prepare_arrays(frame)
    raw_gef=pd.read_csv(paths['gef'])
    np.testing.assert_allclose(raw_gef.sort_values('row_id').Yield_ref,pd.read_csv(paths['raw_gef']).Yield,atol=0,rtol=0)
    gef=aggregate_charge(raw_gef,source='GEF')
    gx,gy=encode(gef,transform)
    assert np.max(np.abs(gx.numpy())) <= 1+1e-8
    frame.to_csv(folder/'target_charge_data.csv',index=False)
    gef.to_csv(folder/'gef_charge_data.csv',index=False)
    frozen_hash=hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()+training.tobytes()).hexdigest()
    np.savez(folder/'frozen_target_arrays.npz',x=x.numpy(),y=y.numpy(),training=training)
    source_folder=folder/'source_snapshot';source_folder.mkdir()
    for p in [Path(__file__),ROOT/'pipeline/src/interpretability/charge_pilot.py']:
        shutil.copy2(p,source_folder/p.name)
    manifest=dict(status='running',seeds=seeds,inputs=inputs,transform=transform,
        target_samples=len(frame),gef_samples=len(gef),training_samples=int(training.sum()),
        validation_samples=int((~training).sum()),frozen_target_hash=frozen_hash,
        starting_width=[2,6,1],grids=[24,12],primary_comparison_hidden=2,secondary_comparison_hidden=3,
        target_adam_steps=adam_steps,target_lbfgs_steps=lbfgs_steps,
        pretraining_selection='GEF training loss only; no JENDL targets',
        target_selection='same validation set and budgets in both arms; not an independent test',
        initial_state_checks=[],completed=[])
    def write():
        (folder/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    write();all_scores=[];all_predictions=[]
    try:
        for seed in seeds:
            initial=snapshot(make_model(6,[24,12],seed))
            initial_hash=state_digest(initial)
            for arm in ['scratch','gef']:
                out=folder/f'seed{seed}'/arm;out.mkdir(parents=True)
                model=make_model(6,[24,12],seed);model.load_state_dict(initial)
                assert state_digest(snapshot(model))==initial_hash
                history=[]
                if arm=='gef':
                    fit_model(model,gx,gy,np.ones(len(gef),dtype=bool),transform,
                              adam_steps=adam_steps,lbfgs_steps=lbfgs_steps,monitor='training',
                              label=f'seed{seed}_gef_pretraining',history=history)
                    prehash=state_digest(snapshot(model))
                    save_checkpoint(out/'gef_pretrained_h6.pth',model,transform,dict(seed=seed,arm=arm,stage='GEF pretraining'))
                    assert prehash!=initial_hash
                    start_hash=prehash
                else:
                    start_hash=initial_hash
                save_checkpoint(out/'target_initial_h6.pth',model,transform,dict(seed=seed,arm=arm,stage='target initialization'))
                check=dict(seed=seed,arm=arm,random_initial_hash=initial_hash,target_start_hash=start_hash,
                           frozen_target_hash=frozen_hash,gef_pretrained=(arm=='gef'))
                manifest['initial_state_checks'].append(check);write()
                def record(stage,kind,**extra):
                    score,prediction=metrics(model,frame,x,transform)
                    score.update(seed=seed,arm=arm,stage=stage,kind=kind,**extra)
                    save_checkpoint(out/f'{stage}.pth',model,transform,score)
                    all_scores.append(score)
                    pred=frame[['Z','E','Yield','split']].copy()
                    pred['prediction']=prediction;pred['seed']=seed;pred['arm']=arm;pred['stage']=stage
                    all_predictions.append(pred)
                    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
                    pd.DataFrame(all_scores).to_csv(folder/'metrics.csv',index=False)
                    pd.concat(all_predictions,ignore_index=True).to_csv(folder/'predictions.csv',index=False)
                    print(json.dumps(score),flush=True)
                fit_model(model,x,y,training,transform,adam_steps=adam_steps,lbfgs_steps=lbfgs_steps,
                          label=f'seed{seed}_{arm}_dense',history=history)
                record('dense_h6','dense')
                fit_model(model,x,y,training,transform,adam_steps=adam_steps//2,lbfgs_steps=lbfgs_steps//2,
                          penalty=1e-4,label=f'seed{seed}_{arm}_sparse',history=history)
                record('sparse_h6','sparse')
                original_nodes=list(range(6))
                for remaining in range(5,0,-1):
                    loss,node,shift=choose_node_to_remove(model,x[training],y[training])
                    keep=[i for i in range(model.width_in[1]) if i!=node]
                    original_nodes=[original_nodes[i] for i in keep]
                    model=prune_hidden(model,keep)
                    with torch.no_grad():model.node_bias[1][0].add_(shift)
                    before,_=metrics(model,frame,x,transform)
                    fit_model(model,x,y,training,transform,adam_steps=adam_steps//2,lbfgs_steps=lbfgs_steps//2,
                              label=f'seed{seed}_{arm}_h{remaining}',history=history)
                    record(f'pruned_h{remaining}','pruning',original_hidden_ids=json.dumps(original_nodes),
                           before_finetune_validation_rmse=before['validation_rmse'])
                manifest['completed'].append(dict(seed=seed,arm=arm));write()
        scores=pd.DataFrame(all_scores)
        paired=scores[scores.kind.ne('sparse')].pivot(index=['seed','hidden'],columns='arm',values=['validation_rmse','d3_rmse','max_total_relative_error'])
        paired.columns=['_'.join(c) for c in paired.columns]
        for metric in ['validation_rmse','d3_rmse','max_total_relative_error']:
            paired[metric+'_gef_minus_scratch']=paired[metric+'_gef']-paired[metric+'_scratch']
        paired.reset_index().to_csv(folder/'paired_metrics.csv',index=False)
        reload_error=0.
        for seed in seeds:
            for arm in ['scratch','gef']:
                for hidden in [2,3]:
                    model,saved=load_checkpoint(folder/f'seed{seed}'/arm/f'pruned_h{hidden}.pth')
                    p,_=predict(model,x,transform)
                    f=pd.concat(all_predictions,ignore_index=True)
                    expected=f[(f.seed==seed)&(f.arm==arm)&(f.stage==f'pruned_h{hidden}')].prediction.to_numpy()
                    reload_error=max(reload_error,float(np.max(np.abs(p-expected))))
        assert reload_error<1e-12
        assert all(sha256(ROOT/p)==h for p,h in inputs.items())
        manifest.update(status='complete',reload_max_error=reload_error,
            checks=['identical random initial state per seed','identical target arrays/transforms/splits/budgets',
                    'GEF pretraining selected on GEF only','matched hidden-node comparisons',
                    'checkpoint reload equality','source hashes unchanged'])
        write()
    except Exception as error:
        manifest.update(status='failed',error=repr(error));write();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    parser.add_argument('--adam-steps',type=int,default=1000)
    parser.add_argument('--lbfgs-steps',type=int,default=50)
    args=parser.parse_args()
    if Path(args.run_id).name!=args.run_id or any(c in args.run_id for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    run(ROOT/'pipeline/output/interpretability'/args.run_id,args.seeds,args.adam_steps,args.lbfgs_steps)
