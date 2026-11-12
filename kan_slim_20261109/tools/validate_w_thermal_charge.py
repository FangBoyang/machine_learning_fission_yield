"""Audit actual checkpoints, exported formulas and the conditional AZ decision."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.thermal_charge import load_checkpoint,encode,edge_values,assess,d3
from interpretability.thermal_symbolic import evaluate,native_intervention
from interpretability.charge_pilot import sha256,snapshot
from interpretability.charge_depth import state_digest,folded_affines
from interpretability.symbolic import fidelity


def run(args):
    run=ROOT/'pipeline/output/interpretability'/args.run_id
    mf=json.loads((run/'manifest.json').read_text())
    assert mf['status']=='complete'
    for name in ['symbolic','symbolic_local_refined','analysis']:
        assert json.loads((run/name/'manifest.json').read_text())['status']=='complete'
    assert all(sha256(ROOT/p)==h for p,h in mf['inputs'].items())
    original=json.loads((run/'validation.json').read_text())
    assert all(sha256(run/p)==h for p,h in original['checkpoints'].items())
    target=pd.read_csv(run/'target.csv',float_precision='round_trip')
    source=pd.read_csv(run/'source.csv',float_precision='round_trip')
    assert target.E.nunique()==source.E.nunique()==1
    assert np.isclose(target.E.iloc[0],2.53e-8,rtol=1e-7)
    assert (target.split=='train').sum()==41 and (target.split=='validation').sum()==8
    tr=mf['transform'];arrays=np.load(run/'arrays.npz')
    np.testing.assert_allclose(arrays['x'],encode(target.Z).numpy(),atol=0,rtol=0)
    np.testing.assert_allclose(arrays['y'][:,0],np.sqrt(target.Yield/tr['yield_scale']),atol=1e-15)
    np.testing.assert_array_equal(arrays['training'],target.split.eq('train'))
    assert mf['source_replay'] is False and mf['parity_feature'] is False
    assert mf['target_config']['energy_weight']==0
    metric=pd.read_csv(run/'metrics.csv')
    pairs=[];prediction_errors=[]
    for grid in [12,48]:
        for seed in [1,2,3]:
            folder=run/f'grid{grid}/seed{seed}'
            states={name:torch.load(folder/f'{name}.pth',weights_only=False)['model_state']
                    for name in ['initial','cold_start','source_start','source','warm_start']}
            hashes={k:state_digest(v) for k,v in states.items()}
            assert hashes['initial']==hashes['cold_start']==hashes['source_start']
            assert hashes['source']==hashes['warm_start']
            pairs.append(dict(grid=grid,seed=seed,initial_hash=hashes['initial'],verified=True))
            for arm in ['cold','source','warm']:
                model,saved=load_checkpoint(folder/f'{arm}.pth')
                score,_=assess(model,target,saved['transform'])
                row=metric[(metric.grid==grid)&(metric.seed==seed)&(metric.arm==arm)].iloc[0]
                err=max(abs(score[k]-float(row[k])) for k in ['train_rmse','validation_rmse','d3_relative_rmse','total'])
                assert err<1e-10
                prediction_errors.append(dict(grid=grid,seed=seed,arm=arm,metric_recompute_max_error=err))
    formula_checks=[];intervention_checks=[]
    for index,path in enumerate(sorted(run.glob('symbolic*/**/formula.json'))):
        f=json.loads(path.read_text());spec=f['spec'];lo,hi=f['checks']['domain']
        z=lo+(np.arange(211)+.183)/211*(hi-lo)
        module=importlib.util.spec_from_file_location(f'formula{index}',path.with_name('formula_numpy.py'))
        module=importlib.util.module_from_spec(module);module.__spec__.loader.exec_module(module)
        expected=f['transform']['yield_scale']*np.maximum(evaluate(spec,z),0)**2
        error=float(np.max(np.abs(module.yield_z(z)-expected)))
        assert error<1e-11
        formula_checks.append(dict(path=str(path.relative_to(run)),numpy_max_error=error))
        if path.is_relative_to(run/'symbolic_local_refined'):
            seed=int(path.parts[-4].replace('seed',''));arm=path.parts[-3]
            model,saved=load_checkpoint(run/f'grid48/seed{seed}/{arm}.pth')
            a=folded_affines(model)[0]
            assert a==dict(scale=[1.],bias=[0.])
            initial=state_digest(snapshot(model));x=encode(z)
            raw=edge_values(model,z);comp=evaluate(spec,z,True)
            for dose in [0.,.05,.5,1.]:
                def hook(layer,inputs,output):
                    actual_z=inputs[0][:,0].detach().numpy()*24+47
                    component=torch.tensor(evaluate(spec,actual_z,True)*dose)[:,None]
                    y,pre,post,spline=output
                    return y-component,pre,post-component[:,None,:],spline
                handle=model.act_fun[0].register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        hooked_raw=model(x)[:,0].numpy()
                finally:
                    handle.remove()
                hooked_y=tr['yield_scale']*np.maximum(hooked_raw,0)**2
                expected=native_intervention(raw,comp,tr['yield_scale'],dose)[1]
                err=float(np.max(np.abs(hooked_y-expected)))
                assert err<1e-10
                intervention_checks.append(dict(path=str(path.relative_to(run)),dose=dose,network_hook_max_error=err))
            assert state_digest(snapshot(model))==initial
            np.testing.assert_allclose(edge_values(model,z),raw,atol=0,rtol=0)
    assert len(formula_checks)==45 and len(intervention_checks)==72
    global_scores=pd.read_csv(run/'symbolic/global_scores.csv')
    gates=[]
    for seed in [1,2,3]:
        for arm in ['cold','warm']:
            m=metric[(metric.grid==48)&(metric.seed==seed)&(metric.arm==arm)].iloc[0]
            f=global_scores[(global_scores.seed==seed)&(global_scores.arm==arm)].iloc[0]
            model,saved=load_checkpoint(run/f'grid48/seed{seed}/{arm}.pth')
            spec=json.loads((run/f'symbolic/seed{seed}/{arm}/global/formula.json').read_text())['spec']
            z=23+(np.arange(1009)+.73)/1009*48
            native=tr['yield_scale']*np.maximum(edge_values(model,z),0)**2
            symbolic=tr['yield_scale']*np.maximum(evaluate(spec,z),0)**2
            nrmse=fidelity(native,symbolic)['normalized_rmse']
            assert abs(nrmse-f.global_nrmse)<1e-10
            zi=np.arange(23,72)
            yi=tr['yield_scale']*np.maximum(edge_values(model,zi),0)**2
            si=tr['yield_scale']*np.maximum(evaluate(spec,zi),0)**2
            delta=np.sqrt(np.mean((d3(yi)-d3(si))**2))/np.sqrt(np.mean(d3(yi)**2))
            assert abs(delta-f.d3_relative_fidelity)<1e-10
            passes=bool(m.validation_nrmse<=.10 and m.d3_relative_rmse<=.20 and nrmse<=.05
                        and fidelity(yi,si)['normalized_rmse']<=.05 and delta<=.10)
            gates.append(dict(seed=seed,arm=arm,all_pass=passes))
    assert sum(g['all_pass'] for g in gates)==0
    log=ROOT/'.cache/w_thermal_full_tests_20261019_01.log'
    log_text=log.read_text(encoding='utf-8')
    assert 'Ran 104 tests' in log_text and log_text.rstrip().endswith('OK')
    report=ROOT/'docs/w_thermal_charge_results_20261019.md'
    assert report.is_file()
    figures=list((run/'analysis').glob('*.png'));assert len(figures)==3
    result=dict(status='complete',request_scope='thermal cold/warm charge experiment, edge-derived parity expressions, conditional AZ extension',
        requirements=[dict(requirement='Fixed thermal neutron energy and charge-only cold/warm comparison',status='verified',evidence='arrays.npz, 6 exact initial-state pairs, 18 actual checkpoint metrics'),
            dict(requirement='Extract explicit parity expressions from native network parameters',status='verified_with_limits',evidence='45 exported candidates; refined local period/edge gates pass in all 6 warm regions; complete yield formulas fail'),
            dict(requirement='Quantify contribution of extracted parity components',status='verified',evidence='residual-retaining ablations, equal-RMS controls, 72 forward-hook checks'),
            dict(requirement='Try thermal Y(A,Z) if charge performance warrants extension',status='condition_not_met',evidence='0/3 warm models pass the declared combined data and global-formula gate; no AZ training executed')],
        source_files_unchanged=True,checkpoint_hashes_unchanged=True,paired_states=pairs,
        model_metric_checks=prediction_errors,formula_checks=formula_checks,intervention_checks=intervention_checks,
        AZ_gate_recomputed=gates,AZ_extension_executed=False,
        tests=dict(count=104,log=str(log.relative_to(ROOT)),sha256=sha256(log)),
        report=dict(path=str(report.relative_to(ROOT)),sha256=sha256(report)),
        figures={p.name:sha256(p) for p in figures},
        limitations=['Validation used for selection; no independent target test',
            'Local components are approximate and retain 20-24 percent residual/component RMS',
            'Period near two inherits GEF and is not independent discovery of nuclear dynamics',
            'Complete global yield formula and AZ extension remain unachieved longer-term research objectives'])
    (run/'completion_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(status=result['status'],models=len(prediction_errors),formulas=len(formula_checks),
        interventions=len(intervention_checks),tests=104,AZ_extension_executed=False),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);args=p.parse_args()
    if Path(args.run_id).name!=args.run_id or any(c in args.run_id for c in '/\\:'):raise ValueError('Invalid run ID')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run(args)
