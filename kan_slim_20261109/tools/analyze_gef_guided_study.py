"""Audit completed modular GEF study, source interventions and gate behavior."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline/src'))
from interpretability.gef_guided import (load_model,tensor,symbol_predictions,
    diagnostics,diff3,ShapeGuide,polynomial_values)


def run(run_id, analysis_name='analysis'):
    out=ROOT/'pipeline/output/interpretability'/run_id
    m=json.loads((out/'manifest.json').read_text())
    if m['status']!='complete' or m['pilot']:raise ValueError('Need completed formal run')
    if Path(analysis_name).name!=analysis_name or any(c in analysis_name for c in '/\\:'):
        raise ValueError('Invalid analysis name')
    analysis=out/analysis_name;analysis.mkdir(exist_ok=False)
    shutil.copy2(__file__,analysis/'analyze_gef_guided_study.py')
    source=pd.read_csv(out/'source.csv',float_precision='round_trip')
    target=pd.read_csv(out/'target.csv',float_precision='round_trip')
    sr=pd.read_csv(out/'source_metrics.csv');tr=pd.read_csv(out/'target_metrics.csv')
    source_rows=[];ablations=[];gate_rows=[];calibrations=[];source_summary=[];distances=[]
    for seed,ident in m['chosen_sources'].items():
        model,_=load_model(out/ident/'selected.pth')
        spec=json.loads((out/ident/'symbolic/formula.json').read_text())
        with torch.no_grad():original=model(tensor(source[['Z','E']].to_numpy())).numpy()
        sym=symbol_predictions(spec,source.Z,source.E)
        sym_without=symbol_predictions(spec,source.Z,source.E,parity=False)
        removed=original-(sym-sym_without)  # keep full native fitting residual
        for label,p in [('native',original),('symbolic',sym),('parity_removed',removed)]:
            source_rows.extend([dict(seed=int(seed),version=label,**r) for r in diagnostics(source,p)])
        for e,ix in source.groupby('E').groups.items():
            z=source.loc[ix,'Z'].to_numpy();mask=(z[:-3]>=32)&(z[:-3]<=57)
            d0=diff3(original[ix])[mask];d1=diff3(removed[ix])[mask]
            amp0=float(np.sqrt(np.mean(d0**2)));amp1=float(np.sqrt(np.mean(d1**2)))
            ablations.append(dict(seed=int(seed),E=e,original_d3_rms=amp0,removed_d3_rms=amp1,
                                  fractional_reduction=1-amp1/max(amp0,1e-12)))
        selected=sr[sr.identifier==ident].iloc[0].to_dict()
        selected['polynomial_coefficients']=sum(len(c) for key in ['energy','asymmetry'] for c in spec[key])
        selected['largest_polynomial_degree']=max(len(c)-1 for key in ['energy','asymmetry'] for c in spec[key])
        source_summary.append(selected)
        for arm in ['none','parity','energy','both']:
            tmodel,_=load_model(out/f'target/seed{seed}/{arm}/selected.pth')
            with torch.no_grad(): pred_source=tmodel(tensor(source[['Z','E']].to_numpy())).numpy()
            ref=source.Yield.to_numpy().reshape(9,49);ps=pred_source.reshape(9,49)
            mid=np.arange(2,8)
            distances.append(dict(seed=int(seed),arm=arm,
                intermediate_source_rmse=float(np.sqrt(np.mean((ps[mid]-ref[mid])**2))),
                intermediate_source_increment_rmse=float(np.sqrt(np.mean(((ps[mid]-ps[:1])-(ref[mid]-ref[:1]))**2)))))
            for e in [0.,.5,2.,4.,6.,8.,10.,12.,14.]:
                with torch.no_grad():
                    gate=float(tmodel.gate_values(tensor([e]))[0])
                    x=tensor(np.column_stack([np.arange(32,61),np.full(29,e)]))
                    y,b,a=tmodel(x,details=True)
                gate_rows.append(dict(seed=int(seed),arm=arm,E=e,gate=gate,
                    max_abs_channel_parity=float(a.abs().max()),
                    output_parity_rms=float(torch.mean((y-b)**2).sqrt())))
            t=np.linspace(-1,1,61)
            for name in ['energy','asymmetry']:
                with torch.no_grad(): values=getattr(tmodel,name)(tensor(t)[:,None]).numpy()
                base=polynomial_values(spec[name],t)
                for j in range(values.shape[1]):
                    design=np.column_stack([np.ones(len(t)),t,base[:,j]])
                    beta=np.linalg.lstsq(design,values[:,j],rcond=1e-9)[0]
                    calibrations.append(dict(seed=int(seed),arm=arm,branch=name,output=j,
                        intercept=beta[0],linear_correction=beta[1],source_multiplier=beta[2],
                        projection_rmse=float(np.sqrt(np.mean((design@beta-values[:,j])**2))),
                        design_rank=int(np.linalg.matrix_rank(design))))
    pd.DataFrame(source_rows).to_csv(analysis/'source_diagnostics.csv',index=False)
    pd.DataFrame(ablations).to_csv(analysis/'source_parity_intervention.csv',index=False)
    pd.DataFrame(gate_rows).to_csv(analysis/'target_gates.csv',index=False)
    pd.DataFrame(calibrations).to_csv(analysis/'target_formula_recalibration.csv',index=False)
    pd.DataFrame(distances).to_csv(analysis/'source_consistency_only.csv',index=False)
    ss=pd.DataFrame(source_summary);ss.to_csv(analysis/'selected_source_metrics.csv',index=False)
    summary=tr.groupby('arm')[['train_rmse','validation_rmse','test_rmse','cutoff_MeV','gate_power']].agg(['mean','std'])
    summary.to_csv(analysis/'target_comparison.csv')
    base=tr[tr.arm=='none'].set_index('seed')
    paired=[]
    for _,r in tr[tr.arm!='none'].iterrows():
        b=base.loc[r.seed]
        paired.append(dict(seed=r.seed,arm=r.arm,
            validation_change_fraction=r.validation_rmse/b.validation_rmse-1,
            test_change_fraction=r.test_rmse/b.test_rmse-1))
    pd.DataFrame(paired).to_csv(analysis/'paired_changes.csv',index=False)
    # A hard Z -> 92-Z symmetry creates a measurable fit floor when reference
    # values differ between partners. This is descriptive, not a test metric.
    symmetry=[]
    predictions=pd.read_csv(out/'target_predictions.csv',float_precision='round_trip')
    for (seed,arm,e),g in predictions.groupby(['seed','arm','E']):
        g=g.set_index('Z');z=np.array([z for z in g.index if 92-z in g.index])
        y=g.loc[z,'Yield'].to_numpy();ym=g.loc[92-z,'Yield'].to_numpy()
        sym=(y+ym)/2;p=g.loc[z,'prediction'].to_numpy()
        mse=float(np.mean((p-y)**2));floor=float(np.mean((sym-y)**2))
        shape=float(np.mean((p-sym)**2))
        np.testing.assert_allclose(mse,floor+shape,atol=1e-11,rtol=1e-11)
        symmetry.append(dict(seed=seed,arm=arm,E=e,points=len(z),
            all_points_rmse=mse**.5,symmetry_floor_rmse=floor**.5,
            symmetric_shape_rmse=shape**.5,floor_fraction_of_mse=floor/mse))
    pd.DataFrame(symmetry).to_csv(analysis/'target_symmetry_floor.csv',index=False)
    # Explicitly verify paired states rather than relying on seed metadata alone.
    initial_checks=[]
    for seed in m['seeds']:
        paths=[out/f'target/seed{seed}/{a}/initial.pth' for a in ['none','parity','energy','both']]
        if not all(p.exists() for p in paths):continue
        states=[torch.load(p,weights_only=False,map_location='cpu')['state'] for p in paths]
        assert all(all(torch.equal(states[0][k],s[k]) for k in states[0]) for s in states[1:])
        initial_checks.append(seed)
    audit=dict(status='complete',paired_initial_states_verified=initial_checks,
               source_numeric_models=len(sr),source_symbolic_passes=int(sr.symbolic_accepted.sum()),
               selected_source_count=len(ss),target_models=len(tr),
               selected_source_mean_test_rmse=float(ss.test_rmse.mean()),
               selected_source_mean_test_nrmse=float(ss.test_nrmse.mean()),
               selected_source_max_symbolic_nrmse=float(ss.symbolic_nrmse.max()),
               target_high_energy_gate_max=float(pd.DataFrame(gate_rows).query('E == 14').gate.max()),
               target_14_MeV_parity_note='zero multiplicative component does not force raw/log D3 background curvature to zero',
               no_target_midenergy_truth=True,
               identifiability_note='three target energies do not determine a physical parity cutoff',
               parameter_count_note='training count includes inactive central-mean slots and zero-base scales')
    (analysis/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2));print(summary.to_string())
    print('Selected sources\n'+ss[['seed','gate','grid','validation_rmse','test_rmse','test_nrmse']].to_string(index=False))
    print('Paired changes\n'+pd.DataFrame(paired).groupby('arm').mean(numeric_only=True).to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True)
    p.add_argument('--analysis-name',default='analysis');a=p.parse_args()
    torch.set_num_threads(1);run(a.run_id,a.analysis_name)
