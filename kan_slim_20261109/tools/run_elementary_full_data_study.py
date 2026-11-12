"""Small elementary edge models using all 147 target labels, with no holdout."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import joblib
import numpy as np
import pandas as pd
import torch
from interpretability.elementary_guided import (
    ElementaryNet,PointObjective,OutputFormulaGuide,fit,save_model,load_model,tensor)
from interpretability.gef_guided import metrics,diagnostics
from run_elementary_guided_study import plot_results
from plot_elementary_guided_slices import run as plot_detail


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    """Rebuild the charge labels from the original nuclear records and scalers."""
    paths=[ROOT/'data/235UALL.csv',ROOT/'data/yield_scaler.pkl']
    paths.extend(ROOT/f'data/standard_scaler{c}.pkl' for c in ['Z','A','E'])
    raw=pd.read_csv(paths[0],float_precision='round_trip')
    f=raw.iloc[:3096].copy()
    for c in ['Z','A','E']:
        f[c]=joblib.load(ROOT/f'data/standard_scaler{c}.pkl').inverse_transform(f[[c]].to_numpy()).ravel()
        if c!='E':
            np.testing.assert_allclose(f[c],f[c].round(),atol=1e-4,rtol=0)
            f[c]=f[c].round().astype(int)
    f['Yield']=joblib.load(paths[1]).inverse_transform(f[['Yield']].to_numpy()).ravel()
    target=f.groupby(['E','Z'],as_index=False).agg(Yield=('Yield','sum'),n_A=('A','size'))
    assert len(target)==147 and not target.duplicated(['E','Z']).any()
    for _,g in target.groupby('E'):np.testing.assert_array_equal(g.Z,np.arange(23,72))
    oldpath=ROOT/'pipeline/output/interpretability/elementary_guided_study_20261019_01/target.csv'
    old=pd.read_csv(oldpath,float_precision='round_trip').sort_values(['E','Z'])
    np.testing.assert_allclose(target[['E','Z','Yield']],old[['E','Z','Yield']],rtol=1e-12,atol=1e-20)
    paths.append(oldpath)
    provenance=dict(raw_file_rows=len(raw),used_nuclear_rows=3096,aggregation='sum over A at fixed E,Z',
        target_rows=len(target),energies=sorted(target.E.unique().tolist()),charge_range=[23,71],
        rows_per_energy=target.groupby('E').size().tolist(),old_labels_max_absolute_error=float(abs(target.Yield-old.Yield).max()),
        prior_split_discarded=True,model_prediction_columns_used=False)
    return target,{str(p.relative_to(ROOT)):sha(p) for p in paths},provenance


def run(args):
    out=ROOT/'pipeline/output/interpretability'/args.run_id;out.mkdir(exist_ok=False)
    start=time.perf_counter()
    target,inputs,provenance=prepare();target.to_csv(out/'target.csv',index=False)
    all_rows=np.ones(len(target),bool);objective=PointObjective(target,all_rows)
    assert len(objective.y)==147
    widths=tuple(args.widths);count=sum(p.numel() for p in ElementaryNet(widths=widths).parameters())
    assert len(widths)==2 and all(w>0 for w in widths)
    prior=ROOT/'pipeline/output/interpretability/gef_guided_study_20261019_01'
    old=json.loads((prior/'manifest.json').read_text());assert old['status']=='complete'
    manifest=dict(status='running',all_target_rows_used=True,target_rows=147,held_out_target_rows=0,
        seeds=args.seeds,activations=['relu','tanh'],arms=['none','guided'],
        architecture=dict(width=[2,*widths,1],parameters=count,hidden_edge='a*activation(b*x+c)',
            readout='linear then softplus',features=['scaled Z','scaled E'],no_source_features_or_weights=True),
        provenance=provenance,inputs=inputs,source_formulas={},
        optimizer=dict(adam_steps=args.steps,lbfgs_outer=args.lbfgs,lr=.01,
            refinement_adam_steps=args.refine_steps,refinement_lbfgs_outer=args.refine_lbfgs,
            refinement_lr=args.refine_lr,refinement_eta_min=.0001,
            refinement_start='best baseline training objective; fresh optimizer states'),
        selection='minimum full-data training objective among recorded checkpoints; no validation or test',
        none_loss='normalized yield MSE + normalized square-root yield MSE on all 147 rows',
        guided_loss=dict(base='same 147-row point loss',energy_weight=.02,parity_weight=.02,
            energy='smoothed output on span(1,e,GEF template) at 29 energies',
            parity='signed D3 on span(1,u,GEF template) at E0,0.5,1,2; exp(-(E/2)^2) weights',
            free_source_multiplier=True,high_energy_parity_forced_zero=False),
        limitations=['all reported target errors are in-sample fitting errors',
            'no independent intermediate-energy target truth','frozen GEF formulas reused from earlier study',
            'seed variation is not a statistical confidence interval','no post-prediction normalization'])
    def write():
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    snap=out/'code';snap.mkdir()
    paths=[Path(__file__),ROOT/'pipeline/src/interpretability/elementary_guided.py',
        ROOT/'pipeline/src/interpretability/gef_guided.py',ROOT/'tools/run_elementary_guided_study.py',
        ROOT/'tools/plot_elementary_guided_slices.py']
    for p in paths:shutil.copy2(p,snap/p.name)
    manifest['code_hashes']={str(p.relative_to(ROOT)):sha(p) for p in paths};write()
    scores=[];predictions=[];slices=[];continuous=[];diags=[];checks=[];penalties=[]
    try:
        for seed in args.seeds:
            source=prior/old['chosen_sources'][str(seed)]/'symbolic'
            assert json.loads((source/'fidelity.json').read_text())['accepted']
            formula_path=source/'formula.json'
            inputs[str(formula_path.relative_to(ROOT))]=sha(formula_path)
            manifest['source_formulas'][str(seed)]=str(formula_path.relative_to(ROOT))
            guide=OutputFormulaGuide(json.loads(formula_path.read_text()),objective.scale)
            states=[]
            for activation in ['relu','tanh']:
                for arm in ['none','guided']:
                    ident=f'{activation}/seed{seed}/{arm}';folder=out/ident;folder.mkdir(parents=True)
                    model=ElementaryNet(activation,seed,widths=widths,scale=objective.scale)
                    states.append({k:v.clone() for k,v in model.state_dict().items()})
                    save_model(folder/'initial.pth',model,dict(seed=seed,arm=arm))
                    info,history,last=fit(model,target,all_rows,steps=args.steps,lbfgs=args.lbfgs,
                        guide=None if arm=='none' else guide,guide_weight=.02,
                        progress=lambda row:print(json.dumps(dict(identifier=ident,phase='baseline',**row)),flush=True))
                    with torch.no_grad():baseline_p=model(tensor(target[['Z','E']].to_numpy())).numpy()
                    baseline_info=dict(info);baseline_metrics=metrics(target,baseline_p,{'fit':all_rows})
                    save_model(folder/'baseline.pth',model,baseline_info|baseline_metrics)
                    pd.DataFrame(history).to_csv(folder/'history_baseline.csv',index=False)
                    torch.save(last,folder/'baseline_last_state.pth')
                    if args.refine_steps or args.refine_lbfgs:
                        info,history,last=fit(model,target,all_rows,steps=args.refine_steps,lbfgs=args.refine_lbfgs,
                            guide=None if arm=='none' else guide,guide_weight=.02,lr=args.refine_lr,eta_min=.0001,
                            progress=lambda row:print(json.dumps(dict(identifier=ident,phase='refinement',**row)),flush=True))
                        assert info['selected_objective']<=baseline_info['selected_objective']+1e-14
                    with torch.no_grad():p=model(tensor(target[['Z','E']].to_numpy())).numpy()
                    row=dict(identifier=ident,activation=activation,seed=seed,arm=arm,
                        target_rows_in_loss=len(objective.y),**info,**metrics(target,p,{'fit':all_rows}),
                        baseline_fit_rmse=baseline_metrics['fit_rmse'],baseline_best_step=baseline_info['best_step'],
                        baseline_objective=baseline_info['selected_objective'],
                        refinement_executed=bool(args.refine_steps or args.refine_lbfgs))
                    assert not any('validation' in k or 'test' in k for k in row)
                    save_model(folder/'selected.pth',model,row);torch.save(last,folder/'last_state.pth')
                    loaded,_=load_model(folder/'selected.pth')
                    with torch.no_grad():
                        q=loaded(tensor(target[['Z','E']].to_numpy())).numpy()
                        le,lp=guide(model);point=objective(model)
                    np.testing.assert_array_equal(p,q)
                    selected=float(point)+(0 if arm=='none' else .02*float(le+lp))
                    np.testing.assert_allclose(selected,info['selected_objective'],rtol=1e-12,atol=1e-14)
                    assert info['selected_objective']==min(h['objective'] for h in history)
                    penalties.append(dict(activation=activation,seed=seed,arm=arm,
                        point_loss=float(point),energy_penalty=float(le),parity_penalty=float(lp)))
                    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
                    scores.append(row);predictions.append(target.assign(activation=activation,seed=seed,arm=arm,prediction=p))
                    diags.extend(dict(activation=activation,seed=seed,arm=arm,**d) for d in diagnostics(target,p))
                    for name,energies,zs in [('slices',np.arange(0,15,2),np.arange(23,72)),
                                             ('continuous',np.linspace(0,14,141),[38,40,46,50,54,56])]:
                        e,z=np.meshgrid(energies,zs,indexing='ij')
                        f=pd.DataFrame(dict(E=e.ravel(),Z=z.ravel()))
                        with torch.no_grad():f['prediction']=model(tensor(f[['Z','E']].to_numpy())).numpy()
                        f=f.assign(activation=activation,seed=seed,arm=arm)
                        (slices if name=='slices' else continuous).append(f)
                    pd.DataFrame(scores).to_csv(out/'metrics.csv',index=False)
                    print(json.dumps(row),flush=True)
            assert all(all(torch.equal(states[0][k],s[k]) for k in states[0]) for s in states[1:])
            checks.append(seed)
        pd.concat(predictions).to_csv(out/'target_predictions.csv',index=False)
        energy=pd.concat(slices);energy.to_csv(out/'energy_slices.csv',index=False)
        pd.concat(continuous).to_csv(out/'continuous_predictions.csv',index=False)
        pd.DataFrame(diags).to_csv(out/'target_diagnostics.csv',index=False)
        pd.DataFrame(penalties).to_csv(out/'selected_objectives.csv',index=False)
        summary=pd.DataFrame(scores).groupby(['activation','arm'])[['fit_rmse','fit_nrmse']].agg(['mean','std'])
        summary.to_csv(out/'summary.csv')
        totals=energy.groupby(['activation','arm','seed','E']).prediction.sum().reset_index(name='total')
        totals.to_csv(out/'yield_totals.csv',index=False)
        totals.groupby(['activation','arm','E']).total.agg(['mean','std','min','max']).to_csv(out/'yield_totals_summary.csv')
        assert all(sha(ROOT/p)==h for p,h in inputs.items())
        assert all(sha(ROOT/p)==h for p,h in manifest['code_hashes'].items())
        assert energy.prediction.ge(0).all() and np.isfinite(energy.prediction).all()
        audit=dict(status='complete',models=len(scores),target_rows_per_model=147,
            no_target_split=True,parameters_per_model=count,same_initial_states_all_four_arms=checks,
            reload_max_absolute_error=0,selection_matches_training_objective=True,
            raw_data_labels_recomputed=True,inputs_and_source_formulas_unchanged=True,
            training_code_unchanged=True,positive_finite_predictions=True)
        (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        manifest.update(status='complete',models=len(scores),elapsed_seconds=time.perf_counter()-start);write()
        plot_results(out);plot_detail(args.run_id)
        print(summary.to_string())
        print('TOTAL_RANGE\n'+totals.groupby(['activation','arm','E']).total.mean().groupby(['activation','arm']).agg(['min','max']).to_string())
        print('COMPLETE '+str(out),flush=True)
    except Exception as error:
        manifest.update(status='failed',error=repr(error));write();raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3]);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--lbfgs',type=int,default=60);p.add_argument('--widths',type=int,nargs=2,default=[4,2])
    p.add_argument('--refine-steps',type=int,default=0);p.add_argument('--refine-lbfgs',type=int,default=0)
    p.add_argument('--refine-lr',type=float,default=.003);a=p.parse_args()
    if Path(a.run_id).name!=a.run_id or any(c in a.run_id for c in '/\\:'):raise ValueError('Invalid run ID')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run(a)
