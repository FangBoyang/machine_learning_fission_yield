"""Source-only modular KAN -> native formulas -> recalibratable target priors."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from interpretability.gef_guided import (ChargeModel, ShapeGuide, tensor, fit, metrics,
    diagnostics, extract, fidelity, save_model, load_model, symbol_predictions)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    prior=ROOT/'pipeline/output/interpretability/w_charge_depth_20261019_01'
    scaler=joblib.load(ROOT/'data/yield_scaler.pkl')
    assert float(scaler.min_[0])==0
    factor=1/float(scaler.scale_[0])
    frames=[]
    for name in ['gef_charge_data.csv','target_charge_data.csv']:
        f=pd.read_csv(prior/name,float_precision='round_trip').sort_values(['E','Z']).reset_index(drop=True)
        f['Yield_csv']=f.Yield;f['Yield']*=factor
        frames.append(f)
    source,target=frames
    es=np.sort(source.E.unique());source['split']='train'
    source.loc[source.E.eq(es[3]),'split']='validation'
    source.loc[source.E.eq(es[6]),'split']='test'
    # The project's prior validation stays excluded. The new test is a current-run
    # holdout, not a claim of an historically untouched external evaluation.
    test=target.Z.isin([31,42,53,64]) & target.split.eq('train')
    target.loc[test,'split']='test'
    return source,target


def masks(frame): return {s:frame.split.eq(s).to_numpy() for s in ['train','validation','test']}


def predictions(model,frame):
    with torch.no_grad():return model(tensor(frame[['Z','E']].to_numpy())).numpy()


def plots(out, source, target, source_records, target_records):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    ds=pd.read_csv(out/'source_predictions.csv')
    chosen=json.loads((out/'manifest.json').read_text())['chosen_sources']
    fig,axes=plt.subplots(3,3,figsize=(13,10),sharex=True,sharey=True)
    for ax,(e,g) in zip(axes.ravel(),source.groupby('E')):
        ax.plot(g.Z,g.Yield,'k.',ms=3,label='GEF')
        for seed,ident in chosen.items():
            q=ds[(ds.identifier==ident)&np.isclose(ds.E,e,atol=1e-10,rtol=0)]
            ax.plot(q.Z,q.prediction,lw=1,alpha=.8,label=f'KAN seed {seed}')
        ax.set_title(f'E = {e:.3g} MeV ({g.split.iloc[0]})')
        ax.set_xlabel('Charge Z');ax.set_ylabel('Restored yield')
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'source_charge.png',dpi=150);plt.close(fig)
    if not target_records:return
    dt=pd.read_csv(out/'target_predictions.csv')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
    colors={'none':'#7a7a7a','parity':'#e69f00','energy':'#0072b2','both':'#009e73'}
    for ax,(e,g) in zip(axes,target.groupby('E')):
        ax.plot(g.Z,g.Yield,'k.',ms=4,label='Target reference')
        for arm,c in colors.items():
            q=dt[(dt.arm==arm)&np.isclose(dt.E,e,atol=1e-10,rtol=0)].groupby('Z').prediction.agg(['mean','min','max'])
            ax.plot(q.index,q['mean'],color=c,label=arm)
            ax.fill_between(q.index,q['min'],q['max'],color=c,alpha=.12)
        ax.set_title(f'E = {e:.3g} MeV');ax.set_xlabel('Charge Z')
    axes[0].set_ylabel('Restored yield');axes[-1].legend();fig.tight_layout();fig.savefig(out/'target_charge.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    ed=pd.read_csv(out/'continuous_predictions.csv')
    for ax,z in zip(axes.ravel(),[38,40,46,50,54,56]):
        ref=source[source.Z==z];ax.plot(ref.E,ref.Yield,'k.',label='GEF (source)')
        ref=target[target.Z==z];ax.plot(ref.E,ref.Yield,'rx',ms=7,label='Target reference')
        for arm,c in colors.items():
            q=ed[(ed.arm==arm)&(ed.Z==z)].groupby('E').prediction.agg(['mean','min','max'])
            ax.plot(q.index,q['mean'],color=c,label=arm)
            ax.fill_between(q.index,q['min'],q['max'],color=c,alpha=.1)
        ax.set_title(f'Z = {z}');ax.set_xlabel('E (MeV)');ax.set_ylabel('Yield')
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'energy_curves.png',dpi=150);plt.close(fig)
    dg=pd.read_csv(out/'target_diagnostics.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for arm,c in colors.items():
        q=dg[dg.arm==arm].groupby('E').mean(numeric_only=True)
        axes[0].plot(q.index,q.log_parity_prediction_rms,'o-',c=c,label=arm)
    ref=dg[dg.arm=='none'].groupby('E').log_parity_reference_rms.mean()
    axes[0].plot(ref.index,ref.values,'kx--',label='Target reference')
    axes[0].set(xlabel='E (MeV)',ylabel='RMS log-yield staggering',title='Core windows with positive yields')
    for row in target_records:
        m,_=load_model(out/row['identifier']/'selected.pth')
        e=tensor(np.linspace(0,14,151))
        with torch.no_grad():g=m.gate_values(e).numpy()
        axes[1].plot(e.numpy(),g,c=colors[row['arm']],alpha=.65)
    axes[1].set(xlabel='E (MeV)',ylabel='Parity gate g(E)',title='Learned gates; coefficients are free')
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'parity_gates.png',dpi=160);plt.close(fig)


def run(args):
    out=ROOT/'pipeline/output/interpretability'/args.run_id;out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();source,target=prepare();sm,tm=masks(source),masks(target)
    source.to_csv(out/'source.csv',index=False);target.to_csv(out/'target.csv',index=False)
    original=[ROOT/'data/GEF_isomer_merged.csv',ROOT/'data/235UALL.csv',ROOT/'data/yield_scaler.pkl']
    manifest=dict(status='running',pilot=args.pilot,seeds=args.seeds,grids=args.grids,
        gates=['exponential','compact'],source_holdouts={'validation':4.,'test':10.},
        target_test_charges=[31,42,53,64],source_training_points=int(sm['train'].sum()),
        target_split_counts=target.split.value_counts().to_dict(),
        architecture={'energy_branch':[1,12],'asymmetry_branch':[1,1],
            'learned_function_layers':1,'fixed_stages':['Gaussian paired envelopes','parity multiplication and sum'],
            'supplied_prior':['Z_CN=92 symmetry','three effective components','cos(pi Z)','Gaussian envelopes'],
            'interpretation':'modular KAN with explicit priors; not an unconstrained all-edge KAN'},
        source_loss={'sqrt_point':1.,'point':1.,'low_energy_log_parity':.025,'all_energy_differences':.025,
            'low_energy_weight':'exp(-(E/2 MeV)^2)','parity_reliability_floor':.01},
        target_constraints={'energy':'distance of native log-amplitude/center/log-width functions to span(1,e,source formula)',
            'parity':'distance of charge envelope function to span(1,asymmetry,source formula)',
            'weight':args.guide_weight,'coefficients':'free least-squares recalibration, including sign',
            'unconstrained':['offsets','parity energy functions','gate cutoff and power']},
        source_selection='source validation RMSE among numeric/symbolic eligible candidates; test never selects',
        target_selection='target validation RMSE; current-run test withheld',
        limitations=['target holdout was not historically untouched','no independent intermediate-energy target labels',
                     'fixed graph forms are prior knowledge, not discovered physical laws'],
        inputs={str(p.relative_to(ROOT)):sha(p) for p in original},chosen_sources={})
    snap=out/'code';snap.mkdir()
    for p in [Path(__file__),ROOT/'pipeline/src/interpretability/gef_guided.py']:
        shutil.copy2(p,snap/p.name)
    def write(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    write();sr=[];sp=[];tr=[];tp=[];td=[];continuous=[];reload_errors=[]
    try:
        for seed in args.seeds:
            available=[]
            for grid in args.grids:
                for gate in ['exponential','compact']:
                    ident=f'source/seed{seed}/grid{grid}_{gate}';folder=out/ident;folder.mkdir(parents=True)
                    model=ChargeModel(seed=seed,grid=grid,gate=gate)
                    info,hist,last=fit(model,source,sm['train'],sm['validation'],steps=args.steps,lbfgs=args.lbfgs,
                        progress=lambda step,t,v:print(f'{ident} step={step} train={t:.5f} val={v:.5f}',flush=True))
                    pred=predictions(model,source)
                    scored={k:v for k,v in sm.items() if not (args.pilot and k=='test')}
                    score=metrics(source,pred,scored)
                    spec=extract(model,folder/'symbolic');fid=fidelity(model,spec)
                    (folder/'symbolic/fidelity.json').write_text(json.dumps(fid,indent=2),encoding='utf-8')
                    export_spec=importlib.util.spec_from_file_location('exported',folder/'symbolic/formula_numpy.py')
                    exported=importlib.util.module_from_spec(export_spec);export_spec.loader.exec_module(exported)
                    q=exported.yield_ze(source.Z.to_numpy(),source.E.to_numpy())
                    np.testing.assert_allclose(q,symbol_predictions(spec,source.Z,source.E),atol=1e-12,rtol=1e-12)
                    row=dict(identifier=ident,seed=seed,grid=grid,gate=gate,**(info|score),
                             symbolic_accepted=fid['accepted'],symbolic_nrmse=fid['integer_nrmse'],
                             numeric_eligible=score['validation_nrmse']<=.10)
                    save_model(folder/'selected.pth',model,row);torch.save(last,folder/'last_state.pth')
                    loaded,_=load_model(folder/'selected.pth');rp=predictions(loaded,source)
                    np.testing.assert_allclose(rp,pred,atol=0,rtol=0);reload_errors.append(float(np.max(abs(rp-pred))))
                    pd.DataFrame(hist).to_csv(folder/'history.csv',index=False)
                    sr.append(row);sp.append(source.assign(prediction=pred,formula_prediction=q,identifier=ident))
                    pd.DataFrame(sr).to_csv(out/'source_metrics.csv',index=False)
                    pd.concat(sp,ignore_index=True).to_csv(out/'source_predictions.csv',index=False)
                    if row['numeric_eligible'] and fid['accepted']: available.append((row,spec))
                    print(json.dumps(row),flush=True)
            if not available:
                manifest.setdefault('source_gate_failures',[]).append(seed);write();continue
            chosen,spec=min(available,key=lambda x:x[0]['validation_rmse'])
            manifest['chosen_sources'][str(seed)]=chosen['identifier'];write()
            if args.pilot:continue
            guide=ShapeGuide(spec)
            initial=ChargeModel(seed=seed,grid=3,gate='compact').state_dict()
            initial={k:v.clone() for k,v in initial.items()}
            for arm in ['none','parity','energy','both']:
                ident=f'target/seed{seed}/{arm}';folder=out/ident;folder.mkdir(parents=True)
                model=ChargeModel(seed=seed,grid=3,gate='compact');model.load_state_dict(initial)
                save_model(folder/'initial.pth',model,{'identical_initialization':True})
                info,hist,last=fit(model,target,tm['train'],tm['validation'],steps=args.steps,lbfgs=args.lbfgs,
                    guide=None if arm=='none' else guide,guide_energy=arm in ['energy','both'],
                    guide_parity=arm in ['parity','both'],guide_weight=args.guide_weight,
                    progress=lambda step,t,v:print(f'{ident} step={step} train={t:.5f} val={v:.5f}',flush=True))
                pred=predictions(model,target);score=metrics(target,pred,tm)
                row=dict(identifier=ident,seed=seed,arm=arm,**(info|score),
                         cutoff_MeV=float(1+19*torch.sigmoid(model.raw_cutoff.detach())),
                         gate_power=float(1+3*torch.sigmoid(model.raw_power.detach())))
                save_model(folder/'selected.pth',model,row);torch.save(last,folder/'last_state.pth')
                loaded,_=load_model(folder/'selected.pth');rp=predictions(loaded,target)
                np.testing.assert_allclose(rp,pred,atol=0,rtol=0);reload_errors.append(float(np.max(abs(rp-pred))))
                pd.DataFrame(hist).to_csv(folder/'history.csv',index=False)
                tr.append(row);tp.append(target.assign(prediction=pred,seed=seed,arm=arm))
                td.extend([dict(seed=seed,arm=arm,**r) for r in diagnostics(target,pred)])
                ee,zz=np.meshgrid(np.linspace(0,14,141),[38,40,46,50,54,56])
                curve=pd.DataFrame(dict(E=ee.ravel(),Z=zz.ravel()))
                curve['prediction']=predictions(model,curve);curve['seed']=seed;curve['arm']=arm;continuous.append(curve)
                pd.DataFrame(tr).to_csv(out/'target_metrics.csv',index=False)
                pd.concat(tp,ignore_index=True).to_csv(out/'target_predictions.csv',index=False)
                pd.DataFrame(td).to_csv(out/'target_diagnostics.csv',index=False)
                pd.concat(continuous,ignore_index=True).to_csv(out/'continuous_predictions.csv',index=False)
                print(json.dumps(row),flush=True)
        if not args.pilot:
            plots(out,source,target,sr,tr)
        if tr:
            pd.DataFrame(tr).groupby('arm')[['train_rmse','validation_rmse','test_rmse','cutoff_MeV']].agg(['mean','std']).to_csv(out/'target_summary.csv')
        assert all(sha(ROOT/p)==h for p,h in manifest['inputs'].items())
        manifest.update(status='complete',source_models=len(sr),target_models=len(tr),
                        elapsed_seconds=time.perf_counter()-start,reload_max_error=max(reload_errors),
                        inputs_unchanged=True,independent_exports_verified=True)
        write();print('COMPLETE '+str(out),flush=True)
    except Exception as error:
        manifest.update(status='failed',error=repr(error));write();raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3]);p.add_argument('--grids',nargs='+',type=int,default=[1,3])
    p.add_argument('--steps',type=int,default=1600);p.add_argument('--lbfgs',type=int,default=60)
    p.add_argument('--guide-weight',type=float,default=.3);p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    if Path(args.run_id).name!=args.run_id or any(c in args.run_id for c in '/\\:'):raise ValueError('Invalid run ID')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run(args)
