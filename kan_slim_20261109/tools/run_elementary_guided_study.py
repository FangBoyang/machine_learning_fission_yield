"""Paired ReLU/tanh edge networks: target points alone vs output formula priors."""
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
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from interpretability.elementary_guided import (ElementaryNet,PointObjective,OutputFormulaGuide,
    fit,save_model,load_model,tensor)
from interpretability.gef_guided import metrics,diagnostics


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def plot_results(out):
    manifest=json.loads((out/'manifest.json').read_text())
    width=manifest['architecture']['width']
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':11,'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False})
    df=pd.read_csv(out/'energy_slices.csv');target=pd.read_csv(out/'target_predictions.csv')
    groups=[('relu','none'),('relu','guided'),('tanh','none'),('tanh','guided')]
    labels=['ReLU：仅目标产额点损失','ReLU：加输出公式约束',
            'tanh：仅目标产额点损失','tanh：加输出公式约束']
    colors=plt.colormaps['turbo'](np.linspace(.06,.94,8))
    ymax=max(22.,float(df.prediction.max())*1.07)
    for (activation,arm),label in zip(groups,labels):
        g=df[(df.activation==activation)&(df.arm==arm)]
        fig,ax=plt.subplots(figsize=(11.5,7))
        fig.subplots_adjust(left=.09,right=.97,bottom=.16,top=.72)
        for e,c in zip(np.arange(0,15,2),colors):
            q=g[g.E==e].groupby('Z').prediction.agg(['mean','min','max'])
            ax.plot(q.index,q['mean'],color=c,lw=1.9,ls='--' if e in [0,14] else '-',label=f'{e} MeV')
            ax.fill_between(q.index,q['min'],q['max'],color=c,alpha=.1,lw=0)
        ax.set(xlabel='电荷数 Z',ylabel='电荷产额（恢复上游单位）',xlim=(23,71),ylim=(0,ymax))
        ax.set_xticks(np.arange(24,72,4));ax.grid(alpha=.15)
        fig.suptitle(label,x=.09,ha='left',y=.98,fontsize=18,fontweight='bold')
        fig.text(.09,.92,f'基础边函数网络 {width}；三种子均值与最小—最大范围',fontsize=11)
        fig.legend(*ax.get_legend_handles_labels(),ncol=4,loc='lower left',bbox_to_anchor=(.08,.76),frameon=False)
        fig.text(.09,.07,'训练参考能量：热中子、0.5、14 MeV；中间能区没有独立目标标签。',fontsize=10)
        fig.text(.09,.035,'随机初始化；无高斯峰、奇偶特征、互补对称或高能奇偶截断；未归一化绘图。',fontsize=10)
        fig.savefig(out/f'charge_energy_{activation}_{arm}.png',dpi=160)
        fig.savefig(out/f'charge_energy_{activation}_{arm}.svg');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),sharey=True)
    palette=['#777777','#d55e00','#0072b2','#009e73']
    for ax,(e,rows) in zip(axes,target.groupby('E')):
        ref=rows.drop_duplicates('Z');ax.plot(ref.Z,ref.Yield,'k.',ms=3,label='目标参考')
        for (activation,arm),label,c in zip(groups,labels,palette):
            q=rows[(rows.activation==activation)&(rows.arm==arm)].groupby('Z').prediction.agg(['mean','min','max'])
            ax.plot(q.index,q['mean'],label=label,c=c,lw=1.5)
            ax.fill_between(q.index,q['min'],q['max'],color=c,alpha=.1)
        ax.set(title=f'E={e:.3g} MeV',xlabel='Z')
    axes[0].set_ylabel('电荷产额');axes[-1].legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/'target_comparison.png',dpi=160);plt.close(fig)


def run(args):
    out=ROOT/'pipeline/output/interpretability'/args.run_id;out.mkdir(exist_ok=False)
    start=time.perf_counter();prior=ROOT/'pipeline/output/interpretability/gef_guided_study_20261019_01'
    old=json.loads((prior/'manifest.json').read_text());assert old['status']=='complete'
    target=pd.read_csv(prior/'target.csv',float_precision='round_trip')
    masks={s:target.split.eq(s).to_numpy() for s in ['train','validation','test']}
    objective=PointObjective(target,masks['train']);target.to_csv(out/'target.csv',index=False)
    inputs={str(p.relative_to(ROOT)):sha(p) for p in [prior/'target.csv',ROOT/'data/235UALL.csv',ROOT/'data/yield_scaler.pkl']}
    m=dict(status='running',pilot=args.pilot,seeds=args.seeds,activations=['relu','tanh'],arms=['none','guided'],
        architecture={'width':[2,24,12,1],'hidden_edge':'a*activation(b*x+c)','parameters':1057,
            'readout':'linear then softplus times target training maximum',
            'features':['scaled Z','scaled E'],'no_source_features_or_weights':True},
        data_split=target.split.value_counts().to_dict(),source_formulas={},inputs=inputs,
        none_loss='normalized yield MSE + normalized square-root yield MSE only',
        guided_loss={'base':'same point loss','energy_weight':args.guide_weight,'parity_weight':args.guide_weight,
            'energy':'smoothed output at each Z projected on span(1,e,smoothed GEF formula)',
            'parity':'signed raw D3 over Z32..57 at E0,0.5,1,2 projected on span(1,u,GEF formula D3)',
            'low_energy_weight':'exp(-(E/2)^2)','calibration':'offset slope and multiplier free including sign or zero'},
        optimizer={'adam_steps':args.steps,'lbfgs_outer':args.lbfgs,'lr':.01},
        selection='validation RMSE only; test is not used for tuning or selection',
        limitations=['current-run target test is not historically untouched','no independent intermediate-energy target truth',
                     'no automatic yield-total conservation','output formula penalties differ from old latent-parameter penalties'])
    def write():(out/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
    snap=out/'code';snap.mkdir()
    for p in [Path(__file__),ROOT/'pipeline/src/interpretability/elementary_guided.py',ROOT/'pipeline/src/interpretability/gef_guided.py']:
        shutil.copy2(p,snap/p.name)
    write();scores=[];target_rows=[];slices=[];continuous=[];diags=[];reload_errors=[];paired=[]
    try:
        for seed in args.seeds:
            source=prior/old['chosen_sources'][str(seed)]/'symbolic'
            assert json.loads((source/'fidelity.json').read_text())['accepted']
            formula=json.loads((source/'formula.json').read_text())
            m['source_formulas'][str(seed)]={'path':str(source.relative_to(ROOT)),'sha256':sha(source/'formula.json')}
            inputs[str((source/'formula.json').relative_to(ROOT))]=sha(source/'formula.json')
            guide=OutputFormulaGuide(formula,objective.scale)
            for activation in ['relu','tanh']:
                initial=ElementaryNet(activation,seed,scale=objective.scale).state_dict()
                initial={k:v.clone() for k,v in initial.items()};states=[]
                for arm in ['none','guided']:
                    ident=f'{activation}/seed{seed}/{arm}';folder=out/ident;folder.mkdir(parents=True)
                    model=ElementaryNet(activation,seed,scale=objective.scale);model.load_state_dict(initial)
                    save_model(folder/'initial.pth',model,{'seed':seed,'arm':arm});states.append({k:v.clone() for k,v in model.state_dict().items()})
                    info,history,last=fit(model,target,masks['train'],masks['validation'],steps=args.steps,lbfgs=args.lbfgs,
                        guide=None if arm=='none' else guide,guide_weight=args.guide_weight,
                        progress=lambda r:print(json.dumps(dict(identifier=ident,**r)),flush=True))
                    with torch.no_grad():p=model(tensor(target[['Z','E']].to_numpy())).numpy()
                    scored={k:v for k,v in masks.items() if not(args.pilot and k=='test')}
                    row=dict(identifier=ident,activation=activation,seed=seed,arm=arm,**(info|metrics(target,p,scored)))
                    save_model(folder/'selected.pth',model,row);torch.save(last,folder/'last_state.pth')
                    loaded,_=load_model(folder/'selected.pth')
                    with torch.no_grad():q=loaded(tensor(target[['Z','E']].to_numpy())).numpy()
                    np.testing.assert_array_equal(p,q);reload_errors.append(float(np.max(abs(p-q))))
                    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
                    scores.append(row);target_rows.append(target.assign(activation=activation,seed=seed,arm=arm,prediction=p))
                    diags.extend([dict(activation=activation,seed=seed,arm=arm,**d) for d in diagnostics(target,p)])
                    for kind,energies in [('slices',np.arange(0,15,2)),('continuous',np.linspace(0,14,141))]:
                        zs=np.arange(23,72) if kind=='slices' else np.array([38,40,46,50,54,56])
                        e,z=np.meshgrid(energies,zs,indexing='ij')
                        f=pd.DataFrame(dict(E=e.ravel(),Z=z.ravel()))
                        with torch.no_grad():f['prediction']=model(tensor(f[['Z','E']].to_numpy())).numpy()
                        f['activation']=activation;f['arm']=arm;f['seed']=seed
                        (slices if kind=='slices' else continuous).append(f)
                    pd.DataFrame(scores).to_csv(out/'metrics.csv',index=False)
                    print(json.dumps(row),flush=True)
                assert all(torch.equal(states[0][k],states[1][k]) for k in states[0])
                paired.append(dict(seed=seed,activation=activation,identical_initial_state=True))
        pd.concat(target_rows).to_csv(out/'target_predictions.csv',index=False)
        pd.concat(slices).to_csv(out/'energy_slices.csv',index=False)
        pd.concat(continuous).to_csv(out/'continuous_predictions.csv',index=False)
        pd.DataFrame(diags).to_csv(out/'target_diagnostics.csv',index=False)
        columns=['train_rmse','validation_rmse']+([] if args.pilot else ['test_rmse'])
        summary=pd.DataFrame(scores).groupby(['activation','arm'])[columns].agg(['mean','std'])
        summary.to_csv(out/'summary.csv')
        if not args.pilot:plot_results(out)
        assert all(sha(ROOT/p)==h for p,h in inputs.items())
        m.update(status='complete',models=len(scores),paired_initial_states=paired,reload_max_error=max(reload_errors),
                 inputs_unchanged=True,elapsed_seconds=time.perf_counter()-start)
        write();print(summary.to_string());print('COMPLETE '+str(out),flush=True)
    except Exception as error:
        m.update(status='failed',error=repr(error));write();raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3]);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--lbfgs',type=int,default=60);p.add_argument('--guide-weight',type=float,default=.02)
    p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if Path(a.run_id).name!=a.run_id or any(c in a.run_id for c in '/\\:'):raise ValueError('Invalid run ID')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run(a)
