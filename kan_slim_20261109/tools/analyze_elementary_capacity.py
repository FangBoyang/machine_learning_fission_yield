"""Compare capacity and extra optimization without creating held-out targets."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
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
from interpretability.elementary_guided import load_model,tensor
from interpretability.gef_guided import diagnostics

RUNS={103:'elementary_capacity_103_20261019_01',161:'elementary_capacity_161_20261019_01'}
GROUPS=[('relu','none'),('relu','guided'),('tanh','none'),('tanh','guided')]
LABELS=['ReLU 无约束','ReLU 公式约束','tanh 无约束','tanh 公式约束']
PALETTE=['#777777','#d55e00','#0072b2','#009e73']


def run(output_id):
    out=ROOT/'pipeline/output/interpretability'/output_id;out.mkdir(exist_ok=False)
    shutil.copy2(__file__,out/Path(__file__).name)
    target=None;stats=[];predictions=[];diags=[];progress=[];curves=[];checks=[];hashes={}
    for count,run_id in RUNS.items():
        folder=ROOT/'pipeline/output/interpretability'/run_id
        m=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        assert m['status']=='complete' and m['models']==12 and m['all_target_rows_used']
        f=pd.read_csv(folder/'target.csv',float_precision='round_trip')
        assert len(f)==147 and 'split' not in f
        if target is None:target=f
        else:pd.testing.assert_frame_equal(target,f)
        for path,expected in m['inputs'].items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
        scores=pd.read_csv(folder/'metrics.csv')
        curves.append(pd.read_csv(folder/'energy_slices.csv').assign(parameters=count))
        for row in scores.to_dict('records'):
            activation,arm,seed=row['activation'],row['arm'],row['seed']
            base=folder/row['identifier']
            for stage,name in [('baseline','baseline.pth'),('refined','selected.pth')]:
                path=base/name;model,_=load_model(path)
                hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
                assert sum(p.numel() for p in model.parameters())==count
                with torch.no_grad():p=model(tensor(f[['Z','E']].to_numpy())).numpy()
                rmse=float(np.sqrt(np.mean((p-f.Yield.to_numpy())**2)))
                expected=row['baseline_fit_rmse'] if stage=='baseline' else row['fit_rmse']
                np.testing.assert_allclose(rmse,expected,rtol=1e-12,atol=1e-14)
                group=dict(parameters=count,activation=activation,arm=arm,seed=seed,stage=stage)
                peak=f.Z.between(36,41)|f.Z.between(52,57)
                stats.append(dict(**group,fit_rmse=rmse,
                    peak_rmse=float(np.sqrt(np.mean((p[peak]-f.Yield.to_numpy()[peak])**2)))))
                predictions.append(f.assign(**group,prediction=p))
                diags.extend(dict(**group,**d) for d in diagnostics(f,p))
            h=pd.read_csv(base/'history.csv');tail=h.tail(10)
            progress.append(dict(parameters=count,activation=activation,arm=arm,seed=seed,
                baseline_objective=row['baseline_objective'],final_objective=row['selected_objective'],
                fit_rmse_change_fraction=row['fit_rmse']/row['baseline_fit_rmse']-1,
                selected_refinement_step=row['best_step'],
                final10_objective_change_fraction=float(tail.iloc[-1].objective/tail.iloc[0].objective-1)))
            checks.append(row['identifier']+f'/{count}')
    stats=pd.DataFrame(stats);pred=pd.concat(predictions);diag=pd.DataFrame(diags);energy=pd.concat(curves)
    stats.to_csv(out/'stage_metrics.csv',index=False);pred.to_csv(out/'stage_predictions.csv',index=False)
    diag.to_csv(out/'stage_diagnostics.csv',index=False);pd.DataFrame(progress).to_csv(out/'optimization_changes.csv',index=False)
    summary=stats.groupby(['parameters','activation','arm','stage'])[['fit_rmse','peak_rmse']].agg(['mean','std'])
    summary.to_csv(out/'summary.csv')
    diag.groupby(['parameters','activation','arm','stage','E']).mean(numeric_only=True).to_csv(out/'diagnostic_summary.csv')
    old=ROOT/'pipeline/output/interpretability/elementary_full_data_20261019_01'
    oldstats=pd.read_csv(old/'metrics.csv').assign(parameters=57,stage='baseline')
    full=pd.concat([oldstats[['parameters','activation','arm','seed','stage','fit_rmse']],
                    stats[['parameters','activation','arm','seed','stage','fit_rmse']]])
    full.to_csv(out/'with_57_parameter_reference.csv',index=False)
    totals=energy.groupby(['parameters','activation','arm','seed','E']).prediction.sum().reset_index(name='total')
    totals.to_csv(out/'yield_totals.csv',index=False)
    totals.groupby(['parameters','activation','arm','E']).total.agg(['mean','std','min','max']).to_csv(out/'yield_totals_summary.csv')
    font=Path('C:/Windows/Fonts/msyh.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    final=pred[pred.stage=='refined']
    fig,axes=plt.subplots(2,3,figsize=(15.5,8),sharex=True,sharey=True)
    for i,count in enumerate(RUNS):
        for j,(e,g) in enumerate(target.groupby('E')):
            ax=axes[i,j];ax.plot(g.Z,g.Yield,'k.',ms=4,label='全部训练标签')
            for (activation,arm),label,c in zip(GROUPS,LABELS,PALETTE):
                q=final[(final.parameters==count)&(final.activation==activation)&(final.arm==arm)&(final.E==e)]
                q=q.groupby('Z').prediction.agg(['mean','min','max'])
                ax.plot(q.index,q['mean'],color=c,lw=1.5,label=label)
                ax.fill_between(q.index,q['min'],q['max'],color=c,alpha=.08)
            ax.set(title=f'{count} 参数；E={e:.3g} MeV',xlabel='电荷数 Z',ylim=(-.5,23),xlim=(23,71))
            if j==0:ax.set_ylabel('电荷产额')
            ax.grid(alpha=.12)
    fig.suptitle('全量 147 点：扩宽并延长优化后的拟合（三种子均值与范围）',fontsize=16)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.06,1,.95));fig.savefig(out/'capacity_fit_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
    e=target.E.min()
    for i,count in enumerate(RUNS):
        for j,(z0,z1) in enumerate([(35,42),(51,58)]):
            ax=axes[i,j];g=target[(target.E==e)&target.Z.between(z0,z1)]
            ax.plot(g.Z,g.Yield,'ko--',ms=4,lw=.9,label='训练标签')
            for (activation,arm),label,c in zip(GROUPS,LABELS,PALETTE):
                q=final[(final.parameters==count)&(final.activation==activation)&(final.arm==arm)&(final.E==e)&final.Z.between(z0,z1)]
                q=q.groupby('Z').prediction.mean()
                ax.plot(q.index,q.values,'o-',ms=3,lw=1.4,c=c,label=label)
            ax.set(title=f'{count} 参数；热中子 '+('轻峰' if j==0 else '重峰'),xlabel='电荷数 Z',ylim=(0,23))
            ax.set_xticks(np.arange(z0,z1+1));ax.grid(alpha=.15)
            if j==0:ax.set_ylabel('电荷产额')
    fig.suptitle('峰区放大：检查低能奇偶起伏是否恢复',fontsize=16)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.06,1,.95));fig.savefig(out/'thermal_peak_comparison.png',dpi=170);plt.close(fig)
    colors=plt.colormaps['turbo'](np.linspace(.06,.94,8))
    for (activation,arm),label in zip(GROUPS,LABELS):
        g=energy[(energy.activation==activation)&(energy.arm==arm)]
        mean=g.groupby(['parameters','E','Z']).prediction.mean().reset_index()
        ymax=float(np.ceil(mean.prediction.max()*1.08/5)*5)
        fig,axes=plt.subplots(1,2,figsize=(13,6.5),sharey=True)
        for ax,count in zip(axes,RUNS):
            for e,c in zip(np.arange(0,15,2),colors):
                q=mean[(mean.parameters==count)&(mean.E==e)]
                ax.plot(q.Z,q.prediction,c=c,lw=1.8,ls='--' if e in [0,14] else '-',label=f'{e} MeV')
            ax.set(title=f'{count} 参数',xlabel='电荷数 Z',xlim=(23,71),ylim=(0,ymax));ax.grid(alpha=.15)
        axes[0].set_ylabel('电荷产额')
        fig.suptitle(label+'：两种小网络的能量依赖',fontsize=17)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.92),ncol=8,frameon=False)
        fig.text(.06,.025,'全部 147 点训练；三种子平均；未重归一化；0 MeV 近似热中子，中间能区没有目标真值。',fontsize=10)
        fig.tight_layout(rect=(0,.06,1,.82))
        for ext in ['png','svg']:fig.savefig(out/f'energy_{activation}_{arm}.{ext}',dpi=170)
        plt.close(fig)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    audit=dict(status='complete',models=24,stage_checkpoints_verified=48,target_rows_per_model=147,
        target_data_identical_across_widths=True,no_validation_or_test=True,
        fitting_errors_reproduced=True,checkpoint_hashes_unchanged=True,
        source_formulas_and_raw_data_unchanged=True,checkpoints=hashes)
    (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(summary.to_string());print('OPTIMIZATION\n'+pd.DataFrame(progress).to_string(index=False))
    print('TOTAL_RANGE\n'+totals.groupby(['parameters','activation','arm','E']).total.mean().groupby(['parameters','activation','arm']).agg(['min','max']).to_string())
    print('COMPLETE '+str(out))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output-id',default='elementary_capacity_comparison_20261019_01')
    args=parser.parse_args();torch.set_num_threads(1);run(args.output_id)
