"""Summarize the primary trial and bounded diagnostics without hiding failures."""
from pathlib import Path
import json
import os
import sys
import hashlib
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE=ROOT/'pipeline/output/interpretability'
PRIMARY=BASE/'modified_edge_transfer_comparison_20261019_01'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    out=BASE/'modified_edge_transfer_final_20261019_01';out.mkdir(exist_ok=False)
    source_rows=[];target_rows=[];holdout_predictions=[];curves=[];all_manifests=[]
    primary_metrics=pd.read_csv(PRIMARY/'metrics.csv')
    primary_behavior=pd.read_csv(PRIMARY/'energy_behavior.csv')
    original_source=pd.read_csv(PRIMARY/'source_dense.csv')
    for seed in [1,2,3]:
        diag=BASE/f'modified_edge_diagnostic_s{seed}_20261019_01'
        repair=BASE/f'modified_edge_split_grid_s{seed}_20261019_01'
        md,mr=read(diag/'manifest.json'),read(repair/'manifest.json')
        assert md['status']==mr['status']=='complete'
        all_manifests += [md,mr]
        for name,m in [('original',md['source_holdout_metrics']),('energy_grid3',mr['source_holdout'])]:
            source_rows.append(dict(seed=seed,variant=name,training_rmse=m['training_rmse'],heldout_rmse=m['heldout_rmse']))
        hp=pd.read_csv(diag/'source_energy_holdout/predictions.csv');hp['variant']='original';hp['seed']=seed
        holdout_predictions.append(hp)
        hp=pd.read_csv(repair/'source_holdout/predictions.csv');hp['variant']='energy_grid3';hp['seed']=seed
        holdout_predictions.append(hp)
        for variant,folder,metric in [('original_fixed_energy',diag,read(diag/'fixed_energy_metrics.json')),
            ('grid3_both',repair/'both',read(repair/'both/metrics.json')),
            ('grid3_fixed_energy',repair/'fixed_energy',read(repair/'fixed_energy/metrics.json'))]:
            target_rows.append(dict(variant=variant,**metric))
            d=pd.read_csv(folder/'dense_predictions.csv');d['variant']=variant;d['seed']=seed;curves.append(d)
    source_rows=pd.DataFrame(source_rows);target_rows=pd.DataFrame(target_rows)
    source_rows.to_csv(out/'source_holdout.csv',index=False);target_rows.to_csv(out/'followup_metrics.csv',index=False)
    curves=pd.concat(curves,ignore_index=True);curves.to_csv(out/'followup_dense.csv',index=False)
    hp=pd.concat(holdout_predictions,ignore_index=True);hp.to_csv(out/'source_holdout_predictions.csv',index=False)
    lines=[]
    for arm,g in primary_metrics.groupby('arm'):
        b=primary_behavior[primary_behavior.arm==arm]
        lines.append(dict(variant=arm,parameters=int(g.trainable_parameters.iloc[0]),rmse_mean=g.fit_rmse.mean(),
            rmse_std=g.fit_rmse.std(),total_min=b.total_min.min(),total_max=b.total_max.max(),
            drift_mean=b.total_rms_deviation_200.mean()))
    for variant,g in target_rows.groupby('variant'):
        lines.append(dict(variant=variant,parameters=int(g.trainable_parameters.iloc[0]),rmse_mean=g.fit_rmse.mean(),
            rmse_std=g.fit_rmse.std(),total_min=g.total_min.min(),total_max=g.total_max.max(),
            drift_mean=g.total_rms_deviation_200.mean()))
    summary=pd.DataFrame(lines);summary.to_csv(out/'all_summary.csv',index=False)
    font=Path('C:/Windows/Fonts/msyh.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(14,5),sharey=True)
    for ax,energy in zip(axes,[4.,10.]):
        q=hp[np.isclose(hp.E,energy,atol=1e-6)]
        truth=q.query('variant == "original" and seed == 1').sort_values('Z')
        ax.plot(truth.Z,truth.Yield,'ko',ms=4,label='留出的 GEF 标签')
        ax.plot(truth.Z,truth.linear_interpolation,c='#777777',ls='--',label='逐电荷线性插值')
        for variant,c,label in [('original','#c26329','能量网格 24'),('energy_grid3','#0072b2','能量网格 3')]:
            g=q[q.variant==variant].groupby('Z').prediction.agg(['mean','min','max'])
            ax.plot(g.index,g['mean'],c=c,label=label)
            ax.fill_between(g.index,g['min'],g['max'],color=c,alpha=.12)
        ax.set(title=f'{energy:g} MeV 未参与源模型拟合',xlabel='电荷数 Z');ax.grid(alpha=.12)
    axes[0].set_ylabel('电荷产额')
    fig.suptitle('先检验一阶段：GEF 能量留出诊断',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.10,1,.94));fig.savefig(out/'source_holdout.png',dpi=170);plt.close(fig)
    # Every seed is displayed separately, so ensemble cancellation is visible.
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
    for col,seed in enumerate([1,2,3]):
        src0=original_source[original_source.seed==seed].groupby('E').prediction.sum()
        src1=pd.read_csv(BASE/f'modified_edge_split_grid_s{seed}_20261019_01/source/dense_predictions.csv').groupby('E').prediction.sum()
        axes[0,col].plot(src0.index,src0,c='#c26329',label='源网络：能量网格 24')
        axes[0,col].plot(src1.index,src1,c='#0072b2',label='源网络：能量网格 3')
        for variant,c,label in [('original_fixed_energy','#c26329','原源模型：整段保留能量响应'),
            ('grid3_both','#009e73','网格 3：自由调整 modified 边'),
            ('grid3_fixed_energy','#0072b2','网格 3：整段保留能量响应')]:
            g=curves[(curves.seed==seed)&(curves.variant==variant)].groupby('E').prediction.sum()
            axes[1,col].plot(g.index,g,c=c,label=label)
        for row in [0,1]:
            axes[row,col].axhline(200,c='k',ls=':',lw=1)
            axes[row,col].set(title=f'种子 {seed}'+('：GEF 一阶段' if row==0 else '：三点适配之后'),xlabel='E / MeV',ylabel='总产额')
            axes[row,col].grid(alpha=.12)
    fig.suptitle('源模型分辨率与二阶段自由度：总产额诊断',fontsize=16)
    h0,l0=axes[0,0].get_legend_handles_labels();h1,l1=axes[1,0].get_legend_handles_labels()
    fig.legend(h0+h1,l0+l1,loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.14,1,.95));fig.savefig(out/'repair_totals.png',dpi=170);plt.close(fig)
    q=curves[curves.variant=='grid3_fixed_energy']
    fig,axes=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[3,1]})
    colors=plt.colormaps['turbo'](np.linspace(.06,.94,8))
    for color,e in zip(colors,np.arange(0,15,2)):
        g=q[np.isclose(q.E,e,atol=1e-8)].groupby('Z').prediction.agg(['mean','min','max'])
        for ax in axes:
            ax.plot(g.index,g['mean'],c=color,lw=1.7,ls='--' if e in [0,14] else '-',label=f'{e:g} MeV')
            ax.fill_between(g.index,g['min'],g['max'],color=color,alpha=.08)
    axes[0].set(xlim=(23,71),xlabel='电荷数 Z',ylabel='电荷产额')
    axes[1].set(xlim=(43,49),xlabel='电荷数 Z',title='谷区放大')
    valley=q[q.Z.between(43,49)];axes[1].set_ylim(0,max(.5,valley.prediction.max()*1.05))
    for ax in axes:ax.grid(alpha=.12)
    fig.suptitle('能量网格 3 + 整段保留源能量响应（仅允许总幅度适配）',fontsize=16,x=.06,ha='left')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.90),ncol=4,frameon=False)
    fig.text(.06,.025,'这是受限诊断模型，非最终物理公式；均值与三个种子范围；中间目标产额尚无独立验证。',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.77));fig.savefig(out/'split_fixed_energy_slices.png',dpi=170);plt.close(fig)
    # Grouped fit curves for the bounded repair, including the ordinary baseline.
    frames=[]
    for seed in [1,2,3]:
        for arm in ['both','fixed_energy']:
            f=pd.read_csv(BASE/f'modified_edge_split_grid_s{seed}_20261019_01/{arm}/target_predictions.csv')
            frames.append(f.assign(seed=seed,variant=arm))
    pp=pd.concat(frames,ignore_index=True)
    fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True)
    for ax,e in zip(axes,sorted(pp.E.unique())):
        truth=pp[(pp.E==e)&(pp.seed==1)&(pp.variant=='both')]
        ax.plot(truth.Z,truth.Yield,'ko',ms=3.5,label='全部训练标签')
        for arm,c,label in [('both','#009e73','自由调整 modified 边'),('fixed_energy','#0072b2','整段保留源能量响应')]:
            g=pp[(pp.E==e)&(pp.variant==arm)].groupby('Z').prediction.agg(['mean','min','max'])
            ax.plot(g.index,g['mean'],c=c,label=label)
            ax.fill_between(g.index,g['min'],g['max'],color=c,alpha=.12)
        ax.set(title='近似热中子' if e<.01 else f'{e:.3g} MeV',xlabel='电荷数 Z');ax.grid(alpha=.12)
    axes[0].set_ylabel('电荷产额')
    fig.suptitle('修正源能量分辨率后的三点拟合',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.95));fig.savefig(out/'repair_fit.png',dpi=170);plt.close(fig)
    result=dict(status='complete',primary_target_models=18,diagnostic_target_models=3,repair_target_models=6,
        source_models_primary=3,source_models_original_holdout=3,source_models_repair_full=3,source_models_repair_holdout=3,
        preliminary_source_pilot=1,all_147_targets=True,no_target_holdout=True,
        manifests=all_manifests,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))
    print(source_rows.to_string(index=False))
    print('COMPLETE '+str(out))


if __name__=='__main__':main()
