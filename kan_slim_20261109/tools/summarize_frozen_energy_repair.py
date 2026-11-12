"""Independent export checks and scientific figures for the bounded repair."""
from pathlib import Path
import importlib.util
import json
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams['font.family']=font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
OUT=ROOT/'pipeline/output/interpretability/frozen_energy_repair_20261020_01'
SOURCE=ROOT/'pipeline/output/interpretability/two_input_compositional_20261020_01'
DEST=OUT/'analysis';DEST.mkdir(exist_ok=True)
arms=['fixed_energy_raw','fixed_energy_normalized']
labels={'fixed_energy_raw':'固定源能量响应，只调整基线与幅度',
        'fixed_energy_normalized':'固定源能量响应＋训练内总量归一化'}
metrics=[];frames=[];preds=[];audit=[]
for seed in [1,2,3]:
    assert json.loads((OUT/f'seed{seed}/status.json').read_text())['status']=='complete'
    metrics.append(pd.read_csv(OUT/f'seed{seed}/metrics.csv'))
    for arm in arms:
        folder=OUT/f'seed{seed}'/arm
        spec=importlib.util.spec_from_file_location(f'repair{seed}{arm}',folder/'formula_numpy.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        p=pd.read_csv(folder/'dense_predictions.csv')
        independent=module.yield_ze(p.Z,p.E)
        np.testing.assert_allclose(independent,p.prediction,atol=1e-9,rtol=1e-9)
        frames.append(p.assign(seed=seed,arm=arm))
        preds.append(pd.read_csv(folder/'target_predictions.csv').assign(seed=seed,arm=arm))
        audit.append(dict(seed=seed,arm=arm,export_max_error=float(abs(independent-p.prediction).max())))
m=pd.concat(metrics);q=pd.concat(frames);p=pd.concat(preds)
m.to_csv(DEST/'metrics.csv',index=False);q.to_csv(DEST/'predictions.csv',index=False)
summary=m.groupby('arm').agg(rmse_mean=('fit_rmse','mean'),rmse_std=('fit_rmse','std'),
    total_min=('total_min','min'),total_max=('total_max','max'),gain_min=('gain','min'),gain_max=('gain','max'))
summary.to_csv(DEST/'summary.csv')
palette=plt.cm.turbo(np.linspace(.05,.95,8))
for arm in arms:
    fig,axes=plt.subplots(1,2,figsize=(14,6.3),gridspec_kw={'width_ratios':[3.3,1]})
    for e,c in zip(range(0,15,2),palette):
        a=q[(q.arm==arm)&np.isclose(q.E,e)].groupby('Z').prediction.agg(['mean','min','max'])
        for ax in axes:
            ax.plot(a.index,a['mean'],color=c,label=f'{e} MeV',ls='--' if e in [0,14] else '-',lw=1.8)
            ax.fill_between(a.index,a['min'],a['max'],color=c,alpha=.12)
    axes[0].set(xlim=(27,65),xlabel='电荷数 Z',ylabel='电荷产额',
                ylim=(0,max(22,1.05*q[q.arm==arm].prediction.max())))
    axes[1].set(xlim=(43,49),xlabel='电荷数 Z',title='谷区放大',ylim=(0,4.1))
    for ax in axes:ax.grid(alpha=.13)
    fig.suptitle(labels[arm],x=.065,ha='left',fontsize=17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.90),
               ncol=4,frameon=False)
    fig.text(.065,.055,'输入仅 Z/E；全部 147 点；26 个可训练参数；三种子均值与范围。',fontsize=10)
    fig.text(.065,.025,'GEF 边形状固定，整个源能量分支也固定；这是事后修复试验，中间曲线尚无独立目标验证。',fontsize=10)
    fig.tight_layout(rect=(0,.09,1,.76));fig.savefig(DEST/(arm+'.png'),dpi=170);plt.close(fig)
target=pd.read_csv(SOURCE/'target.csv')
old=pd.read_csv(SOURCE/'analysis/target_predictions.csv')
fig,axes=plt.subplots(1,3,figsize=(15,4.8),sharey=True)
for ax,(e,g) in zip(axes,target.groupby('E')):
    ax.plot(g.Z,g.Yield,'ko',ms=3,label='全部目标标签')
    choices=[(old[(old.arm=='both')&np.isclose(old.E,e)],'#999999','原两核 GEF'),
             (p[(p.arm==arms[0])&np.isclose(p.E,e)],'#d58b16','修复：未归一化'),
             (p[(p.arm==arms[1])&np.isclose(p.E,e)],'#00876d','修复：训练内归一化')]
    for f,c,label in choices:
        a=f.groupby('Z').prediction.agg(['mean','min','max'])
        ax.plot(a.index,a['mean'],c=c,label=label)
        ax.fill_between(a.index,a['min'],a['max'],color=c,alpha=.1)
    ax.set(title='近热中子' if e<.01 else f'{e:.2g} MeV',xlim=(31,62),xlabel='电荷数 Z')
    ax.grid(alpha=.13)
axes[0].set_ylabel('电荷产额')
fig.suptitle('已知点拟合：稳定性改善伴随拟合误差上升',fontsize=16)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=(0,.12,1,.93));fig.savefig(DEST/'target_fit.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5))
for seed in [1,2,3]:
    f=q[(q.seed==seed)&(q.arm==arms[0])].groupby('E').prediction.sum()
    ax.plot(f.index,f.values,label=f'未归一化，种子 {seed}')
ax.axhline(200,c='k',ls='--',label='归一化组：按构造严格为 200')
ax.set(xlabel='能量 E / MeV',ylabel='总产额',title='冻结完整能量响应后，原始总量也恢复稳定')
ax.grid(alpha=.13);ax.legend(frameon=False);fig.tight_layout()
fig.savefig(DEST/'totals.png',dpi=170);plt.close(fig)
(OUT/'completion.json').write_text(json.dumps(dict(status='complete',repair_models=6,
    parameters_each=26,target_rows=147,target_holdout=0,exports=audit,
    independent_intermediate_target_validation=False,
    interpretation='posthoc warm-start repair, not a new fair attribution experiment; normalization is an imposed constraint'),
    indent=2,ensure_ascii=False),encoding='utf-8')
print(summary.to_string())
