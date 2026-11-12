"""Plot audited interventions, explicitly labelled as posthoc diagnostics."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=ROOT/'pipeline/output/interpretability/two_input_failure_diagnosis_20261020_01'
SOURCE=ROOT/'pipeline/output/interpretability/two_input_compositional_20261020_01'
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams['font.family']=font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
frame=pd.read_csv(OUT/'predictions.csv')
target=pd.read_csv(SOURCE/'target.csv')
linear=pd.read_csv(SOURCE/'analysis/linear_control.csv')
palette=plt.cm.turbo(np.linspace(.05,.95,8))
fig,axes=plt.subplots(2,2,figsize=(14,10))
titles=['已训练的两核 GEF 模型','只做总量归一化（诊断后处理）',
        '恢复整个源能量分支（未重新拟合）','三点逐电荷线性插值（参照）']
kinds=['trained_both','post_normalize_only_diagnostic','restore_entire_source_energy_branch','linear']
for ax,title,kind in zip(axes.flat,titles,kinds):
    f=linear if kind=='linear' else frame[frame.intervention==kind]
    for e,c in zip(np.arange(0,15,2),palette):
        q=f[np.isclose(f.E,e)]
        g=q.groupby('Z').prediction.agg(['mean','min','max'])
        ax.plot(g.index,g['mean'],c=c,label=f'{e:g} MeV',ls='--' if e in [0,14] else '-')
        if kind!='linear':
            ax.fill_between(g.index,g['min'],g['max'],color=c,alpha=.12)
    ax.set(title=title,xlabel='电荷数 Z',ylabel='电荷产额',xlim=(29,63));ax.grid(alpha=.15)
fig.suptitle('失稳诊断：修正总量、保留源响应与能量插值是不同问题',fontsize=16)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',
           bbox_to_anchor=(.5,.95),ncol=8,frameon=False)
fig.text(.06,.02,'各面板纵轴独立；前三图为三种子均值与范围。诊断干预未重新训练，也未验证中间目标真值。',fontsize=10)
fig.tight_layout(rect=(0,.05,1,.89))
fig.savefig(OUT/'intervention_energy_slices.png',dpi=170);plt.close(fig)

path=pd.read_csv(OUT/'parameter_path.csv')
fig,axes=plt.subplots(1,2,figsize=(11,4.5))
for seed in [1,2,3]:
    p=path[path.seed==seed]
    axes[0].plot(p.alpha,p.fit_rmse,'o-',label=f'种子 {seed}')
    axes[1].plot(p.alpha,p.total_max,'o-',label=f'种子 {seed}')
axes[0].set(ylabel='全部 147 点拟合 RMSE',xlabel='参数插值比例',title='源参数 → 二阶段参数')
axes[1].set(ylabel='0—14 MeV 最大总产额',xlabel='参数插值比例',title='边函数形状始终不变')
axes[1].axhline(200,c='k',ls='--')
for ax in axes:ax.grid(alpha=.15);ax.legend(frameon=False)
fig.tight_layout();fig.savefig(OUT/'parameter_path.png',dpi=170);plt.close(fig)

print('Saved two diagnostic figures.')
print('Target totals:',target.groupby('E').Yield.sum().tolist())
print('GEF totals:',pd.read_csv(SOURCE/'source.csv').groupby('E').Yield.sum().tolist())
