"""Audit fixed-function transfer and plot all seeds without target truth leakage."""
from pathlib import Path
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from interpretability.fixed_shape_edges import load_model, shape_digest, numpy_predict
from run_modified_edge_study import predict, grid, write_json, sha
from run_fixed_shape_study import OUT, ARMS

LABELS={'tanh_none':'固定 tanh＋奇偶先验','baseline_only':'仅基线使用 GEF 边',
    'energy_only':'仅能量核使用 GEF 边','both':'两核均用固定 GEF 边',
    'relu_none':'固定 ReLU＋奇偶先验','tanh_no_parity':'固定 tanh，无奇偶输入'}
COLORS=dict(zip(ARMS,['#555555','#c57d16','#2466ab','#00866a','#a45c98','#999999']))


def parity_proxy(y):
    """Seven-charge local cubic detrending plus an alternating coefficient.

    An observable proxy only: finite windows cannot uniquely identify a
    nuclear pairing mechanism separately from all smooth-shape changes.
    """
    z=np.arange(23,72)
    values=[]
    for c in list(range(35,42))+list(range(51,58)):
        ids=np.flatnonzero(abs(z-c)<=3)
        d=(z[ids]-c)/3
        design=np.column_stack([np.ones(7),d,d*d,d**3,(-1.)**z[ids]])
        values.append(y[:,ids]@np.linalg.pinv(design)[-1])
    return np.mean(np.abs(values),axis=0)


def line_band(ax, frame, x, color, label, style='-'):
    s=frame.groupby(x).prediction.agg(['mean','min','max'])
    ax.plot(s.index,s['mean'],c=color,lw=1.7,label=label,ls=style)
    ax.fill_between(s.index,s['min'],s['max'],color=color,alpha=.10)


def run():
    dest=OUT/'analysis';dest.mkdir(exist_ok=True)
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==v for p,v in protocol['inputs'].items())
    assert all(sha(ROOT/p)==v for p,v in protocol['code_hashes'].items())
    target=pd.read_csv(OUT/'target.csv');gef=pd.read_csv(OUT/'source.csv')
    tables={k:[] for k in ['metrics','target_predictions','dense_predictions','energy_slices']}
    sources=[]; audits=[]; optimization=[]; source_rows=[]; compact=[]
    dense=grid(np.linspace(0,14,141))
    for seed in [1,2,3]:
        folder=OUT/f'seed{seed}'
        status=json.loads((folder/'transfer_status.json').read_text())
        assert status['status']=='complete'
        source_rows.append(dict(seed=seed,**status['source_fit']))
        compact.append(dict(seed=seed,selected_formula=status['selected_formula'],**status['compact']))
        sources.append(pd.read_csv(folder/'source/dense_predictions.csv').assign(seed=seed))
        tables['metrics'].append(pd.read_csv(folder/'metrics.csv'))
        for arm in ARMS:
            p=folder/arm
            for key in ['target_predictions','dense_predictions','energy_slices']:
                tables[key].append(pd.read_csv(p/(key+'.csv')).assign(seed=seed,arm=arm))
            m,saved=load_model(p/'selected.pth')
            assert len(list(m.parameters()))==12
            assert sum(v.numel() for v in m.parameters())==58
            assert all(n.endswith(('.a','.bias')) for n,v in m.named_parameters())
            assert shape_digest(m)==saved['metadata']['frozen_shape_digest']
            expected=tables['dense_predictions'][-1].prediction.to_numpy()
            np.testing.assert_allclose(predict(m,dense),expected,atol=1e-12,rtol=1e-12)
            independent=numpy_predict(m.export(),dense.Z,dense.E)
            np.testing.assert_allclose(independent,expected,atol=1e-8,rtol=1e-9)
            # Inspect every derivative-free checkpoint selection: all recorded target labels were used.
            history=pd.read_csv(p/'history.csv')
            np.testing.assert_allclose(history.objective.min(),saved['metadata']['selected_objective'],rtol=1e-10)
            optimization.append(dict(seed=seed,arm=arm,baseline_rmse=saved['metadata']['baseline_rmse'],
                final_rmse=saved['metadata']['fit_rmse'],best_step=saved['metadata']['best_step'],
                last10_objective_relative_change=float(history.objective.iloc[-1]/history.objective.iloc[-10]-1)))
            audits.append(dict(seed=seed,arm=arm,parameters=58,frozen_shape_verified=True,
                prediction_reload=True,numpy_max_error=float(abs(independent-expected).max()),
                checkpoint_sha256=sha(p/'selected.pth')))
    tables={k:pd.concat(v,ignore_index=True) for k,v in tables.items()}
    for k,v in tables.items():v.to_csv(dest/(k+'.csv'),index=False)
    pd.DataFrame(source_rows).to_csv(dest/'source_fits.csv',index=False)
    pd.DataFrame(compact).to_csv(dest/'compact_checks.csv',index=False)
    pd.DataFrame(optimization).to_csv(dest/'optimization.csv',index=False)
    source=pd.concat(sources,ignore_index=True);source.to_csv(dest/'source_dense.csv',index=False)
    scores=tables['metrics'];pred=tables['target_predictions'];dp=tables['dense_predictions'];slices=tables['energy_slices']
    summary=scores.groupby('arm').agg(rmse_mean=('fit_rmse','mean'),rmse_std=('fit_rmse','std'),
        total_min=('total_min','min'),total_max=('total_max','max'),
        total_rms_mean=('total_rms_deviation_200','mean'),parameters=('trainable_parameters','first')).loc[list(ARMS)]
    summary.to_csv(dest/'summary.csv')
    # The target linear control sees exactly the same 147 labels.
    linear=dense.copy()
    linear['prediction']=np.nan
    for z,g in target.groupby('Z'):
        mask=linear.Z==z
        linear.loc[mask,'prediction']=np.interp(linear.loc[mask,'E'],g.E,g.Yield)
    linear.to_csv(dest/'linear_control.csv',index=False)
    ly=linear.prediction.to_numpy().reshape(141,49)
    behaviors=[];proxies=[]
    for (arm,seed),g in dp.groupby(['arm','seed']):
        y=g.pivot(index='E',columns='Z',values='prediction').to_numpy()
        src=source[source.seed==seed].pivot(index='E',columns='Z',values='prediction').to_numpy()
        behaviors.append(dict(arm=arm,seed=seed,
            energy_increment_source_rmse=float(np.sqrt(np.mean(((y-y[-1])-(src-src[-1]))**2))),
            baseline_source_rmse=float(np.sqrt(np.mean((y[-1]-src[-1])**2))),
            curvature_rms=float(np.sqrt(np.mean((np.diff(y,n=2,axis=0)/.01)**2))),
            linear_control_deviation_rmse=float(np.sqrt(np.mean((y-ly)**2)))))
        proxies.append(pd.DataFrame(dict(arm=arm,seed=seed,E=np.linspace(0,14,141),
            total=y.sum(1),valley=y[:,21:26].mean(1),parity_proxy=parity_proxy(y))))
    behavior=pd.DataFrame(behaviors);behavior.to_csv(dest/'energy_behavior.csv',index=False)
    proxy=pd.concat(proxies,ignore_index=True);proxy.to_csv(dest/'descriptors.csv',index=False)
    factor=scores.merge(behavior,on=['arm','seed']);factor['fit_mse']=factor.fit_rmse**2
    rows=[]
    for seed,g in factor.groupby('seed'):
        g=g.set_index('arm')
        for metric in ['fit_mse','total_rms_deviation_200','energy_increment_source_rmse']:
            a,b,c,d=[float(g.loc[arm,metric]) for arm in list(ARMS)[:4]]
            rows.append(dict(seed=seed,metric=metric,baseline_without_energy=b-a,
                energy_without_baseline=c-a,baseline_with_energy=d-c,energy_with_baseline=d-b,
                interaction=d-b-c+a))
    pd.DataFrame(rows).to_csv(dest/'factorial_contrasts.csv',index=False)
    font=Path('C:/Windows/Fonts/msyh.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    palette=plt.colormaps['turbo'](np.linspace(.06,.94,8))
    for arm in ARMS:
        fig,axes=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[3.3,1]})
        q=slices[slices.arm==arm]
        for color,(e,g) in zip(palette,q.groupby('E')):
            for ax in axes:
                line_band(ax,g,'Z',color,f'{e:g} MeV'+('（近似热中子）' if e==0 else ''),'--' if e in [0,14] else '-')
        axes[0].set(xlim=(23,71),xlabel='电荷数 Z',ylabel='电荷产额（恢复后的上游单位）')
        axes[1].set(xlim=(43,49),xlabel='电荷数 Z',title='谷区放大')
        ymax=q[q.Z.between(43,49)].prediction.max();axes[1].set_ylim(0,max(.4,float(ymax)*1.08))
        for ax in axes:ax.grid(alpha=.12)
        fig.suptitle(LABELS[arm]+'｜每隔 2 MeV 的电荷产额',x=.06,ha='left',fontsize=17)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.90),ncol=4,frameon=False)
        detail='ReLU 第一层 Z/E 有固定 +1 平移；不学习。' if arm=='relu_none' else '边函数形状固定；只训练连接权重、节点偏置。'
        fig.text(.06,.045,'每组 58 个可训练参数；全部 147 点训练。'+detail,fontsize=10)
        fig.text(.06,.015,'阴影：三个种子的最小—最大范围。中间能量没有独立目标标签验证；未作归一化。',fontsize=10)
        fig.tight_layout(rect=(0,.09,1,.76));fig.savefig(dest/f'energy_{arm}.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(15,10),sharex=True,sharey=False)
    for ax,arm in zip(axes.flat,list(ARMS)[:4]):
        for c,(e,g) in zip(palette,slices[slices.arm==arm].groupby('E')):
            line_band(ax,g,'Z',c,f'{e:g} MeV','--' if e in [0,14] else '-')
        ax.set(title=LABELS[arm],xlabel='电荷数 Z',ylabel='电荷产额',xlim=(28,64));ax.grid(alpha=.12)
    fig.suptitle('固定边函数的四组主对照｜共享奇偶先验、每组 58 个可训练参数',fontsize=17)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.955),ncol=8,frameon=False)
    fig.text(.07,.015,'各面板纵轴独立，保留异常值。线为三种子均值，阴影为范围；每隔 2 MeV，中间曲线尚无独立验证。',fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.91));fig.savefig(dest/'four_main_energy.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5),sharey=True)
    for ax,(e,g) in zip(axes,target.groupby('E')):
        ax.plot(g.Z,g.Yield,'ko',ms=3.2,label='全部训练标签',zorder=10)
        for arm in ARMS:
            line_band(ax,pred[(pred.arm==arm)&(pred.E==e)],'Z',COLORS[arm],LABELS[arm],'-' if arm in list(ARMS)[:4] else '--')
        ax.set(title='近似热中子' if e<.01 else f'{e:.3g} MeV',xlabel='电荷数 Z',xlim=(29,63));ax.grid(alpha=.12)
    axes[0].set_ylabel('电荷产额');fig.suptitle('三能量点全量拟合：固定函数、相同小型组合结构',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.14,1,.94));fig.savefig(dest/'target_fit.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    for ax,z in zip(axes.flat,[38,39,40,46,54,55]):
        for arm in list(ARMS)[:4]:
            line_band(ax,dp[(dp.arm==arm)&(dp.Z==z)],'E',COLORS[arm],LABELS[arm])
        q=linear[linear.Z==z];ax.plot(q.E,q.prediction,'k--',lw=1.2,label='三点线性插值')
        q=source[source.Z==z].groupby('E').prediction.mean();ax.plot(q.index,q.values,'k:',lw=1.2,label='GEF 源网络（非目标真值）')
        g=target[target.Z==z];ax.scatter(g.E,g.Yield,c='black',s=20,zorder=10)
        ax.set(title=f'Z={z}',xlabel='能量 E / MeV',ylabel='电荷产额');ax.grid(alpha=.12)
    fig.suptitle('固定电荷的能量演化与三点线性对照',fontsize=17)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.10,1,.94));fig.savefig(dest/'energy_evolution.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ax,metric,title in zip(axes,['total','valley','parity_proxy'],['总产额（未归一化）','谷区均值 Z=44—48','局部奇偶幅度代理（去三次趋势）']):
        for arm in ARMS:
            q=proxy[proxy.arm==arm].rename(columns={metric:'prediction'})
            line_band(ax,q,'E',COLORS[arm],LABELS[arm],'-' if arm in list(ARMS)[:4] else '--')
        control=ly.sum(1) if metric=='total' else ly[:,21:26].mean(1) if metric=='valley' else parity_proxy(ly)
        ax.plot(np.linspace(0,14,141),control,'k--',lw=1,label='三点线性插值')
        ax.set(title=title,xlabel='能量 E / MeV');ax.grid(alpha=.12)
    axes[0].axhline(200,c='k',ls=':',lw=1)
    fig.suptitle('形状固定后，组合网络的能量响应仍需独立检验',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.16,1,.94));fig.savefig(dest/'descriptors.png',dpi=170);plt.close(fig)
    # Per-seed totals ensure a favorable mean never hides one divergent run.
    fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True)
    for ax,seed in zip(axes,[1,2,3]):
        for arm in list(ARMS)[:4]:
            q=proxy[(proxy.arm==arm)&(proxy.seed==seed)]
            ax.plot(q.E,q.total,c=COLORS[arm],label=LABELS[arm])
        q=source[source.seed==seed].groupby('E').prediction.sum()
        ax.plot(q.index,q.values,'k:',label='GEF 源网络')
        ax.axhline(200,c='k',lw=.8,ls='--');ax.set(title=f'种子 {seed}',xlabel='能量 E / MeV',ylabel='总产额');ax.grid(alpha=.12)
    fig.suptitle('逐种子总量：固定局部边函数与固定全网络响应是两件事',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.12,1,.94));fig.savefig(dest/'totals_per_seed.png',dpi=170);plt.close(fig)
    selection=pd.read_csv(OUT/'source_selection.csv');chosen=json.loads((OUT/'source_selection.json').read_text())
    fig,ax=plt.subplots(figsize=(8,4.5))
    for i,eg in enumerate([1,3]):
        q=selection[selection.energy_grid==eg].sort_values('seed')
        ax.bar(np.arange(3)+(i-.5)*.30,q.selection_rmse,width=.28,label=f'E 网格 {eg}')
    ax.axhline(chosen['linear_source_selection_rmse'],ls='--',c='black',label='同一 GEF 训练点的线性插值')
    ax.set(xticks=np.arange(3),xticklabels=['种子 1','种子 2','种子 3'],ylabel='GEF 4、10 MeV 选择集 RMSE',title='源模型选择：目标 147 点没有拆分')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.12)
    fig.tight_layout();fig.savefig(dest/'source_selection.png',dpi=170);plt.close(fig)
    # Basic functions have exactly the same parity feature as transferred functions.
    fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True)
    for ax,(e,g) in zip(axes,target.groupby('E')):
        for arm in ['tanh_no_parity','tanh_none','both']:
            line_band(ax,pred[(pred.arm==arm)&(pred.E==e)],'Z',COLORS[arm],LABELS[arm])
        ax.scatter(g.Z,g.Yield,c='black',s=15,label='全部训练标签',zorder=10)
        ax.set(xlim=(33,43),title='近似热中子' if e<.01 else f'{e:.3g} MeV',xlabel='电荷数 Z');ax.grid(alpha=.12)
    axes[0].set_ylabel('电荷产额');fig.suptitle('拆开已有奇偶先验与 GEF 学得函数的收益',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.12,1,.94));fig.savefig(dest/'prior_control.png',dpi=170);plt.close(fig)
    write_json(dest/'audit.json',dict(status='complete',models=audits,input_and_code_hashes_unchanged=True,
        target_rows=147,target_holdout=0,source_models=9,target_models=18,
        source_selection=chosen,linear_target_totals=[float(ly.sum(1).min()),float(ly.sum(1).max())],
        plot_count=len(list(dest.glob('*.png')))))
    print(summary.to_string(),flush=True)
    print('ANALYSIS_COMPLETE '+str(dest),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);run()
