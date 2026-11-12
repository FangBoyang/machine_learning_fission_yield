"""Readable main-arm diagnostics, full-range controls, and symbolic failure."""
from pathlib import Path
import copy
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
from interpretability.fixed_shape_edges import FixedModel,load_model,tensor,shape_digest
from analyze_fixed_shape_study import LABELS,COLORS,line_band,parity_proxy
from run_fixed_shape_study import OUT,ARMS
from run_modified_edge_study import write_json


def run():
    dest=OUT/'analysis'
    font=Path('C:/Windows/Fonts/msyh.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    proxy=pd.read_csv(dest/'descriptors.csv');linear=pd.read_csv(dest/'linear_control.csv')
    ly=linear.prediction.to_numpy().reshape(141,49)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ax,metric,title in zip(axes,['total','valley','parity_proxy'],['总产额（未归一化）','谷区均值 Z=44—48','局部奇偶幅度代理（去三次趋势）']):
        for arm in list(ARMS)[:4]:
            line_band(ax,proxy[proxy.arm==arm].rename(columns={metric:'prediction'}),'E',COLORS[arm],LABELS[arm])
        control=ly.sum(1) if metric=='total' else ly[:,21:26].mean(1) if metric=='valley' else parity_proxy(ly)
        ax.plot(np.linspace(0,14,141),control,'k--',lw=1,label='三点线性插值')
        ax.set(title=title,xlabel='能量 E / MeV');ax.grid(alpha=.12)
    axes[0].axhline(200,c='black',ls=':',lw=1)
    fig.suptitle('四组主对照：固定局部边函数仍不能保证整体能量响应',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.15,1,.94));fig.savefig(dest/'diagnostics_main.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for arm in ARMS:
        for ax in axes:line_band(ax,proxy[proxy.arm==arm].rename(columns={'total':'prediction'}),'E',COLORS[arm],LABELS[arm])
    for ax in axes:
        ax.axhline(200,c='black',ls=':',lw=1);ax.set(xlabel='能量 E / MeV',ylabel='总产额');ax.grid(alpha=.12)
    axes[0].set_yscale('log');axes[0].set_title('全部范围（对数纵轴），保留发散种子')
    axes[1].set(title='参考总量附近放大',ylim=(150,300))
    fig.suptitle('全部对照：无奇偶 tanh 的一个种子总量超过 1.3 万',fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.17,1,.93));fig.savefig(dest/'controls_totals_full.png',dpi=170);plt.close(fig)
    local=pd.read_csv(OUT/'seed1/source/compact/predictions.csv')
    joint=pd.read_csv(OUT/'seed1/source/joint_compact/predictions.csv')
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,z in zip(axes.flat,[38,40,46,50,54,56]):
        g=joint[joint.Z==z];q=local[local.Z==z]
        ax.plot(g.E,g.source,c='black',label='GEF 源网络')
        ax.plot(g.E,g.compact,c='#00866a',ls='--',label='全图联合校准后的简式')
        ax.plot(q.E,q.compact,c='#c57d16',ls=':',label='逐边拟合的简式')
        ax.set(title=f'Z={z}',xlabel='能量 E / MeV',ylabel='电荷产额');ax.grid(alpha=.12)
    fig.suptitle('简式替换仍未过关：全图误差小，不等于能量曲线保真',fontsize=16)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.94));fig.savefig(dest/'joint_symbolic_fidelity.png',dpi=170);plt.close(fig)
    formula=json.loads((OUT/'seed1/source/selected_edges.json').read_text())
    initial=FixedModel('modified','modified',seed=1,formula=formula)
    trained,_=load_model(OUT/'seed1/both/selected.pth')
    initial_layer=copy.deepcopy(initial.baseline.layers[0]);trained_layer=copy.deepcopy(trained.baseline.layers[0])
    with torch.no_grad():initial_layer.a.fill_(1.);trained_layer.a.fill_(1.)
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    errors=[]
    for i in [0,1]:
        u=np.linspace(-1,1,241);x=np.zeros((241,3));x[:,i]=u
        with torch.no_grad():
            a=initial_layer.edge_values(tensor(x)).numpy()[:,:,i]
            b=trained_layer.edge_values(tensor(x)).numpy()[:,:,i]
        physical=47+24*u if i==0 else 7+7*u
        for j in range(4):
            ax=axes[i,j];ax.plot(physical,a[:,j],c='black',label='源函数')
            ax.plot(physical,b[:,j],'--',c='#ca5b28',label='二阶段训练后')
            ax.set(title=f'第一层 {"Z" if i==0 else "E"} → 节点 {j+1}',xlabel='Z' if i==0 else 'E / MeV',ylabel='边函数值');ax.grid(alpha=.12)
            errors.append(float(np.max(abs(a[:,j]-b[:,j]))))
    fig.suptitle('GEF 学得的函数形状逐项不变｜外部连接权重不计入此图',fontsize=16)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.07,1,.94));fig.savefig(dest/'fixed_edge_functions.png',dpi=170);plt.close(fig)
    write_json(dest/'supplemental_audit.json',dict(edge_plot_max_error=max(errors),
        whole_shape_digest_equal=shape_digest(initial)==shape_digest(trained),
        joint_compact_accepted=False,additional_plots=4))
    capacity=[];cp=[];cd=[]
    for seed in [1,2,3]:
        folder=OUT/f'capacity_seed{seed}'
        assert json.loads((folder/'protocol.json').read_text())['status']=='complete'
        capacity.append(json.loads((folder/'metrics.json').read_text()))
        cp.append(pd.read_csv(folder/'target_predictions.csv').assign(seed=seed))
        cd.append(pd.read_csv(folder/'dense_predictions.csv').assign(seed=seed))
    capacity=pd.DataFrame(capacity);capacity.to_csv(dest/'capacity_metrics.csv',index=False)
    cp=pd.concat(cp,ignore_index=True);cd=pd.concat(cd,ignore_index=True)
    cp.to_csv(dest/'capacity_target_predictions.csv',index=False);cd.to_csv(dest/'capacity_dense_predictions.csv',index=False)
    main_pred=pd.read_csv(dest/'target_predictions.csv');main_dense=pd.read_csv(dest/'dense_predictions.csv')
    target=pd.read_csv(OUT/'target.csv')
    fig,axes=plt.subplots(1,3,figsize=(15,5),sharey=True)
    for ax,(e,g) in zip(axes,target.groupby('E')):
        for arm in ['tanh_none','both']:
            line_band(ax,main_pred[(main_pred.arm==arm)&(main_pred.E==e)],'Z',COLORS[arm],LABELS[arm]+'（58 参数）')
        line_band(ax,cp[cp.E==e],'Z','#8546a0','固定 tanh＋奇偶先验（146 参数）','--')
        ax.scatter(g.Z,g.Yield,c='black',s=15,label='全部训练标签',zorder=10)
        ax.set(title='近似热中子' if e<.01 else f'{e:.3g} MeV',xlabel='电荷数 Z',xlim=(30,62));ax.grid(alpha=.12)
    axes[0].set_ylabel('电荷产额');fig.suptitle('容量敏感性：基本 tanh 扩至 146 参数后也能拟合双峰和奇偶',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.17,1,.94));fig.savefig(dest/'capacity_fit.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    for ax,z in zip(axes[:2],[38,46]):
        line_band(ax,main_dense[(main_dense.arm=='both')&(main_dense.Z==z)],'E',COLORS['both'],'固定 GEF 边（58 参数）')
        line_band(ax,cd[cd.Z==z],'E','#8546a0','固定 tanh（146 参数）','--')
        q=linear[linear.Z==z];ax.plot(q.E,q.prediction,'k:',label='三点线性插值')
        q=target[target.Z==z];ax.scatter(q.E,q.Yield,c='black',s=20,zorder=10)
        ax.set(title=f'Z={z}',xlabel='能量 E / MeV',ylabel='电荷产额');ax.grid(alpha=.12)
    q=cd.groupby(['seed','E']).prediction.sum().reset_index()
    line_band(axes[2],q,'E','#8546a0','固定 tanh（146 参数）','--')
    q=main_dense[main_dense.arm=='both'].groupby(['seed','E']).prediction.sum().reset_index()
    line_band(axes[2],q,'E',COLORS['both'],'固定 GEF 边（58 参数）')
    axes[2].axhline(200,c='black',ls=':',lw=1)
    axes[2].set(title='总产额（未归一化）',xlabel='能量 E / MeV',ylabel='总产额');axes[2].grid(alpha=.12)
    fig.suptitle('已知点拟合更好，仍不保证中间能量预测稳定',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.12,1,.94));fig.savefig(dest/'capacity_energy.png',dpi=170);plt.close(fig)
    write_json(dest/'capacity_summary.json',dict(rmse_mean=float(capacity.fit_rmse.mean()),
        rmse_std=float(capacity.fit_rmse.std()),total_min=float(capacity.total_min.min()),
        total_max=float(capacity.total_max.max()),total_rms_mean=float(capacity.total_rms_deviation_200.mean()),
        parameters=146,designation='bounded post-hoc capacity sensitivity, not matched capacity'))
    print('SUPPLEMENTAL_COMPLETE',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);run()
