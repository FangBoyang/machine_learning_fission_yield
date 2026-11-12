"""Compare retained JENDL adaptation, GEF energy shape and native edge simplicity."""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import torch
import joblib
from interpretability.charge_depth import load_checkpoint, encode, native_samples, native_graph
from interpretability.charge_pilot import predict, sha256

LABELS = dict(baseline='旧预训练 / 旧最终模型', slow_sqrt='低学习率', mixed='混合损失',
              energy='混合损失 + 能量约束', simple='再加样条正则', extended='延长 GEF', noisy='延长 GEF + 2% 噪声',
              identity_plain='线性底函数', identity_simple='线性底函数 + 样条正则')
COLORS = dict(baseline='#7a7a7a', energy='#1976b8', simple='#258b78', extended='#8363ac',
              noisy='#bd8c29', identity_plain='#bf6694', identity_simple='#d05732')


def savefig(fig, folder, name):
    for ext in ['png', 'svg']:
        fig.savefig(folder/f'{name}.{ext}', dpi=170)
    plt.close(fig)


def run(args):
    src = ROOT/'pipeline/output/interpretability'/args.training_run
    out = src/'analysis'
    out.mkdir(exist_ok=False)
    manifest = json.loads((src/'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    previous = src.parent/manifest['previous_run']
    target = pd.read_csv(src/'target_charge_data.csv', float_precision='round_trip')
    gef = pd.read_csv(src/'gef_charge_data.csv', float_precision='round_trip')
    tr = manifest['transform']
    e0 = tr['lower'][1]
    snapshots = [e0, .5, 2., 4., 6., 8., 10., 12., 14.]
    energies = np.unique(np.r_[np.linspace(e0,14,281), snapshots, target.E.unique(), gef.E.unique()])
    coords = pd.MultiIndex.from_product([energies, np.arange(23,72)], names=['E','Z']).to_frame(index=False)
    xx, tx = encode(coords,tr), encode(target,tr)
    # Recover upstream units only for displays. Metrics stay in historical CSV
    # units for a direct paired comparison; originals are never rewritten.
    scaler = joblib.load(ROOT/'data/yield_scaler.pkl')
    assert float(scaler.min_[0]) == 0.
    unit = float(1/scaler.scale_[0])
    rows, scores, ranges, edges, per_energy, audits, last_scores = [], [], [], [], [], [], []
    inputs = {}
    for seed in manifest['seeds']:
        for arm in ['baseline', *manifest['arms']]:
            path = previous/f'seed{seed}/deep/gef/selected.pth' if arm == 'baseline' else src/f'seed{seed}/{arm}/selected.pth'
            inputs[str(path.relative_to(ROOT))] = sha256(path)
            model, saved = load_checkpoint(path)
            yp, raw = predict(model,xx,tr)
            part = coords.assign(prediction=yp, raw=raw, seed=seed, arm=arm)
            rows.append(part)
            p, _ = predict(model,tx,tr)
            init_path = path if arm == 'baseline' else path.with_name('target_initial.pth')
            initial, _ = load_checkpoint(init_path)
            ip, _ = predict(initial,tx,tr)
            fitmask = target.split.eq('train').to_numpy()
            if arm != 'baseline':
                last, _ = load_checkpoint(path.with_name('last.pth'))
                lp, _ = predict(last,tx,tr)
                gp, _ = predict(last,encode(gef,tr),tr)
                pp = gef.assign(prediction=gp).pivot(index='E',columns='Z',values='prediction').sort_index()
                gg = gef.pivot(index='E',columns='Z',values='Yield').sort_index()
                de = (pp-pp.iloc[0])-(gg-gg.iloc[0])
                middle = gef.E.between(1,13).to_numpy()
                last_scores.append(dict(seed=seed,arm=arm,
                    train_rmse=float(np.mean((lp[fitmask]-target.Yield.to_numpy()[fitmask])**2)**.5),
                    validation_rmse=float(np.mean((lp[~fitmask]-target.Yield.to_numpy()[~fitmask])**2)**.5),
                    intermediate_source_rmse=float(np.mean((gp[middle]-gef.Yield.to_numpy()[middle])**2)**.5),
                    intermediate_delta_rmse=float(np.mean(de.loc[de.index.to_series().between(1,13)].to_numpy()**2)**.5)))
            for energy_value, f in target.assign(prediction=p, initial=ip).groupby('E'):
                for split in ['train','validation','all']:
                    g = f if split == 'all' else f[f.split == split]
                    per_energy.append(dict(seed=seed,arm=arm,E=energy_value,split=split,
                        rmse=float(np.mean((g.prediction-g.Yield)**2)**.5),
                        initial_rmse=float(np.mean((g.initial-g.Yield)**2)**.5),
                        rms_update=float(np.mean((g.prediction-g.initial)**2)**.5)))
            totals = part.groupby('E').prediction.sum()
            correction, residual = (p-ip)[fitmask], (target.Yield.to_numpy()-ip)[fitmask]
            scores.append(dict(seed=seed,arm=arm,target_rms_update=float(np.mean((p-ip)**2)**.5),
                training_update_alignment=float(np.dot(correction,residual)/(np.linalg.norm(correction)*np.linalg.norm(residual))) if np.linalg.norm(correction)>0 else float('nan'),
                continuous_total_min=float(totals.min()),continuous_total_max=float(totals.max()),
                negative_raw_fraction=float(np.mean(raw<0))))
            records, domain = native_samples(model,xx,n=241)
            ranges.extend(dict(seed=seed,arm=arm,**r) for r in domain)
            for r in records:
                t = (r['x']-r['x'].mean())/max(np.ptp(r['x']),1e-12)
                design = np.column_stack([np.ones(len(t)),t])
                fitted = design@np.linalg.lstsq(design,r['y'],rcond=None)[0]
                std = max(float(np.std(r['y'])),1e-12)
                nrmse = float(np.mean((fitted-r['y'])**2)**.5/std)
                edges.append(dict(seed=seed,arm=arm,edge=r['key'],layer=r['layer'],
                                  linear_nrmse=nrmse,linear_below_5pct=nrmse<=.05,output_std=std))
            generator = torch.Generator().manual_seed(900+seed)
            q = torch.rand((97,2),generator=generator,dtype=torch.float64)*2-1
            q.requires_grad_(True)
            a, b = model(q)[:,0], native_graph(model,q)
            err = float((a-b).abs().max().detach())
            ga, = torch.autograd.grad(a.sum(),q)
            gb, = torch.autograd.grad(b.sum(),q)
            graderr = float((ga-gb).abs().max())
            assert err < 1e-11 and graderr < 1e-10
            stored = pd.read_csv(src/'predictions.csv',float_precision='round_trip')
            stored = stored[(stored.seed==seed)&(stored.arm==arm)&(stored.stage=='selected')]
            np.testing.assert_allclose(stored.prediction,p,atol=2e-12,rtol=2e-12)
            audits.append(dict(seed=seed,arm=arm,native_max_error=err,input_gradient_max_error=graderr,
                               saved_prediction_max_error=float(np.max(abs(stored.prediction-p)))))
    prediction = pd.concat(rows,ignore_index=True)
    prediction.to_csv(out/'energy_predictions.csv',index=False)
    grouped = prediction.groupby(['arm','E','Z']).prediction.agg(['mean','min','max']).reset_index()
    grouped.to_csv(out/'energy_summary.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'continuous_scores.csv',index=False)
    pd.DataFrame(per_energy).to_csv(out/'target_energy_scores.csv',index=False)
    pd.DataFrame(ranges).to_csv(out/'activation_ranges.csv',index=False)
    pd.DataFrame(edges).to_csv(out/'linear_edge_scores.csv',index=False)
    pd.DataFrame(last_scores).to_csv(out/'last_checkpoint_scores.csv',index=False)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Microsoft YaHei','SimHei','Noto Sans CJK SC'] if f in fonts),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'svg.fonttype':'path',
        'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    for name, arms in [('energy_adaptation',['baseline','energy','identity_simple']),
                       ('energy_pretraining',['baseline','extended','noisy']),
                       ('energy_identity_control',['baseline','identity_plain','identity_simple'])]:
        fig,axes=plt.subplots(2,3,figsize=(13.2,7.7),sharex=True)
        for ax,z in zip(axes.flat,[38,40,46,50,54,56]):
            for arm in arms:
                g=grouped[(grouped.arm==arm)&(grouped.Z==z)].sort_values('E')
                ax.plot(g.E,unit*g['mean'],color=COLORS[arm],lw=1.7,label=LABELS[arm])
                ax.fill_between(g.E,unit*g['min'],unit*g['max'],color=COLORS[arm],alpha=.12)
            g=gef[gef.Z==z]
            ax.plot(g.E,unit*g.Yield,'o--',color='#353535',ms=3,lw=.7,alpha=.65,label='GEF 源数据')
            g=target[target.Z==z]
            ax.scatter(g.E,unit*g.Yield,c='black',s=25,zorder=5,label='JENDL 参考')
            ax.set_title(f'Z = {z}'); ax.grid(alpha=.16); ax.set_xlim(0,14)
        for ax in axes[-1]: ax.set_xlabel('中子入射能 E / MeV')
        for ax in axes[:,0]: ax.set_ylabel('电荷产额（恢复上游缩放）')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
        fig.suptitle('两隐藏层 KAN 的能量演化｜线：三种子均值；色带：最小至最大',fontsize=14)
        fig.tight_layout(rect=(0,.10,1,.95)); savefig(fig,out,name)
    fig,axes=plt.subplots(3,3,figsize=(13.4,10))
    for ax,e in zip(axes.flat,snapshots):
        for arm in ['baseline','energy','identity_simple']:
            g=grouped[(grouped.arm==arm)&(grouped.E==e)].sort_values('Z')
            ax.plot(g.Z,unit*g['mean'],color=COLORS[arm],lw=1.4,label=LABELS[arm])
            ax.fill_between(g.Z,unit*g['min'],unit*g['max'],color=COLORS[arm],alpha=.1)
        g=target[np.isclose(target.E,e,rtol=0,atol=1e-5)]
        if len(g): ax.scatter(g.Z,unit*g.Yield,c='black',s=10,zorder=5,label='JENDL')
        g=gef[np.isclose(gef.E,e,rtol=0,atol=1e-5)]
        if len(g): ax.plot(g.Z,unit*g.Yield,':',color='#333333',lw=.8,label='GEF')
        ax.set_title('热中子' if e==e0 else f'E = {e:g} MeV')
        ax.set_xlim(23,71);ax.grid(alpha=.15)
    for ax in axes[-1]:ax.set_xlabel('电荷 Z')
    for ax in axes[:,0]:ax.set_ylabel('电荷产额（恢复上游缩放）')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
    fig.suptitle('目标能量与中间能量的电荷分布｜源数据用于约束，非独立测试',fontsize=14)
    fig.tight_layout(rect=(0,.07,1,.96));savefig(fig,out,'charge_sections')
    table=pd.read_csv(src/'metrics.csv')
    table=table[table.stage=='selected']
    order=list(LABELS)
    fig,axes=plt.subplots(1,3,figsize=(14.2,6.2))
    for ax,key,title in zip(axes,['train_rmse','validation_rmse','intermediate_delta_rmse'],
        ['JENDL 训练误差','JENDL 验证误差（用于选模）','GEF 中间能量增量误差']):
        g=table.groupby('arm')[key].agg(['mean','std']).loc[order]
        ax.barh(np.arange(len(order)),g['mean'],xerr=g['std'],color=[COLORS.get(k,'#9eacba') for k in order],alpha=.85,capsize=3)
        ax.set_yticks(np.arange(len(order)),[LABELS[k] for k in order]);ax.invert_yaxis()
        if ax is not axes[0]:
            ax.set_yticklabels([])
        ax.set_xlabel('RMSE（CSV 缩放尺度）');ax.set_title(title);ax.grid(axis='x',alpha=.15)
    fig.suptitle('三种子均值 ± 样本标准差｜全部对照，较低为好',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.94));savefig(fig,out,'ablation_scores')
    history=pd.read_csv(src/'training_history.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for arm in ['slow_sqrt','energy','extended','identity_plain','identity_simple']:
        h=history[(history.seed==1)&(history.arm==arm)&(history.stage=='target')]
        for ax,key in zip(axes,['train_rmse','validation_rmse']):
            ax.plot(h.step,h[key],label=LABELS[arm],lw=1.2,color=COLORS.get(arm,'#536679'))
    for ax,title in zip(axes,['训练误差','验证误差（只用于选模）']):
        ax.set_xscale('symlog',linthresh=20);ax.set_xlabel('微调步数（Adam 后接 LBFGS 外循环）')
        ax.set_ylabel('RMSE（CSV 缩放尺度）');ax.set_title(title);ax.grid(alpha=.15)
    axes[1].legend(fontsize=8,frameon=False)
    fig.suptitle('固定 seed 1 的微调轨迹｜保存完整末态及选中模型',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.93));savefig(fig,out,'training_history_seed1')
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),sharey=True)
    contrast=target.copy()
    for stage in ['target_initial','last']:
        m,_=load_checkpoint(src/f'seed1/slow_sqrt/{stage}.pth')
        contrast[stage]=predict(m,tx,tr)[0]
    contrast.to_csv(out/'seed1_fitting_contrast.csv',index=False)
    for ax,(e,g) in zip(axes,contrast.groupby('E')):
        g=g.sort_values('Z')
        ax.plot(g.Z,unit*g.target_initial,color=COLORS['baseline'],lw=1.5,label='GEF 初态 / 最终选中模型')
        ax.plot(g.Z,unit*g['last'],color='#d05732',lw=1.5,label='微调末态（未被选中）')
        train=g[g.split=='train']; val=g[g.split=='validation']
        ax.scatter(train.Z,unit*train.Yield,s=14,color='black',label='JENDL 训练点',zorder=4)
        ax.scatter(val.Z,unit*val.Yield,s=40,marker='D',facecolors='none',edgecolors='#a53055',lw=1.3,label='JENDL 验证点',zorder=5)
        ax.set_title('热中子' if e==e0 else f'E = {e:g} MeV');ax.set_xlabel('电荷 Z');ax.grid(alpha=.15)
        ax.set_xlim(23,71)
    axes[0].set_ylabel('电荷产额（恢复上游缩放）')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=9)
    fig.suptitle('seed 1 低学习率对照：训练点拟合改善，但验证点误差增大',fontsize=14)
    fig.tight_layout(rect=(0,.10,1,.92));savefig(fig,out,'charge_fit_vs_last_seed1')
    assert all(sha256(ROOT/p)==h for p,h in inputs.items())
    result=dict(status='complete',training_run=args.training_run,font=font,display_inverse_multiplier=unit,
        metric_units='CSV scaled units',display_units='before upstream MinMax scaling; no renormalization',
        checkpoint_audits=audits,checkpoint_hashes_unchanged=True,checkpoint_hashes=inputs)
    (out/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    shutil.copy2(__file__,out/'analysis_source.py')
    print(table.groupby('arm')[['train_rmse','validation_rmse','intermediate_delta_rmse']].mean().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-run',default='w_charge_adaptation_20261019_01')
    args=p.parse_args()
    if Path(args.training_run).name!=args.training_run or any(c in args.training_run for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(2)
    run(args)
