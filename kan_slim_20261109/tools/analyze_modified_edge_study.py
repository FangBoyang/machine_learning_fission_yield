"""Audit and compare GEF edge transfer without treating GEF as target truth."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from interpretability.modified_edges import load_model, NumericalSource, tensor
from run_modified_edge_study import NativeAnchored, predict, grid

ARMS = ['tanh_none','baseline_only','energy_only','both','relu_none','numerical_finetune']
LABELS = {'tanh_none':'tanh：无 GEF', 'baseline_only':'只迁移基线', 'energy_only':'只迁移能量变化',
          'both':'基线与能量均迁移', 'relu_none':'ReLU：无 GEF', 'numerical_finetune':'数值 KAN 自由微调'}
COLORS = dict(zip(ARMS, ['#555555','#cb751d','#0072b2','#009e73','#b487ac','#7c4db3']))


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def run(ids, output_id):
    out = ROOT/'pipeline/output/interpretability'/output_id
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out/Path(__file__).name)
    tables = {n:[] for n in ['metrics','source_metrics','target_predictions','energy_slices','dense_predictions','target_diagnostics']}
    source_slices, source_dense, audits, optimization, hashes = [], [], [], [], {}
    target = None
    for rid in ids:
        folder = ROOT/'pipeline/output/interpretability'/rid
        manifest, audit = read_json(folder/'manifest.json'), read_json(folder/'audit.json')
        assert manifest['status'] == audit['status'] == 'complete'
        assert manifest['target_rows'] == 147 and manifest['target_holdout'] == 0
        for name, expected in manifest['inputs'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected
        for name in tables:
            tables[name].append(pd.read_csv(folder/(name+'.csv')))
        f = pd.read_csv(folder/'target.csv')
        if target is None:
            target = f
        else:
            pd.testing.assert_frame_equal(target, f)
        for seed in manifest['seeds']:
            sfolder = folder/f'seed{seed}'/'source'
            saved = torch.load(sfolder/'selected.pth', weights_only=False)
            source = NumericalSource(**saved['config']); source.load_state_dict(saved['state'])
            dense = grid(np.linspace(0,14,141)); dense['prediction'] = predict(source,dense)
            source_dense.append(dense.assign(seed=seed))
            source_slices.append(pd.read_csv(sfolder/'energy_slices.csv'))
            for row in tables['metrics'][-1].query('seed == @seed').to_dict('records'):
                arm = row['arm']; path = folder/f'seed{seed}'/arm/'selected.pth'
                hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
                if arm == 'numerical_finetune':
                    saved = torch.load(path, weights_only=False)
                    model = NativeAnchored(NumericalSource(**saved['source_config']), saved['anchor'])
                    model.load_state_dict(saved['state'])
                else:
                    model, _ = load_model(path)
                    assert sum(p.numel() for p in model.parameters()) == 122
                p = predict(model, target)
                np.testing.assert_allclose(np.sqrt(np.mean((p-target.Yield)**2)), row['fit_rmse'], rtol=1e-12)
                h = pd.read_csv(path.parent/'history.csv')
                np.testing.assert_allclose(h.objective.min(), row['selected_objective'], rtol=1e-12)
                optimization.append(dict(seed=seed, arm=arm, baseline_rmse=row['baseline_rmse'],
                    final_rmse=row['fit_rmse'], final10_objective_change=float(h.objective.iloc[-1]/h.objective.iloc[-10]-1)))
        audits.extend(audit['source_checks'])
    tables = {n:pd.concat(v,ignore_index=True) for n,v in tables.items()}
    for name, frame in tables.items():
        frame.to_csv(out/(name+'.csv'),index=False)
    pd.DataFrame(optimization).to_csv(out/'optimization.csv',index=False)
    source_dense = pd.concat(source_dense,ignore_index=True)
    source_dense.to_csv(out/'source_dense.csv',index=False)
    scores, pred, dense = [tables[n] for n in ['metrics','target_predictions','dense_predictions']]
    summary = scores.groupby('arm').agg(rmse_mean=('fit_rmse','mean'), rmse_std=('fit_rmse','std'),
        parameters=('trainable_parameters','first'), initial_rmse_mean=('initial_rmse','mean'))
    summary.loc[ARMS].to_csv(out/'summary.csv')
    totals = dense.groupby(['arm','seed','E']).prediction.sum().reset_index(name='total')
    totals.to_csv(out/'totals_dense.csv',index=False)
    source_by_seed = {seed:g.pivot(index='E',columns='Z',values='prediction').to_numpy()
                      for seed,g in source_dense.groupby('seed')}
    behavior = []
    for (arm,seed),g in dense.groupby(['arm','seed']):
        y = g.pivot(index='E',columns='Z',values='prediction').to_numpy()
        src = source_by_seed[seed]
        total = y.sum(1)
        behavior.append(dict(arm=arm,seed=seed,total_min=total.min(),total_max=total.max(),
            total_rms_deviation_200=np.sqrt(np.mean((total-200)**2)),
            max_yield=float(y.max()), curvature_rms=float(np.sqrt(np.mean((np.diff(y,n=2,axis=0)/.01)**2))),
            baseline_source_deviation_rmse=float(np.sqrt(np.mean((y[-1]-src[-1])**2))),
            energy_increment_source_deviation_rmse=float(np.sqrt(np.mean(((y-y[-1])-(src-src[-1]))**2))),
            minimum_yield=float(y.min())))
    behavior = pd.DataFrame(behavior)
    behavior.to_csv(out/'energy_behavior.csv',index=False)
    behavior.groupby('arm').mean(numeric_only=True).to_csv(out/'energy_behavior_summary.csv')
    # Factorial contrasts are conditional on this architecture and anchor.
    fact = scores[['arm','seed','fit_rmse']].merge(behavior,on=['arm','seed'])
    fact['fit_mse'] = fact.fit_rmse**2
    contrasts = []
    for seed,g in fact.groupby('seed'):
        g = g.set_index('arm')
        for metric in ['fit_mse','total_rms_deviation_200','energy_increment_source_deviation_rmse']:
            n,b,e,be = [g.loc[a,metric] for a in ARMS[:4]]
            contrasts.append(dict(seed=seed,metric=metric,baseline_when_no_energy=b-n,
                energy_when_no_baseline=e-n,baseline_when_energy=be-e,energy_when_baseline=be-b,
                interaction=be-b-e+n))
    pd.DataFrame(contrasts).to_csv(out/'factorial_contrasts.csv',index=False)
    font=Path('C:/Windows/Fonts/msyh.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    # Known target labels: the GEF line is not drawn as a target reference.
    fig,axes = plt.subplots(1,3,figsize=(16,5),sharey=True)
    for ax,(e,g) in zip(axes,target.groupby('E')):
        ax.plot(g.Z,g.Yield,'ko',ms=3.5,label='全部训练标签',zorder=10)
        for arm in ARMS:
            q=pred[(pred.arm==arm)&(pred.E==e)].groupby('Z').prediction.agg(['mean','min','max'])
            ax.plot(q.index,q['mean'],c=COLORS[arm],lw=1.6 if arm in ARMS[:4] else 1,
                    ls='-' if arm in ARMS[:4] else '--',label=LABELS[arm])
            if arm in ARMS[:4]:ax.fill_between(q.index,q['min'],q['max'],color=COLORS[arm],alpha=.06)
        ax.set(title=('近似热中子' if e<.01 else f'{e:.3g} MeV'),xlabel='电荷数 Z',xlim=(23,71))
        ax.grid(alpha=.12)
    axes[0].set_ylabel('电荷产额（上游恢复单位）')
    fig.suptitle('三能量点全量拟合：均值与三个种子的最小—最大范围',fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.12,1,.94));fig.savefig(out/'target_fit.png',dpi=170);plt.close(fig)
    # Four separate energy-slice figures; all eight curves and every seed retained.
    palette=plt.colormaps['turbo'](np.linspace(.06,.94,8))
    for arm in ARMS[:4]:
        fig,axes=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[3.3,1]})
        q=tables['energy_slices'].query('arm == @arm')
        for c,(e,g) in zip(palette,q.groupby('E')):
            s=g.groupby('Z').prediction.agg(['mean','min','max'])
            label=f'{e:g} MeV'+('（近似热中子）' if e==0 else '')
            for ax in axes:
                ax.plot(s.index,s['mean'],c=c,lw=1.7,ls='--' if e in [0,14] else '-',label=label)
                ax.fill_between(s.index,s['min'],s['max'],color=c,alpha=.07)
        axes[0].set(xlim=(23,71),xlabel='电荷数 Z',ylabel='电荷产额（上游恢复单位）')
        axes[1].set(xlim=(43,49),xlabel='电荷数 Z',title='谷区放大')
        valley=q[q.Z.between(43,49)].groupby(['E','Z']).prediction.mean()
        axes[1].set_ylim(0,max(.5,float(valley.max())*1.08))
        for ax in axes:ax.grid(alpha=.12)
        fig.suptitle(LABELS[arm]+'｜每隔 2 MeV 的能量切片',fontsize=17,x=.07,ha='left')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.90),ncol=4,frameon=False)
        fig.text(.07,.025,'全部 147 点训练；浅色带为种子范围。中间曲线是模型预测，尚无独立目标数据验证。',fontsize=10)
        fig.tight_layout(rect=(0,.07,1,.76));fig.savefig(out/f'energy_{arm}.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True)
    for ax,z in zip(axes.flat,[38,40,46,50,54,56]):
        for arm in ARMS[:4]+['numerical_finetune']:
            q=dense[(dense.arm==arm)&(dense.Z==z)].groupby('E').prediction.agg(['mean','min','max'])
            ax.plot(q.index,q['mean'],color=COLORS[arm],label=LABELS[arm],lw=1.6,
                    ls='--' if arm=='numerical_finetune' else '-')
            ax.fill_between(q.index,q['min'],q['max'],color=COLORS[arm],alpha=.06)
        sg=source_dense[source_dense.Z==z].groupby('E').prediction.mean()
        ax.plot(sg.index,sg.values,'k:',lw=1,label='GEF 源网络（非目标真值）')
        truth=target[target.Z==z];ax.scatter(truth.E,truth.Yield,c='black',s=19,zorder=10)
        ax.set(title=f'Z={z}',xlabel='能量 E / MeV',ylabel='电荷产额');ax.grid(alpha=.12)
    fig.suptitle('固定电荷的能量演化：基线与能量迁移消融',fontsize=16)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.95));fig.savefig(out/'energy_evolution.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for arm in ARMS:
        q=totals[totals.arm==arm].groupby('E').total.agg(['mean','min','max'])
        for ax in axes:
            ax.plot(q.index,q['mean'],c=COLORS[arm],label=LABELS[arm],ls='-' if arm in ARMS[:4] else '--')
            ax.fill_between(q.index,q['min'],q['max'],color=COLORS[arm],alpha=.07)
    for ax in axes:
        ax.axhline(200,c='k',ls=':',lw=1);ax.set(xlabel='能量 E / MeV',ylabel='对 Z 求和的总产额');ax.grid(alpha=.12)
    axes[0].set_title('完整纵轴：保留异常漂移');axes[1].set(title='参考总量附近放大',ylim=(175,225))
    fig.suptitle('总产额诊断：未施加归一化约束，未对预测重新归一化',fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.13,1,.94));fig.savefig(out/'yield_totals.png',dpi=170);plt.close(fig)
    # Source fitting and formula replacement are separate from target adaptation.
    compact=[dict(seed=a['seed'],**a['compact']) for a in audits]
    pd.DataFrame(compact).to_csv(out/'compact_fidelity.csv',index=False)
    result=dict(status='complete',run_ids=ids,target_models=len(scores),source_models=len(audits),
        all_147_target_labels=True,anchor=14.,reload_rmse_checks=True,source_audits=audits,
        checkpoint_hashes=hashes,analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(summary.loc[ARMS].to_string())
    print(behavior.groupby('arm').mean(numeric_only=True).loc[ARMS].to_string())
    print('COMPLETE '+str(out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-ids',nargs='+',required=True);p.add_argument('--output-id',required=True)
    a=p.parse_args();torch.set_num_threads(1);run(a.run_ids,a.output_id)
