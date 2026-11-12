"""Plot matched charge-depth experiments and audit continuous-energy behavior."""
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
from interpretability.charge_depth import load_checkpoint, encode, native_samples
from interpretability.charge_pilot import predict, sha256


def savefig(fig, folder, name):
    for ext in ['png', 'svg']:
        fig.savefig(folder/f'{name}.{ext}', dpi=180)
    plt.close(fig)


def run(args):
    src = ROOT/'pipeline/output/interpretability'/args.training_run
    out = src/'analysis'
    out.mkdir(exist_ok=False)
    manifest = json.loads((src/'manifest.json').read_text())
    assert manifest['status'] == 'complete'
    target = pd.read_csv(src/'target_charge_data.csv', float_precision='round_trip')
    gef = pd.read_csv(src/'gef_charge_data.csv', float_precision='round_trip')
    tr = manifest['transform']
    e0 = tr['lower'][1]
    snapshots = [e0, .5, 2., 4., 6., 8., 10., 12., 14.]
    energies = np.unique(np.r_[np.linspace(e0, 14., 281), snapshots, target.E.unique(), gef.E.unique()])
    coordinates = pd.MultiIndex.from_product([energies, np.arange(23, 72)], names=['E', 'Z']).to_frame(index=False)
    rows, scores, ranges, inputs = [], [], [], {}
    for seed in manifest['seeds']:
        for arch in manifest['architectures']:
            for arm in ['scratch', 'gef']:
                for stage in ['selected']+(['pretrained'] if arm == 'gef' else []):
                    path = src/f'seed{seed}'/arch/arm/f'{stage}.pth'
                    inputs[str(path.relative_to(ROOT))] = sha256(path)
                    model, saved = load_checkpoint(path)
                    values, raw = predict(model, encode(coordinates, tr), tr)
                    part = coordinates.assign(prediction=values, raw=raw, seed=seed, architecture=arch, arm=arm, stage=stage)
                    rows.append(part)
                    joined = gef[['Z', 'E', 'Yield']].merge(part[['Z', 'E', 'prediction']], on=['Z', 'E'], validate='one_to_one')
                    assert len(joined) == 441
                    anchors = joined[joined.E == joined.E.min()][['Z', 'Yield', 'prediction']].rename(columns={'Yield': 'ref_anchor', 'prediction': 'pred_anchor'})
                    joined = joined.merge(anchors, on='Z', validate='many_to_one')
                    mid = joined[joined.E.between(1, 13)]
                    scores.append(dict(seed=seed, architecture=arch, arm=arm, stage=stage,
                        intermediate_source_rmse=float(np.mean((mid.prediction-mid.Yield)**2)**.5),
                        intermediate_delta_rmse=float(np.mean(((mid.prediction-mid.pred_anchor)-(mid.Yield-mid.ref_anchor))**2)**.5),
                        source_rmse=float(np.mean((joined.prediction-joined.Yield)**2)**.5),
                        continuous_total_min=float(part.groupby('E').prediction.sum().min()),
                        continuous_total_max=float(part.groupby('E').prediction.sum().max())))
                    _, domain = native_samples(model, encode(coordinates, tr), n=21)
                    ranges.extend(dict(seed=seed, architecture=arch, arm=arm, stage=stage, **r) for r in domain)
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_csv(out/'energy_predictions.csv', index=False)
    pd.DataFrame(scores).to_csv(out/'energy_scores.csv', index=False)
    pd.DataFrame(ranges).to_csv(out/'activation_ranges.csv', index=False)
    grouped = predictions.groupby(['architecture', 'arm', 'stage', 'E', 'Z']).prediction.agg(['mean', 'min', 'max']).reset_index()
    grouped.to_csv(out/'energy_summary.csv', index=False)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'] if f in fonts), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False, 'svg.fonttype': 'path',
                         'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
    colors = {'shallow': '#377eb8', 'deep': '#ce5938'}
    labels = {'shallow': '一隐藏层 [2,6,1]', 'deep': '两隐藏层 [2,4,2,1]'}
    for arm, name in [('gef', 'GEF 热启动'), ('scratch', '从头训练')]:
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8), sharex=True)
        for ax, z in zip(axes.flat, [38, 40, 46, 50, 54, 56]):
            for arch in ['shallow', 'deep']:
                g = grouped[(grouped.architecture == arch) & (grouped.arm == arm) & (grouped.stage == 'selected') & (grouped.Z == z)].sort_values('E')
                ax.plot(g.E, g['mean'], color=colors[arch], lw=1.7, label=labels[arch])
                ax.fill_between(g.E, g['min'], g['max'], color=colors[arch], alpha=.15)
            g = gef[gef.Z == z]
            ax.plot(g.E, g.Yield, 'o--', color='#757575', ms=3, lw=1, label='GEF 源理论')
            g = target[target.Z == z]
            ax.scatter(g.E, g.Yield, c='black', s=22, zorder=6, label='JENDL 参考')
            ax.set_title(f'Z = {z}')
            ax.set_xlim(0, 14)
            ax.grid(alpha=.16)
        for ax in axes[-1]:
            ax.set_xlabel('入射中子能量 E / MeV')
        for ax in axes[:, 0]:
            ax.set_ylabel('电荷产额（原数据单位）')
        handles, legends = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legends, ncol=4, loc='lower center', bbox_to_anchor=(.5, .025), frameon=False)
        fig.suptitle(f'网络深度与能量演化｜{name}｜同为 18 边、208 个数值参数', fontsize=15)
        fig.text(.5, .008, '实线为三种子均值，阴影为种子范围；GEF 源点并非独立物理测试。', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .08, 1, .95))
        savefig(fig, out, f'energy_sections_{arm}')
        fig, axes = plt.subplots(3, 3, figsize=(12.6, 10.1), sharex=True, sharey=True)
        for ax, e in zip(axes.flat, snapshots):
            for arch in ['shallow', 'deep']:
                g = grouped[(grouped.architecture == arch) & (grouped.arm == arm) & (grouped.stage == 'selected') & (grouped.E == e)].sort_values('Z')
                ax.plot(g.Z, g['mean'], color=colors[arch], lw=1.5, label=labels[arch])
                ax.fill_between(g.Z, g['min'], g['max'], color=colors[arch], alpha=.14)
            g = gef[np.isclose(gef.E, e, rtol=0, atol=1e-5)]
            if len(g):
                ax.plot(g.Z, g.Yield, '--', color='#757575', lw=1, label='GEF 源理论')
            g = target[np.isclose(target.E, e, rtol=0, atol=1e-5)]
            if len(g):
                ax.scatter(g.Z, g.Yield, c='black', s=9, label='JENDL 参考')
            ax.set_title('热中子' if e < 1e-5 else f'{e:g} MeV')
            ax.grid(alpha=.15)
        for ax in axes[-1]:
            ax.set_xlabel('电荷数 Z')
        for ax in axes[:, 0]:
            ax.set_ylabel('电荷产额')
        handles, legends = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legends, ncol=4, loc='lower center', bbox_to_anchor=(.5, .015), frameon=False)
        fig.suptitle(f'不同能量的电荷分布｜{name}｜浅层与深层的相同预算对照', fontsize=15)
        fig.tight_layout(rect=(0, .06, 1, .95))
        savefig(fig, out, f'charge_intermediate_{arm}')
    table = pd.read_csv(src/'metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7))
    for ax, metric, title in zip(axes, ['validation_rmse', 'intermediate_source_rmse'], ['目标验证误差（参与选模）', '中间能区 GEF 源信息误差']):
        for arm, offset, marker in [('scratch', -.13, 'o'), ('gef', .13, 's')]:
            for seed in manifest['seeds']:
                g = table[(table.arm == arm) & (table.seed == seed)].set_index('architecture')
                ax.plot(np.array([0, 1])+offset, [g.loc[a, metric] for a in ['shallow', 'deep']], marker=marker,
                        color='#377eb8' if arm == 'scratch' else '#ce5938', alpha=.55, lw=1,
                        label='从头训练' if arm == 'scratch' and seed == manifest['seeds'][0] else 'GEF 热启动' if seed == manifest['seeds'][0] else None)
        ax.set_xticks([0, 1], ['一隐藏层', '两隐藏层'])
        ax.set_title(title)
        ax.set_ylabel('RMSE')
        ax.grid(alpha=.15)
        ax.legend(frameon=False)
    fig.suptitle('每条连线对应同一种子｜较低为好', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .93))
    savefig(fig, out, 'paired_depth_scores')
    assert all(sha256(ROOT/p) == digest for p, digest in inputs.items())
    result = dict(status='complete', training_run=args.training_run, checkpoints=inputs,
                  prediction_rows=len(predictions), energy_count=len(energies), font=font,
                  source_metric_scope='retention of pretraining theory, not independent physical validation',
                  checkpoint_hashes_unchanged=True)
    (out/'manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    shutil.copy2(__file__, out/'analysis_source.py')
    print(pd.DataFrame(scores).groupby(['architecture', 'arm', 'stage'])[['intermediate_source_rmse', 'intermediate_delta_rmse']].mean().to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-run', default='w_charge_depth_20261019_01')
    args = p.parse_args()
    if Path(args.training_run).name != args.training_run or any(c in args.training_run for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(2)
    run(args)
