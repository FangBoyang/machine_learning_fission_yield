"""Plot saved W fine-tuned charge yields, preserving observed nuclear support."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


BLUE = '#1565a8'
PALE = '#76aed2'
INK = '#202934'
COORDS = ['E', 'A', 'Z']
MASSES = [94, 95, 134, 135]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_predictions():
    frames, inputs = [], {}
    reference = None
    for seed in range(1, 7):
        path = ROOT/'pipeline/output/interpretability/quant_20261018_01/predictions'/f'w{seed}_ft_235UALL_power__target.csv'
        f = pd.read_csv(path)
        assert f.family.eq('w').all() and f.stage.eq('finetuned').all()
        assert f.seed.eq(seed).all()
        f = f[f.source.eq('JENDL')].sort_values(COORDS).reset_index(drop=True)
        if reference is None:
            reference = f.copy()
        else:
            pd.testing.assert_frame_equal(reference[COORDS+['N', 'row_id', 'split', 'Yield_ref']],
                                          f[COORDS+['N', 'row_id', 'split', 'Yield_ref']])
        assert not f.duplicated(COORDS).any()
        assert np.isfinite(f[['Yield_ref', 'Yield_post']]).all().all()
        assert f[['Yield_ref', 'Yield_post']].ge(0).all().all()
        frames.append(f)
        inputs[str(path.relative_to(ROOT))] = digest(path)
    supports = [set(zip(g.A, g.Z)) for _, g in reference.groupby('E')]
    assert len(supports) == 3 and all(s == supports[0] for s in supports)
    assert len(supports[0]) == 1032
    return pd.concat(frames, ignore_index=True), inputs


def charge_table(frame, by_mass=False):
    keys = ['seed', 'E'] + (['A'] if by_mass else [])
    g = frame.groupby(keys+['Z'], as_index=False)[['Yield_ref', 'Yield_post']].sum()
    totals = g.groupby(keys)[['Yield_ref', 'Yield_post']].transform('sum')
    if (totals <= 0).any().any():
        raise ValueError('Cannot normalize an empty or zero-yield distribution')
    g['reference_percent'] = 100*g.Yield_ref/totals.Yield_ref
    g['prediction_percent'] = 100*g.Yield_post/totals.Yield_post
    np.testing.assert_allclose(g.groupby(keys)[['reference_percent', 'prediction_percent']].sum(), 100, atol=1e-10)
    return g


def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    preferred = next((f for f in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'] if f in names), 'DejaVu Sans')
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': [preferred, 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 10, 'axes.titlesize': 12,
                         'axes.labelsize': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#a3adb7', 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'savefig.facecolor': 'white',
                         'svg.fonttype': 'path'})
    return preferred


def energy_labels(energies):
    return {energies[0]: r'热中子  ·  $2.53\times10^{-8}$ MeV', energies[1]: '0.5 MeV', energies[2]: '14 MeV'}


def handles():
    return [Line2D([], [], color=INK, marker='o', markersize=4, lw=1.4, ls='--', label='JENDL 参考'),
            Line2D([], [], color=BLUE, marker='o', markersize=4, lw=2.0, label='W 微调：六种子均值'),
            Line2D([], [], color=PALE, alpha=.7, lw=.9, label='细线：各个种子'),
            Patch(facecolor=BLUE, alpha=.12, edgecolor='none', label='蓝色阴影：六种子最小—最大')]


def draw_distribution(ax, data, xlim, ylim, parity_bands=False, every_z=False):
    pivot = data.pivot(index='Z', columns='seed', values='prediction_percent').sort_index()
    assert len(pivot.columns) == 6 and pivot.notna().all().all()
    ref = data[data.seed.eq(1)].set_index('Z').reference_percent.reindex(pivot.index)
    z = pivot.index.to_numpy()
    # Only connect observed integer Z points; no spline interpolation or zero filling.
    if parity_bands:
        for charge in range(int(np.ceil(xlim[0])), int(np.floor(xlim[1]))+1):
            if charge % 2 == 0:
                ax.axvspan(charge-.28, charge+.28, facecolor='#7b8790', alpha=.07, zorder=0)
    ax.fill_between(z, pivot.min(axis=1), pivot.max(axis=1), color=BLUE, alpha=.12, linewidth=0)
    for seed in pivot:
        ax.plot(z, pivot[seed], color=PALE, lw=.75, alpha=.55, zorder=2)
    ax.plot(z, pivot.mean(axis=1), '-o', color=BLUE, lw=1.9, ms=3.5, zorder=4)
    ax.plot(z, ref, '--o', color=INK, lw=1.25, ms=3.5, mfc='white', mew=.85, zorder=5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel('电荷数 Z')
    ax.grid(axis='y', color='#e0e5e9', lw=.65, zorder=0)
    if every_z:
        ax.set_xticks(np.arange(np.ceil(xlim[0]), np.floor(xlim[1])+1))
    ax.tick_params(labelsize=9)


def save(fig, folder, stem):
    fig.savefig(folder/f'{stem}.png', dpi=190, bbox_inches='tight')
    fig.savefig(folder/f'{stem}.svg', bbox_inches='tight')
    plt.close(fig)


def overview(table, energies, folder):
    labels = energy_labels(energies)
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.7), sharey=True)
    for ax, e in zip(axes, energies):
        draw_distribution(ax, table[table.E.eq(e)], (23, 71), (0, 12))
        ax.set_xticks(np.arange(25, 71, 5))
        ax.set_title(labels[e], pad=10)
    axes[0].set_ylabel('归一化电荷产额（%）')
    fig.suptitle('W 预测的总电荷分布', fontsize=18, y=.99, weight='bold')
    fig.legend(handles=handles(), loc='upper center', bbox_to_anchor=(.5, .91), ncol=4, frameon=False, fontsize=10)
    fig.text(.5, .02, '对各个 Z 汇总质量数 A；每条曲线在相同 1032 个核素上归一化至 100%。包含原训练行。',
             ha='center', fontsize=10, color='#536271')
    fig.subplots_adjust(left=.065, right=.985, bottom=.18, top=.73, wspace=.13)
    save(fig, folder, 'w_charge_overview')


def zoom(table, energies, folder):
    labels = energy_labels(energies)
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.1), sharey=True)
    for row, (lo, hi) in enumerate([(32, 44), (49, 60)]):
        for col, e in enumerate(energies):
            ax = axes[row, col]
            draw_distribution(ax, table[table.E.eq(e)], (lo-.3, hi+.3), (0, 12), True, True)
            if row == 0:
                ax.set_title(labels[e], pad=10)
            if col == 0:
                ax.set_ylabel(('轻碎片侧' if row == 0 else '重碎片侧')+'\n归一化电荷产额（%）')
    fig.suptitle('电荷分布局部放大：直接观察奇偶锯齿', fontsize=18, y=.995, weight='bold')
    fig.legend(handles=handles(), loc='upper center', bbox_to_anchor=(.5, .94), ncol=4, frameon=False, fontsize=10)
    fig.text(.5, .025, '淡灰竖带标出偶数 Z。纵轴沿用总分布的归一化，放大窗口内没有重新归一化。',
             ha='center', fontsize=10, color='#536271')
    fig.subplots_adjust(left=.075, right=.985, bottom=.12, top=.83, wspace=.13, hspace=.32)
    save(fig, folder, 'w_charge_parity_zoom')


def fixed_mass(table, energies, folder):
    labels = energy_labels(energies)
    fig, axes = plt.subplots(len(MASSES), 3, figsize=(13.8, 13.0), sharey=True)
    for row, a in enumerate(MASSES):
        for col, e in enumerate(energies):
            g = table[table.A.eq(a) & table.E.eq(e)]
            ax = axes[row, col]
            # Fixed windows cover all observed Z of the selected mass chains.
            lo, hi = (33, 43) if a < 118 else (48, 58)
            draw_distribution(ax, g, (lo-.3, hi+.3), (0, 85), True, True)
            if row == 0:
                ax.set_title(labels[e], pad=10)
            if col == 0:
                ax.set_ylabel(f'A = {a}\n条件电荷份额（%）')
    fig.suptitle('固定质量数的电荷分布', fontsize=18, y=.995, weight='bold')
    fig.legend(handles=handles(), loc='upper center', bbox_to_anchor=(.5, .965), ncol=4, frameon=False, fontsize=9.7)
    fig.text(.5, .018, '每个面板在同一个 A 的已观测电荷链内独立归一化至 100%；不能用此图比较不同 A 的总产额。\n'
             '选取轻、重质量峰附近各一对相邻质量数（94/95 和 134/135）；淡灰竖带为偶数 Z。',
             ha='center', fontsize=10, color='#536271', linespacing=1.7)
    fig.subplots_adjust(left=.08, right=.985, bottom=.105, top=.90, wspace=.15, hspace=.4)
    save(fig, folder, 'w_charge_fixed_mass')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or any(c in args.run_id for c in '/\\:'):
        raise ValueError('run-id must be one directory name')
    folder = ROOT/'pipeline/output/interpretability'/args.run_id
    folder.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', stage='finetuned', family='w', seeds=list(range(1, 7)),
                    source='JENDL', scope='all observed rows; includes original training data',
                    prediction_column='Yield_post', source_hash=digest(__file__),
                    normalization='Each seed normalized separately before averaging; observed support only',
                    spread='Minimum and maximum across six seeds, not a confidence interval',
                    selected_masses=MASSES)
    (folder/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        frame, inputs = load_predictions()
        table = charge_table(frame)
        conditional = charge_table(frame[frame.A.isin(MASSES)], by_mass=True)
        table.to_csv(folder/'charge_distributions.csv', index=False)
        conditional.to_csv(folder/'fixed_mass_charge_distributions.csv', index=False)
        font = style()
        energies = sorted(frame.E.unique())
        overview(table, energies, folder)
        zoom(table, energies, folder)
        fixed_mass(conditional, energies, folder)
        manifest.update(status='complete', inputs=inputs, font=font, energy_MeV=energies,
                        n_nuclei_per_energy=1032, aggregate_Z_range=[int(table.Z.min()), int(table.Z.max())],
                        tables={'charge_distributions': len(table), 'fixed_mass_charge_distributions': len(conditional)},
                        figures=['w_charge_overview', 'w_charge_parity_zoom', 'w_charge_fixed_mass'],
                        checks=['W fine-tuned six seeds', 'same reference and split labels', 'no duplicate coordinates',
                                'finite nonnegative plotted yields', 'same nuclear support at all energies',
                                'each full and conditional distribution sums to 100 percent'])
    except Exception as error:
        manifest.update(status='failed', error=repr(error))
        raise
    finally:
        (folder/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(folder)


if __name__ == '__main__':
    main()
