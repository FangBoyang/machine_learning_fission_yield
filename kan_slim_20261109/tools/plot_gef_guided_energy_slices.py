"""Replot completed checkpoints by arm, with eight energy curves per figure.

No optimization or reference-label fitting is performed. All checkpoints are
hashed and reloaded; saved predictions are checked before creating the figures.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
sys.path.insert(0, str(ROOT / 'pipeline/src'))
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from interpretability.gef_guided import load_model, tensor, diff3


ARMS = {
    'none': 'A｜无新增 GEF 公式约束',
    'parity': 'B｜加入奇偶包络形状约束',
    'energy': 'C｜加入能量参数形状约束',
    'both': 'D｜同时加入两项形状约束',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(run_id, output_name):
    for name in [run_id, output_name]:
        if Path(name).name != name or any(c in name for c in '/\\:'):
            raise ValueError('Names must be single path components')
    run_dir = ROOT / 'pipeline/output/interpretability' / run_id
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('A completed study is required')
    out = run_dir / output_name
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    target_saved = pd.read_csv(run_dir / 'target_predictions.csv', float_precision='round_trip')
    energy_saved = pd.read_csv(run_dir / 'continuous_predictions.csv', float_precision='round_trip')
    zs = np.arange(23, 72)
    energies = np.arange(0., 14.01, 2.)
    ee, zz = np.meshgrid(energies, zs, indexing='ij')
    queries = tensor(np.column_stack([zz.ravel(), ee.ravel()]))
    predictions, metrics, paths, errors = [], [], {}, []
    for arm in ARMS:
        for seed in manifest['seeds']:
            path = run_dir / f'target/seed{seed}/{arm}/selected.pth'
            paths[str(path.relative_to(run_dir))] = digest(path)
            model, saved = load_model(path)
            assert saved['metadata']['arm'] == arm and saved['metadata']['seed'] == seed
            for source in [target_saved, energy_saved]:
                ref = source[(source.arm == arm) & (source.seed == seed)]
                with torch.no_grad():
                    p = model(tensor(ref[['Z', 'E']].to_numpy())).numpy()
                err = float(np.max(np.abs(p-ref.prediction.to_numpy())))
                np.testing.assert_allclose(p, ref.prediction, atol=1e-10, rtol=1e-12)
                errors.append(err)
            with torch.no_grad():
                y, bg, a = model(queries, details=True)
                ys = y.numpy().reshape(len(energies), len(zs))
                bgs = bg.numpy().reshape(ys.shape)
                gates = model.gate_values(tensor(energies)).numpy()
                thermal = model(tensor(np.column_stack([zs, np.full(len(zs), 2.5300000659831888e-8)]))).numpy()
            for i, e in enumerate(energies):
                p = ys[i]
                predictions.append(pd.DataFrame(dict(arm=arm, seed=seed, E=e, Z=zs,
                    prediction=p, background=bgs[i])))
                core = (zs[:-3] >= 32) & (zs[:-3] <= 57)
                reliable = np.minimum.reduce([p[:-3], p[1:-2], p[2:-1], p[3:]]) > .01
                mask = core & reliable
                metrics.append(dict(arm=arm, seed=seed, E=e, total=p.sum(),
                    Y38=p[38-23], Y40=p[40-23], Y46=p[46-23], Y50=p[50-23],
                    gate=gates[i], parity_output_rms=float(np.mean((p-bgs[i])**2)**.5),
                    log_d3_rms=float(np.mean(diff3(np.log(np.maximum(p, 1e-30)))[mask]**2)**.5),
                    thermal_vs_zero_max=float(np.max(abs(thermal-ys[0])))))
    df = pd.concat(predictions, ignore_index=True)
    df.to_csv(out / 'energy_slices_predictions.csv', index=False)
    summary = df.groupby(['arm', 'E', 'Z']).prediction.agg(['mean', 'min', 'max']).reset_index()
    summary.to_csv(out / 'energy_slices_summary.csv', index=False)
    md = pd.DataFrame(metrics)
    md.to_csv(out / 'energy_diagnostics_per_seed.csv', index=False)
    means = md.groupby(['arm', 'E']).mean(numeric_only=True)
    means.to_csv(out / 'energy_diagnostics_mean.csv')
    # Quantify overlap in the old all-arms figure, and distinguish intermediate
    # interpolation changes from agreement at the observed target energies.
    differences = []
    base = summary[summary.arm == 'none'].set_index(['E', 'Z'])['mean']
    for arm in ['parity', 'energy', 'both']:
        q = summary[summary.arm == arm].set_index(['E', 'Z'])['mean'] - base
        for e in energies:
            d = q.loc[e].to_numpy()
            differences.append(dict(arm=arm, E=e, rmse_vs_none=float(np.mean(d*d)**.5),
                                    max_abs_vs_none=float(np.max(abs(d)))))
    pd.DataFrame(differences).to_csv(out / 'difference_from_none.csv', index=False)

    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        family = font_manager.FontProperties(fname=str(font)).get_name()
        plt.rcParams['font.family'] = family
    plt.rcParams.update({'font.size': 11, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = plt.colormaps['turbo'](np.linspace(.06, .94, len(energies)))
    files = []
    for arm, title in ARMS.items():
        fig = plt.figure(figsize=(13.2, 7.3))
        ax = fig.add_axes([.065, .15, .64, .59])
        inset = fig.add_axes([.77, .15, .205, .59])
        fig.suptitle(title, x=.065, y=.98, ha='left', fontsize=19, fontweight='bold')
        fig.text(.065, .925, '每条线为三个种子的均值；淡色带为种子最小—最大范围', fontsize=11, color='#444444')
        for e, color in zip(energies, colors):
            q = summary[(summary.arm == arm) & (summary.E == e)]
            label = f'{e:.0f} MeV' if e else '0 MeV（近似热中子）'
            style = '--' if e in [0., 14.] else '-'
            ax.plot(q.Z, q['mean'], color=color, lw=2.1, linestyle=style, label=label)
            ax.fill_between(q.Z, q['min'], q['max'], color=color, alpha=.13, linewidth=0)
            inset.plot(q.Z, q['mean'], color=color, lw=1.7, linestyle=style)
            inset.fill_between(q.Z, q['min'], q['max'], color=color, alpha=.13, linewidth=0)
        ax.set(xlabel='电荷数 Z', ylabel='电荷产额（恢复上游单位）', xlim=(23, 71), ylim=(-.2, 21))
        ax.set_xticks(np.arange(24, 72, 4))
        ax.grid(alpha=.16, linewidth=.7)
        inset.set(xlim=(43, 49), ylim=(0, 3.2), title='谷区放大', xlabel='电荷数 Z')
        inset.set_xticks([44, 46, 48]); inset.tick_params(labelsize=9)
        inset.title.set_fontsize(10); inset.grid(alpha=.16)
        fig.legend(*ax.get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(.057, .765), ncol=4,
                   frameon=False, fontsize=10, columnspacing=3., handlelength=2.7)
        fig.text(.065, .055, '训练参考能量：热中子、0.5、14 MeV。中间曲线为模型预测，未用中间能量目标数据验证。', fontsize=10, color='#444444')
        fig.text(.065, .025, '四组均保留共同架构及基础损失；“无新增约束”仅指不加提取的 GEF 公式形状罚项。', fontsize=10, color='#444444')
        for ext in ['png', 'svg']:
            name = f'charge_energy_{arm}.{ext}'
            fig.savefig(out / name, dpi=170, facecolor='white')
            files.append(name)
        plt.close(fig)
    assert all(digest(run_dir / p) == h for p, h in paths.items())
    audit = dict(status='complete',study=run_id,arms=list(ARMS),energies_MeV=energies.tolist(),
                 seeds=manifest['seeds'],figure_count=4,files=files,checkpoints_sha256=paths,
                 max_saved_prediction_difference=max(errors),checkpoint_hashes_unchanged=True,
                 no_training=True,aggregation='seed mean and min/max band; no normalization',
                 none_definition='no extracted GEF shape penalty; shared physics architecture and base losses remain',
                 midpoint_truth_available=False,
                 thermal_vs_zero_max=float(md.thermal_vs_zero_max.max()))
    (out / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k!='checkpoints_sha256'}, indent=2))
    print(means[['total','Y38','Y46','Y50','gate']].to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='gef_guided_study_20261019_01')
    parser.add_argument('--output-name', default='energy_slices_20261019_01')
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.run_id, args.output_name)
