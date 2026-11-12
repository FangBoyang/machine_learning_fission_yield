"""Make a compact report from a completed six-seed v/w control comparison."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pipeline/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from interpretability.audit import sha256, write_json
from interpretability.report import markdown_table


def validation_scope(frame, prediction_column='Yield_post'):
    return frame.loc[frame.dataset.eq('target') & frame.source.eq('JENDL') &
        frame.support_scope.eq('by_split') & frame.split.eq('val') &
        frame.prediction_column.eq(prediction_column)].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    inputs = {}

    def read(relative, table=False):
        path = run/relative
        inputs[str(path)] = sha256(path)
        return pd.read_csv(path) if table else json.loads(path.read_text(encoding='utf-8'))

    completion = read('comparison_completion.json')
    if completion['status'] != 'complete' or not completion['full_batch'] or completion['n_pairs'] != 12:
        raise ValueError('This report requires the completed twelve-pair comparison')
    for name in ('manifest.json', 'training_trajectories/manifest.json', 'shared_support/manifest.json'):
        if read(name)['status'] != 'complete':
            raise ValueError(f'Incomplete stage: {name}')
    contract = read('matched_control_contract.json')
    all_pairs = read('metrics/physical_paired.csv', True)
    all_pair_summary = read('metrics/physical_paired_seed_summary.csv', True)
    pairs = validation_scope(all_pairs)
    pair_summary = validation_scope(all_pair_summary)
    prediction_summary = read('metrics/prediction_summary.csv', True)
    shared = validation_scope(read('shared_support/shared_paired.csv', True))
    shared_summary = validation_scope(read('shared_support/shared_seed_summary.csv', True))
    histories = read('training_trajectories/convergence_summary.csv', True)
    if set(histories.family) != {'v', 'w'} or len(histories) != 12:
        raise ValueError('Expected v/w with six distinct seeds each')
    for family, part in histories.groupby('family'):
        if set(part.seed) != set(range(1, 7)) or len(part) != 6:
            raise ValueError(f'Incomplete seed coverage: {family}')
    if pairs.duplicated(['family', 'seed', 'metric']).any() or shared.duplicated(['family', 'seed', 'metric']).any():
        raise ValueError('Ambiguous comparison scope')
    if len(shared_summary) != 22 or not shared_summary.n_seeds_valid.eq(6).all():
        raise ValueError('Expected eleven finite metrics for each family')
    output = run/'research_summary'
    output.mkdir(exist_ok=False)
    manifest = dict(status='running', inputs=inputs, source_sha256=sha256(__file__))
    write_json(output/'manifest.json', manifest)
    try:
        rows = []
        for family in ('v', 'w'):
            for metric in sorted(shared.metric.unique()):
                original = pair_summary.loc[pair_summary.family.eq(family) & pair_summary.metric.eq(metric)].iloc[0]
                fixed = shared_summary.loc[shared_summary.family.eq(family) & shared_summary.metric.eq(metric)].iloc[0]
                p = shared.loc[shared.family.eq(family) & shared.metric.eq(metric)]
                if p.common_support_hash.nunique() != 1:
                    raise ValueError('Shared support differs across seeds')
                rows.append(dict(family=family, metric=metric,
                    pairwise_mean=original['mean'], shared_mean=fixed['mean'],
                    shared_seed_low=fixed.bootstrap_seed_mean_low,
                    shared_seed_high=fixed.bootstrap_seed_mean_high,
                    shared_scratch_mean=p.left_value.mean(), shared_transfer_mean=p.right_value.mean(),
                    transfer_better_seeds=int(p.delta_right_minus_left.lt(0).sum()),
                    common_units=int(p.n_common.iloc[0]), union_units=int(p.n_units_union.iloc[0]),
                    common_fraction=p.common_fraction.iloc[0]))
        table = pd.DataFrame(rows)
        table.to_csv(output/'validation_comparison.csv', index=False)
        convergence = histories.groupby('family').agg(
            transfer_best_min=('transfer_best_epoch', 'min'), transfer_best_max=('transfer_best_epoch', 'max'),
            scratch_best_min=('scratch_best_epoch', 'min'), scratch_best_max=('scratch_best_epoch', 'max'),
            transfer_stop_mean=('transfer_stop_epoch', 'mean'), scratch_stop_mean=('scratch_stop_epoch', 'mean')).reset_index()
        convergence.to_csv(output/'convergence_by_family.csv', index=False)
        val_predictions = prediction_summary.loc[prediction_summary.dataset.eq('target') &
            prediction_summary.source.eq('JENDL') & prediction_summary.split.eq('val')]
        clipping = val_predictions.groupby(['family', 'stage']).agg(
            n_models=('model_id','nunique'), mean_clipped_fraction=('clipped_fraction','mean'),
            min_clipped_fraction=('clipped_fraction','min'), max_clipped_fraction=('clipped_fraction','max'),
            mean_invalid_physical_fraction=('invalid_physical_fraction','mean')).reset_index()
        clipping.to_csv(output/'clipping_by_family.csv', index=False)
        raw_pairs = validation_scope(all_pairs, 'Yield_physical')
        raw_pairs = raw_pairs.loc[raw_pairs.metric.eq('yield_rmse')]
        raw_summary = validation_scope(all_pair_summary, 'Yield_physical')
        raw_summary = raw_summary.loc[raw_summary.metric.eq('yield_rmse'),
            ['family','mean','bootstrap_seed_mean_low','bootstrap_seed_mean_high','support_identical_across_seeds']]
        raw_coverage = raw_pairs.groupby('family').agg(min_common=('n_common','min'),
            max_common=('n_common','max'), union_units=('n_units_union','max')).reset_index()
        raw_summary = raw_summary.merge(raw_coverage, on='family', validate='one_to_one')
        raw_summary.to_csv(output/'unclipped_yield_comparison.csv', index=False)

        # Independent vertical scales preserve the different units of the metrics.
        fig, axes = plt.subplots(3, 4, figsize=(15, 10), layout='constrained')
        for ax, metric in zip(axes.flat, sorted(shared.metric.unique())):
            ax.axhline(0, color='.45', lw=.8)
            for x, family, color in [(0, 'v', '#2575a6'), (1, 'w', '#ca7931')]:
                row = table.loc[table.family.eq(family) & table.metric.eq(metric)].iloc[0]
                points = shared.loc[shared.family.eq(family) & shared.metric.eq(metric)].sort_values('seed')
                ax.scatter(x+np.linspace(-.15, .15, 6), points.delta_right_minus_left,
                           color=color, alpha=.45, s=19)
                ax.vlines(x, row.shared_seed_low, row.shared_seed_high, color=color, lw=1.5)
                ax.hlines([row.shared_seed_low, row.shared_seed_high], x-.04, x+.04, color=color, lw=1.5)
                ax.scatter([x], [row.shared_mean], color=color, marker='D', s=25)
            ax.set(title=metric, xticks=[0, 1], xticklabels=['v', 'w'], xlim=(-.5, 1.5))
            ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
            ax.grid(axis='y', alpha=.18)
        axes.flat[-1].axis('off')
        axes.flat[-1].text(0, .95,
            'Transfer error minus scratch error\nNegative = lower transfer error\n\n'
            'Dots: six paired seeds\nDiamond: mean; bar: seed bootstrap\n'
            'All seeds and both arms share support\n\n'
            'JENDL validation; Yield_post\nDifferent vertical units/scales\n'
            'No data-uncertainty interval\nNo GEF pretraining cost included',
            va='top', fontsize=10, linespacing=1.55)
        fig.suptitle('GEF initialization: physical-error differences on shared support', fontsize=16)
        fig.savefig(output/'physical_differences.png', dpi=180)
        fig.savefig(output/'physical_differences.svg')
        plt.close(fig)

        display = table[['family','metric','pairwise_mean','shared_mean','transfer_better_seeds']].copy()
        display['seed_interval'] = [f'[{lo:.6g}, {hi:.6g}]' for lo, hi in zip(table.shared_seed_low, table.shared_seed_high)]
        display['shared_coverage'] = [f'{n}/{total}' for n, total in zip(table.common_units, table.union_units)]
        report = ['# GEF 权重初始化的十二对比较', '',
            'v、w 各6个种子，使用同一实际训练/验证索引、GEF来源scaler、网络容量和目标阶段训练配置。'
            '这比较权重初始化收益；不包含GEF预训练计算成本，也不是完全去除GEF预处理先验的实验。', '',
            '以下差值均为 **transfer误差−scratch误差**，负值代表transfer误差较小。'
            '共享支持是在各家族全部12个模型之间取有效交集；被排除区域不作推断。'
            '种子重采样区间为探索性区间，不含数据不确定性；619行验证数据参与过早停。', '',
            '## 全部物理指标', '', markdown_table(display), '',
            '两臂绝对误差均值与覆盖比例见 [完整数值表](validation_comparison.csv)。', '',
            '![各指标差值](physical_differences.png)', '',
            '## 裁剪与未裁剪输出', '', markdown_table(clipping), '',
            '未裁剪物理输出的产额RMSE差值如下。每个seed只在两臂有限有效的交集上计算；'
            '不同seed的交集可能不同，缺失/非法输出不填补。它与619点裁剪后RMSE的评估支持可能不同。', '',
            markdown_table(raw_summary), '',
            '## 目标阶段收敛', '', markdown_table(convergence), '',
            markdown_table(histories), '',
            '最佳轮次按实际min_delta规则从保存历史重现；目标空间的选模损失与物理产额RMSE不同。'
            '曲线和固定预算比较见 [训练轨迹](../training_trajectories/target_training_curves.png) 与 '
            '[预算表](../training_trajectories/budget_pairs.csv)。早停之后的预算显式保留已停最佳模型，不虚构训练更新。', '',
            f"核验了 {sum(m['n_snapshots'] for m in contract['models'])} 个实际快照，含12个未训练初始状态；"
            '路径、哈希和轮次见 [配对契约](../matched_control_contract.json)。', '',
            'D3衡量对参考log三阶差分的误差，不直接等于纯配对效应；壳候选区RMSE改善是描述性区域结果，'
            '不能单独证明网络内部壳机制。符号回归结果及其保真限制需要另行结合阅读。']
        (output/'report.md').write_text('\n'.join(report), encoding='utf-8')
        for path, digest in inputs.items():
            if sha256(path) != digest:
                raise RuntimeError(f'Input changed: {path}')
        manifest.update(status='complete', n_pairs=12, n_metrics=11)
        write_json(output/'manifest.json', manifest)
        print(output/'report.md')
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        write_json(output/'manifest.json', manifest)
        raise


if __name__ == '__main__':
    main()
