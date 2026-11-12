"""Traceable tables, publication-exportable plots, and bounded conclusions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .quantification import model_pairs


def summarize_predictions(frame):
    rows = []
    keys = ['model_id', 'family', 'seed', 'stage', 'dataset', 'source', 'split']
    for values, part in frame.groupby(keys, dropna=False, sort=True):
        y = part.Yield_ref.to_numpy(float)
        p = part.Yield_post.to_numpy(float)
        valid = np.isfinite(y) & np.isfinite(p)
        positive = valid & (y > 0) & (p > 0)
        d = p[valid]-y[valid]
        rows.append(dict(zip(keys, values), n=len(part), n_finite=int(valid.sum()),
                         rmse=float(np.sqrt(np.mean(d*d))) if len(d) else np.nan,
                         mae=float(np.mean(np.abs(d))) if len(d) else np.nan,
                         log10_rmse=float(np.sqrt(np.mean((np.log10(p[positive])-np.log10(y[positive]))**2))) if positive.any() else np.nan,
                         log10_n=int(positive.sum()), clipped_fraction=float(part.clipped.mean()),
                         invalid_physical_fraction=float(part.invalid.mean())))
    return pd.DataFrame(rows)


def markdown_table(frame, cols=None):
    frame = frame if cols is None else frame[cols]
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return f'{x:.6g}'
        return str(x).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |',
                       '| ' + ' | '.join(['---']*len(frame.columns)) + ' |'] +
                      ['| ' + ' | '.join(cell(x) for x in row) + ' |' for row in frame.itertuples(index=False, name=None)])


def write_report(run_dir, manifest, summary, cka=None):
    run_dir = Path(run_dir)
    figures = run_dir / 'figures'
    figures.mkdir(exist_ok=True)
    summary.to_csv(run_dir/'metrics/prediction_summary.csv', index=False)
    val = summary[(summary.dataset == 'target') & (summary.source == 'JENDL') & (summary.split == 'val')]
    if len(val):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for (family, stage), part in val.groupby(['family', 'stage']):
            part = part.sort_values('seed')
            ax.plot(part.seed, part.rmse, 'o-', label=f'{family}: {stage}')
        ax.set(xlabel='Model seed', ylabel='Yield RMSE', title='JENDL validation on the original saved split')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures/'validation_rmse.png', dpi=180)
        fig.savefig(figures/'validation_rmse.pdf')
        plt.close(fig)
    # Matched existing-model comparisons quantify adaptation, not scratch benefit.
    adaptations = []
    for pair in model_pairs(manifest['models']):
        if pair['comparison'] != 'adaptation':
            continue
        left, right = pair['left'], pair['right']
        keys = ['dataset', 'source', 'split']
        a = summary.loc[summary.model_id == left['model_id'], keys + ['rmse']]
        b = summary.loc[summary.model_id == right['model_id'], keys + ['rmse']]
        paired = a.merge(b, on=keys, suffixes=('_gef', '_ft'), validate='one_to_one')
        paired = paired.assign(family=right['family'], seed=right['seed'],
            left_model=left['model_id'], right_model=right['model_id'],
            rmse_change_ft_minus_gef=paired.rmse_ft-paired.rmse_gef,
            interpretation='target adaptation; not a scratch-versus-transfer causal effect')
        adaptations.append(paired)
    if adaptations:
        pd.concat(adaptations, ignore_index=True).to_csv(run_dir/'metrics/paired_adaptation.csv', index=False)
    checks = pd.DataFrame([dict(model_id=m['model_id'], **m.get('reproduction',{})) for m in manifest['models']])
    checks.to_csv(run_dir/'metrics/reproduction.csv', index=False)
    details = [f'# KAN 可解释性 pipeline：{manifest["run_id"]}', '',
               f'状态：{manifest["status"]}。共处理 {len(manifest["models"])} 个已有模型。', '',
               '## 协议与数据', '',
               '沿用预处理文件内保存的划分：JENDL 前 3096 行内部留出验证，末 1031 行补充数据全部参与目标阶段训练。GEF State 与目标 E 均为入射中子能量。', '',
               'GEF-only 在目标表上的 train/val 标签指目标阶段评估协议；model_training_split=external 表示模型没有使用这些目标行训练。JENDL 验证集用于早停，因此这里报告验证表现。', '',
               '预测表保留标准化输出、逆 scaler 目标、未裁剪物理反变换、与旧绘图一致的裁剪输出，以及非法值/裁剪标记。主指标采用 Yield_post；未裁剪指标单独导出。未做质量守恒后处理。', '',
               '坐标重复单独报告，不自动判作泄漏。聚合指标按来源、支持域和划分区分；重复坐标在同一来源内取均值。奇偶标签顺序为 (Z,N)。', '',
               '## JENDL 验证表现', '',
               markdown_table(val, ['model_id','stage','n','rmse','mae','log10_rmse','log10_n','clipped_fraction']) if len(val) else '此运行未包含目标验证预测。', '',
               'log10_rmse 仅对参考值和预测值均为正的行计算，覆盖数见 log10_n。', '',
               '![Validation RMSE](figures/validation_rmse.png)' if len(val) else '', '',
               '## 可追溯输出', '',
               '- manifest.json：输入与源码哈希、配置、依赖版本、实际划分和模型元数据。',
               '- audit/：行索引、能区覆盖、重复坐标与保存数据复现。',
               '- predictions/：逐行预测；metrics/：奇偶、壳区、能量和配对适应变化。',
               '- activations/：统一 probe 的激活、边/节点归因及缓存等价检查。',
               '- interventions/：候选边、同层近似归因强度随机对照、剂量响应和参数恢复检查。', '',
               '## 结论边界与下一阶段', '',
               '这些结果建立了已有模型的观测与干预入口。壳区指标是预设候选区域的描述性比较；边归因衡量标准化网络输出。需要结合干预的物理指标变化，才能讨论特异结构。', '',
               '目前已有模型的 GEF → 微调比较只能量化目标适应，不能证明迁移优于从头训练。P2 控制准备器复用原始划分和 scaler，生成独立 scratch 配置；短训练仅验证程序，不能用于科学比较。', '',
               '局部符号化应在候选结构得到跨种子与干预支持后进行，本轮不自动搜索公式或宣称发现物理定律。', '',
               '产额定义及各补充来源仍需进一步记录；MeV 沿用项目原绘图约定。缺失支持点不补零，非法幂次不伪装为有效物理零值。', '']
    if manifest.get('quantification'):
        details.extend(quantitative_report(run_dir))
    (run_dir/'report.md').write_text('\n'.join(details), encoding='utf-8')
    return run_dir/'report.md'


def quantitative_report(run_dir):
    seeds = pd.read_csv(run_dir/'metrics/physical_seed_summary.csv')
    val = seeds.loc[(seeds.dataset == 'target') & (seeds.source == 'JENDL') &
        (seeds.support_scope == 'by_split') & (seeds.split == 'val') & (seeds.prediction_column == 'Yield_post')]
    selected = ['yield_rmse', 'D3_rmse', 'odd_even_Z_mae', 'energy_delta_rmse',
                'shell_Z50_candidate_rmse', 'shell_N82_candidate_rmse']
    scores = pd.read_csv(run_dir/'metrics/physical_scores.csv')
    view = scores.loc[(scores.dataset == 'target') & (scores.source == 'JENDL') &
        (scores.support_scope == 'by_split') & (scores.split == 'val') & (scores.prediction_column == 'Yield_post')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout='constrained')
    for metric, ax in zip(selected, axes.flat):
        table = view.loc[view.metric == metric]
        labels = []
        for position, ((family, stage, arm, fraction), group) in enumerate(table.groupby(['family','stage','arm','jendl_fraction'])):
            finite = group.loc[np.isfinite(group.value)]
            labels.append(f'{family} {stage}\n{arm} j={fraction:g}')
            if not finite.empty:
                ax.scatter(np.full(len(finite), position), finite.value, s=24, alpha=.7)
                ax.plot([position-.18, position+.18], [finite.value.mean()]*2, color='black', linewidth=2)
        ax.set(title=metric, xticks=range(len(labels)), xticklabels=labels, ylabel='Error (lower is better)')
        ax.tick_params(axis='x', labelsize=7)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('JENDL validation: physical error scores by seed (each metric has its own valid support)')
    fig.savefig(run_dir/'figures/physical_scores.png', dpi=180)
    plt.close(fig)
    details = ['', '## 物理可解释性量化', '',
        '每项误差均保留可识别的计算单元与有效覆盖：产额/壳区按记录行，电荷/质量产额按聚合点，D3 按四点窗口，能量响应按核素相邻能量区间。不同指标的量纲不同，不合成为单一总分。壳区及相邻区仍为描述性区域。', '',
        '以下为 JENDL 验证集、裁剪后输出的种子汇总。标准差描述种子间分散；共同支持配对结果见 physical_paired.csv。all_rows 包含训练数据，另行保存在 CSV 中。', '',
        markdown_table(val.loc[val.metric.isin(selected)], ['family','stage','metric','n_seeds_valid','mean','seed_sd','support_identical_across_seeds']), '',
        '![Physical scores](figures/physical_scores.png)', '',
        '配对比较先取双方有效计算单元的交集再计算两侧误差；差值为后者减前者，负值代表误差下降。D3 等指标需同时看 n_common 与 common_fraction，不能只凭误差下降判断改善。', '',
        'physical_paired_seed_summary.csv 的区间来自配对差值的种子重采样，是探索性的种子均值区间，不是数据不确定性或校准的预测区间。不同种子的支持域不同时，表内会明确标记。', '',
        '干预的 physical_effects.csv 与 physical_contrasts.csv 将基线、候选边及匹配对照放在同一有效支持域计算物理误差。重复抽中的同一控制边只计一次；candidate_minus_control_mean 为候选误差增量减控制均值。总体归因选边仍属探索，不能单凭正差值宣称物理机制。', '',
        '主指标保留 Yield_post；未裁剪 Yield_physical 的完整物理评分同时写入 physical_scores.csv，并保留缺失覆盖。干预物理对比沿用配置所选输出空间。', '']
    return details
