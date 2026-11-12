"""Predefined local curve windows for free-form nuclear yield diagnostics.

Windows are fixed by coordinates, not outcomes or shell positions. All windows
and failures are retained. They overlap and are not independent replications.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from common import PROJECT_ROOT, load_config
from .audit import sha256, versions, write_json
from .observable_symbolic import _curve, _plot, fit_curve, matched_component_contrasts
from .report import markdown_table
from .runner import model_ids


def coordinate_windows(coordinates, width=25, stride=12):
    """Cover the observed range, including endpoints, without looking at yields."""
    x = np.asarray(coordinates, float)
    if not len(x) or not np.isfinite(x).all() or not np.allclose(x, np.round(x), atol=1e-10, rtol=0):
        raise ValueError('Local windows require finite integer coordinates')
    if width < 20 or stride < 1 or stride > width:
        raise ValueError('Window width>=20 and 1<=stride<=width required')
    lo, hi = int(x.min()), int(x.max())
    if hi-lo+1 <= width:
        return [(lo, hi)]
    starts = list(range(lo, hi-width+2, stride))
    if starts[-1] != hi-width+1:
        starts.append(hi-width+1)
    return [(start, start+width-1) for start in starts]


def execute(config_path, run_id):
    root = Path(PROJECT_ROOT)
    path = Path(config_path)
    config = load_config(path if path.is_absolute() else root/path)
    if Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('run-id must be a single folder name')
    source = root/config['source_run']
    if json.loads((source/'manifest.json').read_text(encoding='utf-8'))['status'] != 'complete':
        raise ValueError('Source quantification must be complete')
    output = root/'pipeline/output/interpretability'/run_id
    output.mkdir(parents=True, exist_ok=False)
    options, window_options = config.get('observable_symbolic', {}), config.get('windows', {})
    fitter, contrast_options = fit_curve, {}
    if config.get('method', 'compact') == 'smooth_harmonic':
        from . import smooth_symbolic
        fitter = smooth_symbolic.fit_curve
        contrast_options = dict(refitter=smooth_symbolic.refit, evaluator=smooth_symbolic.evaluate,
                                component_evaluator=smooth_symbolic.components)
    manifest = dict(status='running', run_id=run_id, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        python=sys.executable, versions=versions(), config=config, results=[], inputs={},
        source_hashes={str(p.relative_to(root)):sha256(p) for p in (root/'pipeline/src').rglob('*.py')})
    manifest['inputs'][str(source/'manifest.json')] = sha256(source/'manifest.json')
    write_json(output/'manifest.json', manifest)
    rows, interventions, sensitivity = [], [], []
    try:
        ids = model_ids(config['models'])
        for model_index, model_id in enumerate(ids):
            print(f'[{model_index+1}/{len(ids)}] Local symbolic search: {model_id}', flush=True)
            for axis, filename in [('Z', 'charge_yields.csv'), ('N', 'neutron_yields.csv')]:
                path = source/'metrics'/model_id/'target'/filename
                manifest['inputs'][str(path)] = sha256(path)
                curves = _curve(path, axis)
                for ei, (energy, curve) in enumerate(curves.groupby('E', sort=True)):
                    windows = coordinate_windows(curve[axis], **window_options)
                    sources = [(model_id, 'Yield_pred')]
                    if model_index == 0:
                        sources.append(('JENDL_reference', 'Yield_ref'))
                    for label, column in sources:
                        for wi, (lo, hi) in enumerate(windows):
                            part = curve.loc[curve[axis].between(lo, hi)]
                            folder = output/label/f'{axis}_energy_{ei}'/f'window_{lo}_{hi}'
                            folder.mkdir(parents=True)
                            identity = dict(model_id=label, axis=axis, E=float(energy), window_low=lo, window_high=hi,
                                family=part.family.iloc[0] if column == 'Yield_pred' else 'reference',
                                seed=int(part.seed.iloc[0]) if column == 'Yield_pred' else -1,
                                stage=part.stage.iloc[0] if column == 'Yield_pred' else 'reference')
                            try:
                                record, details, points = fitter(part[axis], part[column], axis, options)
                            except ValueError as exc:
                                rows.append(dict(**identity, status='fit_failed', error=str(exc)))
                                continue
                            record.setdefault('residual_parity_candidate', False)
                            rows.append(dict(**identity, status='ok', **record))
                            points.to_csv(folder/'points.csv', index=False)
                            write_json(folder/'formulas.json', details)
                            candidate = record['parity_candidate'] or record['shell_candidate']
                            if wi == 0 or candidate or record.get('residual_parity_candidate', False):
                                _plot(points, details, folder/'decomposition.png', f'{label} | {axis} {lo}-{hi} | E={energy:g}')
                            if column == 'Yield_pred' and config.get('interventions', True) and candidate:
                                contrasts = matched_component_contrasts(source, model_id, axis, energy, details, points, manifest['inputs'], **contrast_options)
                                for item in contrasts:
                                    valid = item['status'] == 'ok'
                                    qualified = bool(valid and item['common_fraction'] >= .8 and
                                        max(item['baseline_proxy_nrmse'], item['candidate_proxy_nrmse'], item['worst_control_proxy_nrmse']) <= options.get('maximum_assessment_nrmse', .15))
                                    interventions.append(dict(item, window_low=lo, window_high=hi,
                                        adequate_common_proxy=qualified, parity_candidate=record['parity_candidate'], shell_candidate=record['shell_candidate']))
                            # Real-background sensitivity, explicitly injected rather
                            # than discovered physics. Same fixed window and holdout.
                            if label == 'JENDL_reference':
                                for amplitude in config.get('injection_log_amplitudes', []):
                                    modified = part[column].to_numpy(float)*np.exp(float(amplitude)*(-1.)**part[axis].to_numpy(int))
                                    injected, _, _ = fitter(part[axis], modified, axis, options)
                                    sensitivity.append(dict(**identity, injected_log_amplitude=float(amplitude),
                                        injected_effect='exact alternating log-yield component; synthetic sensitivity only', **injected))
            manifest['results'] = rows
            write_json(output/'manifest.json', manifest)
        for path, digest in manifest['inputs'].items():
            if sha256(path) != digest:
                raise RuntimeError(f'Input changed during local analysis: {path}')
        table = pd.DataFrame(rows)
        table.to_csv(output/'window_summary.csv', index=False)
        pd.DataFrame(interventions).to_csv(output/'candidate_component_contrasts.csv', index=False)
        pd.DataFrame(sensitivity).to_csv(output/'injection_sensitivity.csv', index=False)
        candidates = table.loc[table.parity_candidate.eq(True) | table.shell_candidate.eq(True) | table.residual_parity_candidate.eq(True)]
        report = ['# 局部观测曲线的符号诊断', '',
            f'方法：{config.get("method", "compact")}。smooth_harmonic 使用可导出的分段三次多项式背景及自由谐波项，是混合输出代理，不是原 KAN 的短解析式。', '',
            '窗口只按观测坐标和固定宽度/步长生成，不按拟合质量或壳位置选择。每窗单独按奇偶分层拆分拟合/选式/评估点，使用自由频率和自由峰位置。所有窗口、失败者及原始点均保留。', '',
            f'共{len(table)}个窗口记录；下表只列达到主/残差候选条件的窗口，完整结果见window_summary.csv。', '',
            markdown_table(candidates, ['model_id','axis','E','window_low','window_high','kind','period','assessment_nrmse','background_improvement','parity_candidate','shell_candidate','residual_parity_candidate']), '',
            '周期2边界使用整数格点上的有效秩，连续相位仍不可识别。阈值与全局研究一致；本轮方法开发属探索性，窗口重叠，不能把窗口数当独立样本数。局部代理不证明全网络解析或核物理机制。', '',
            '参考曲线注入已知交替项的敏感性另见injection_sensitivity.csv。这些是人工信号，不参与物理候选或模型比较；未检出注入项表示此支持域/背景下方法可能不够敏感。', '',
            '候选主公式连接到原网络已有候选边/匹配对照干预。candidate_component_contrasts.csv报告共同窗口、分量变化和所有代理误差；adequate_common_proxy要求覆盖≥80%且基线/候选/所有对照NRMSE≤0.15。原选边按总体归因，不能自动称为奇偶/壳专用通路。残差支路仍是单独代理诊断。', '',
            'all_rows曲线包括原训练数据，局部留出只检验代理插值。边际产额受缺失核素、裁剪与源定义影响；跨种子共享相同数据，不能声称独立实验验证。']
        (output/'report.md').write_text('\n'.join(report), encoding='utf-8')
        manifest.update(status='complete', completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            n_intervention_contrasts=len(interventions), n_sensitivity_records=len(sensitivity))
        write_json(output/'manifest.json', manifest)
        print(f'Complete: {output / "report.md"}', flush=True)
        return output
    except Exception as exc:
        manifest.update(status='failed', error=str(exc), results=rows)
        write_json(output/'manifest.json', manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pipeline/configs/interpretability/w_local_symbolic.yaml')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    execute(args.config, args.run_id)


if __name__ == '__main__':
    main()
