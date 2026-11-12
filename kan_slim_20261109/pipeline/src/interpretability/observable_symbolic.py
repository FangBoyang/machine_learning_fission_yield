"""Explicit output-curve proxies with untouched assessment coordinates.

Search frequencies/centers freely; compare physical locations only afterwards.
These proxies describe observed-support marginal outputs, not KAN mechanisms.
The original target validation rows were used in early stopping, and these
marginals pool training and validation rows. Curve holdout is a separate check
of the proxy's interpolation, never an independent test of the trained KAN.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp

from common import PROJECT_ROOT, load_config
from .audit import sha256, versions, write_json
from .runner import model_ids
from .symbolic import _basis, evaluate, expression, fidelity, fit_univariate, basis_diagnostics


def coordinate_partition(coordinates, seed=42):
    """60/20/20 split stratified by parity; no yield values enter the rule."""
    x = np.asarray(coordinates, float)
    if not np.isfinite(x).all() or not np.array_equal(x, np.round(x)) or len(np.unique(x)) != len(x):
        raise ValueError('Curve coordinates must be unique finite integers')
    labels = np.full(len(x), 'fit', dtype=object)
    rng = np.random.default_rng(seed)
    for parity in (0, 1):
        indices = np.flatnonzero(x.astype(int) % 2 == parity)
        indices = indices[np.argsort(x[indices])]
        indices = rng.permutation(indices)
        count = max(1, len(indices)//5)
        labels[indices[:count]] = 'assessment'
        labels[indices[count:2*count]] = 'selection'
    return labels


def components(spec, x):
    """Evaluate separately named terms without inferring their physical cause."""
    x = np.asarray(x, float)
    t = (x-spec['center'])/spec['scale']
    matrix = _basis(t, spec['kind'], spec['parameters'], spec['degree'])
    coefficients, degree = np.asarray(spec['coefficients']), spec['degree']
    result = {'background': matrix[:, :degree+1] @ coefficients[:degree+1]}
    if spec['kind'] in ('harmonic', 'harmonic_gaussian'):
        result['harmonic'] = matrix[:, degree+1:degree+3] @ coefficients[degree+1:degree+3]
    if spec['kind'] in ('gaussian', 'gaussian_sum', 'harmonic_gaussian'):
        offset = degree+3 if spec['kind'] == 'harmonic_gaussian' else degree+1
        for index in range(offset, matrix.shape[1]):
            result[f'local_{index-offset}'] = matrix[:, index]*coefficients[index]
    elif spec['kind'] in ('tanh', 'lorentzian'):
        result[spec['kind']] = matrix[:, -1]*coefficients[-1]
    return result


def describe_terms(spec, x, axis, options):
    """Post-search comparisons; period 2 and shell centers are never fit inputs."""
    terms = components(spec, x)
    record = dict(period=np.nan, parity_projection=np.nan, parity_like_frequency=False,
                  near_shell_positive_peak=False, local_peaks=[])
    if 'harmonic' in terms:
        record['period'] = float(2*np.pi*spec['scale']/spec['parameters'][0])
        record['parity_like_frequency'] = bool(abs(record['period']-2) <= options.get('period_tolerance', .2))
        # On integer coordinates, phase at the Nyquist boundary is not unique.
        # Report the identifiable discrete alternating projection instead.
        record['parity_projection'] = float(np.mean(terms['harmonic']*((-1.)**np.asarray(x, int))))
    p, degree = spec['parameters'], spec['degree']
    if spec['kind'] == 'harmonic_gaussian':
        params, coefficients = p[1:], spec['coefficients'][degree+3:]
    elif spec['kind'] in ('gaussian', 'gaussian_sum'):
        params, coefficients = p, spec['coefficients'][degree+1:]
    else:
        params, coefficients = [], []
    target = options.get('shell_centers', {}).get(axis, 50 if axis == 'Z' else 82)
    for index, (center, width, amplitude) in enumerate(zip(params[::2], params[1::2], coefficients)):
        center, width = spec['center']+spec['scale']*center, spec['scale']*width
        in_support = bool(np.min(x) <= center <= np.max(x))
        near = bool(in_support and amplitude > 0 and abs(center-target) <= options.get('shell_distance', 3)
                    and width <= options.get('maximum_shell_width', 6))
        record['local_peaks'].append(dict(term=index, center=float(center), width=float(width),
            amplitude=float(amplitude), in_observed_support=in_support, near_shell=near))
        record['near_shell_positive_peak'] |= near
    return record


def residual_search(candidates, x, y, masks, options):
    """Search weak periodic residuals after a selected non-harmonic background.

    Both stages use fit/selection only. The assessment set remains untouched;
    selection reuse is disclosed and no coefficient is refit on assessment.
    """
    background = copy.deepcopy(next(c for c in candidates if c['eligible'] and c['kind'] not in ('harmonic', 'harmonic_gaussian')))
    fit, selection, assessment = [masks[k] for k in ('fit', 'selection', 'assessment')]
    xf, xs, xa = x[fit], x[selection], x[assessment]
    residual_fit = np.log(y[fit])-evaluate(background, xf)
    residual_selection = np.log(y[selection])-evaluate(background, xs)
    limits = options.get('regression', {})
    _, search = fit_univariate(xf, residual_fit, xs, residual_selection,
        max_degree=1, background_degree=1, max_frequency=(xf.max()-xf.min())/2*np.pi,
        complexity_weight=limits.get('complexity_weight', .001),
        max_condition_number=limits.get('max_condition_number', 1e5),
        max_component_ratio=limits.get('max_component_ratio', 10.))
    allowed = [c for c in search if c['eligible'] and c['kind'] in ('harmonic', 'polynomial')]
    residual = copy.deepcopy(allowed[0])
    ya = np.log(y[assessment])
    baseline = evaluate(background, xa)
    prediction = baseline+evaluate(residual, xa)
    score, control = fidelity(ya, prediction), fidelity(ya, baseline)
    gain = 1-score['rmse']/control['rmse'] if control['rmse'] > 1e-10 else 0.
    period = float(2*np.pi*residual['scale']/residual['parameters'][0]) if residual['kind'] == 'harmonic' else np.nan
    candidate = bool(np.isfinite(period) and abs(period-2) <= options.get('period_tolerance', .2) and
        gain >= options.get('minimum_background_improvement', .1) and
        score['normalized_rmse'] <= options.get('maximum_assessment_nrmse', .15))
    record = dict(residual_period=period, residual_kind=residual['kind'], residual_parity_candidate=candidate,
        residual_background_improvement=float(gain), residual_total_assessment_nrmse=score['normalized_rmse'])
    details = dict(background=background, residual=residual, candidates=search,
        assessment=score, background_assessment=control,
        interpretation='secondary residual proxy search; both stages reuse selection, assessment untouched')
    return record, details


def fit_curve(x, yields, axis, options):
    x, y = np.asarray(x, float), np.asarray(yields, float)
    if x.shape != y.shape:
        raise ValueError('Coordinates and yields must align')
    split = coordinate_partition(x, options.get('split_seed', 42))
    positive = np.isfinite(y) & (y > 0)
    masks = {name: positive & (split == name) for name in ('fit', 'selection', 'assessment')}
    if any(masks[name].sum() < count for name, count in [('fit', 12), ('selection', 4), ('assessment', 4)]):
        raise ValueError('Insufficient positive curve support for fit/selection/assessment')
    xf, yf = x[masks['fit']], np.log(y[masks['fit']])
    xs, ys = x[masks['selection']], np.log(y[masks['selection']])
    regression = dict(options.get('regression', {}))
    # Unit-spaced integer observations identify frequencies only up to Nyquist.
    regression['max_frequency'] = (xf.max()-xf.min())/2*np.pi
    best, candidates = fit_univariate(xf, yf, xs, ys, **regression)
    background = copy.deepcopy(next(c for c in candidates if c['kind'] == 'polynomial' and c['eligible']))
    xa, ya = x[masks['assessment']], np.log(y[masks['assessment']])
    assessment = fidelity(ya, evaluate(best, xa))
    smooth = fidelity(ya, evaluate(background, xa))
    improvement = 1-assessment['rmse']/smooth['rmse'] if smooth['rmse'] > 1e-12 else 0.
    description = describe_terms(best, x[positive], axis, options)
    # A frequency/location match alone does not pass the predictive criterion.
    adequate = assessment['normalized_rmse'] <= options.get('maximum_assessment_nrmse', .15)
    improved = improvement >= options.get('minimum_background_improvement', .1)
    record = dict(kind=best['kind'], complexity=best['complexity'], n_observed=len(x), n_positive=int(positive.sum()),
        condition_number=best['condition_number'], component_ratio=best['component_ratio'],
        usable_condition_number=best['usable_condition_number'], discrete_nyquist_alias=best['discrete_nyquist_alias'],
        n_rejected_degenerate=sum(not c['eligible'] for c in candidates),
        positive_fraction=float(positive.mean()), n_fit=int(masks['fit'].sum()), n_selection=int(masks['selection'].sum()),
        n_assessment=int(masks['assessment'].sum()), assessment_log_rmse=assessment['rmse'],
        assessment_nrmse=assessment['normalized_rmse'], background_assessment_log_rmse=smooth['rmse'],
        background_improvement=float(improvement), adequate_proxy=bool(adequate),
        parity_candidate=bool(adequate and improved and description['parity_like_frequency']),
        shell_candidate=bool(adequate and improved and description['near_shell_positive_peak']),
        assessment_extrapolation_fraction=float(np.mean((xa < xf.min()) | (xa > xf.max()))),
        **{k:v for k,v in description.items() if k != 'local_peaks'})
    points = pd.DataFrame(dict(coordinate=x, yield_observed=y, positive=positive, split=split,
        log_proxy=evaluate(best, x), log_background=evaluate(background, x)))
    for name, values in components(best, x).items():
        points[f'component_{name}'] = values
    details = dict(selected=best, smooth_background=background, candidates=candidates,
        formula_log_yield=str(expression(best, sp.Symbol(axis))), terms=description,
        assessment=assessment, background_assessment=smooth,
        interpretation='observed-support output proxy; curve holdout does not test KAN generalization')
    if options.get('residual_search', True):
        residual_record, residual_details = residual_search(candidates, x, y, masks, options)
        record.update(residual_record)
        residual_details['formula_log_yield'] = str(expression(residual_details['background'], sp.Symbol(axis))+
                                                  expression(residual_details['residual'], sp.Symbol(axis)))
        details['residual_search'] = residual_details
        points['residual_background'] = evaluate(residual_details['background'], x)
        points['residual_fitted'] = evaluate(residual_details['residual'], x)
    return record, details, points


def _curve(path, axis, energy=None):
    table = pd.read_csv(path)
    table = table.loc[table.source.eq('JENDL') & table.support_scope.eq('all_rows') & table.split.eq('all_rows')]
    if energy is not None:
        table = table.loc[table.E.eq(energy)]
    if table.duplicated(['E', axis]).any():
        raise ValueError(f'Duplicate curve coordinates in {path}')
    return table.sort_values(['E', axis])


def _plot(points, details, path, title):
    residual = 'residual_search' in details
    fig, axes = plt.subplots(3 if residual else 2, 1, figsize=(8, 8 if residual else 6), sharex=True, layout='constrained')
    colors = dict(fit='0.65', selection='tab:blue', assessment='tab:red')
    for name, group in points.loc[points.positive].groupby('split'):
        axes[0].scatter(group.coordinate, np.log(group.yield_observed), c=colors[name], s=13, label=name)
    axes[0].plot(points.coordinate, points.log_proxy, c='black', lw=1, label=details['selected']['kind'])
    axes[0].plot(points.coordinate, points.log_background, '--', lw=1, label=details.get('background_label', 'polynomial-only control'))
    axes[0].set(title=title, ylabel='log observed-support yield')
    axes[0].legend(fontsize=8)
    columns = [c for c in points if c.startswith('component_') and c != 'component_background']
    for column in columns:
        axes[1].plot(points.coordinate, points[column], label=column.removeprefix('component_'))
    if columns:
        axes[1].legend(fontsize=8)
    axes[1].set(xlabel='Integer nuclear coordinate', ylabel='Fitted log-yield term')
    if residual:
        for name, group in points.loc[points.positive].groupby('split'):
            axes[2].scatter(group.coordinate, np.log(group.yield_observed)-group.residual_background, c=colors[name], s=13)
        axes[2].plot(points.coordinate, points.residual_fitted, color='black', lw=1)
        axes[2].set(xlabel='Integer nuclear coordinate', ylabel='Secondary residual search')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fixed_basis_fit(spec, x, log_y, max_condition_number=1e5, max_component_ratio=10.):
    x, log_y = np.asarray(x, float), np.asarray(log_y, float)
    if x.shape != log_y.shape or x.ndim != 1 or len(x) < 4 or not np.isfinite(x).all() or not np.isfinite(log_y).all():
        raise ValueError('Insufficient finite aligned common fit support')
    result = copy.deepcopy(spec)
    matrix = _basis((x-spec['center'])/spec['scale'], spec['kind'], spec['parameters'], spec['degree'])
    result['coefficients'] = np.linalg.lstsq(matrix, log_y, rcond=1e-10)[0].tolist()
    diagnostics = basis_diagnostics(result, x, log_y)
    if len(x) <= diagnostics['rank']+2 or (diagnostics['rank'] < matrix.shape[1] and not diagnostics['discrete_nyquist_alias']):
        raise ValueError('Insufficient identifiable common fit support')
    if diagnostics['usable_condition_number'] > max_condition_number or diagnostics['component_ratio'] > max_component_ratio:
        raise ValueError('Degenerate or cancelling common-support basis')
    result.update(diagnostics)
    return result


def matched_component_contrasts(source, model_id, axis, energy, details, points, input_hashes,
                                refitter=_fixed_basis_fit, evaluator=evaluate, component_evaluator=components):
    """Reuse frozen grammar on common support of candidate and unique controls.

    Nonlinear constants/form are frozen from the baseline. Only coefficients
    are refit on baseline fit coordinates; evaluate on baseline assessment
    coordinates. Report proxy error alongside changes of discrete components.
    """
    folder = source/'interventions'/model_id
    plan_path = folder/'plan.csv'
    if not plan_path.exists():
        return []
    plan = pd.read_csv(plan_path)
    input_hashes[str(plan_path)] = sha256(plan_path)
    filename = 'charge_yields.csv' if axis == 'Z' else 'neutron_yields.csv'
    baseline = points.set_index('coordinate').yield_observed
    labels = points.set_index('coordinate').split
    spec = details['selected']
    results = []
    cache = {}

    def read(scenario, dose):
        key = (scenario, dose)
        if key not in cache:
            path = folder/'metrics'/(scenario.replace(':', '_')+f'__dose_{dose:g}')/filename
            if not path.exists():
                raise FileNotFoundError(path)
            input_hashes[str(path)] = sha256(path)
            cache[key] = _curve(path, axis, energy).set_index(axis).Yield_pred.reindex(baseline.index)
        return cache[key]

    candidate_rows = plan.loc[plan.kind.eq('candidate')]
    for _, candidate in candidate_rows.iterrows():
        for kind in sorted(set(plan.kind)-{'candidate'}):
            controls = plan.loc[plan.candidate.eq(candidate.candidate) & plan.kind.eq(kind)]
            controls = controls.drop_duplicates('edge_id')
            for dose in (.5, 1.):
                scenario_names = [candidate.scenario]+controls.scenario.tolist()
                table = pd.concat([baseline.rename('baseline')]+[read(s, dose).rename(s) for s in scenario_names], axis=1)
                valid = np.isfinite(table).all(axis=1) & table.gt(0).all(axis=1)
                common = table.loc[valid]
                x = common.index.to_numpy(float)
                fit = labels.reindex(common.index).eq('fit').to_numpy()
                assess = labels.reindex(common.index).eq('assessment').to_numpy()
                identity = dict(model_id=model_id, axis=axis, E=energy, candidate=candidate.candidate,
                    control_kind=kind, dose=dose, n_unique_controls=len(controls), n_union=len(table),
                    n_common=len(common), common_fraction=float(valid.mean()), n_assessment=int(assess.sum()),
                    common_coordinates_hash=hashlib.sha256(x.tobytes()).hexdigest()[:16])
                if not len(controls) or assess.sum() < 4:
                    results.append(dict(**identity, status='insufficient_common_assessment'))
                    continue
                try:
                    fits = [refitter(spec, x[fit], np.log(common[c].to_numpy()[fit])) for c in common]
                except ValueError as exc:
                    results.append(dict(**identity, status=str(exc)))
                    continue
                errors = [fidelity(np.log(common[c].to_numpy()[assess]), evaluator(f, x[assess]))['normalized_rmse']
                          for c, f in zip(common, fits)]
                term_values = [component_evaluator(f, x[assess]) for f in fits]
                for term in term_values[0]:
                    if term == 'background':
                        continue
                    # Signed mean for local peaks; identifiable parity projection for harmonic.
                    weights = (-1.)**x[assess].astype(int) if term == 'harmonic' else np.ones(assess.sum())
                    amplitudes = np.array([np.mean(v[term]*weights) for v in term_values])
                    deltas = amplitudes[1:]-amplitudes[0]
                    results.append(dict(**identity, status='ok', term=term,
                        baseline_component=float(amplitudes[0]), candidate_change=float(deltas[0]),
                        control_change_mean=float(np.mean(deltas[1:])), control_change_min=float(np.min(deltas[1:])),
                        control_change_max=float(np.max(deltas[1:])),
                        candidate_minus_control=float(deltas[0]-np.mean(deltas[1:])),
                        baseline_proxy_nrmse=float(errors[0]), candidate_proxy_nrmse=float(errors[1]),
                        worst_control_proxy_nrmse=float(max(errors[2:])),
                        interpretation='fixed-basis descriptive intervention contrast; not physical specificity proof'))
    return results


def execute(config_path, run_id):
    root = Path(PROJECT_ROOT)
    path = Path(config_path)
    config = load_config(path if path.is_absolute() else root/path)
    if Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('run-id must be a single folder name')
    source = root/config['source_run']
    source_manifest = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if source_manifest['status'] != 'complete':
        raise ValueError('Source quantification run must be complete')
    output = root/'pipeline/output/interpretability'/run_id
    output.mkdir(parents=True, exist_ok=False)
    options = config.get('observable_symbolic', {})
    manifest = dict(status='running', run_id=run_id, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        python=sys.executable, versions=versions(), config=config, results=[], inputs={},
        source_hashes={str(p.relative_to(root)):sha256(p) for p in (root/'pipeline/src').rglob('*.py')})
    manifest['inputs'][str(source/'manifest.json')] = sha256(source/'manifest.json')
    rows, interventions = [], []
    write_json(output/'manifest.json', manifest)
    try:
        selected = model_ids(config['models'])
        for model_index, model_id in enumerate(selected):
            print(f'[{model_index+1}/{len(selected)}] Observable formulas: {model_id}', flush=True)
            for axis, filename in [('Z', 'charge_yields.csv'), ('N', 'neutron_yields.csv')]:
                curve_path = source/'metrics'/model_id/'target'/filename
                manifest['inputs'][str(curve_path)] = sha256(curve_path)
                curves = _curve(curve_path, axis)
                for energy_index, (energy, curve) in enumerate(curves.groupby('E', sort=True)):
                    sources = [(model_id, 'Yield_pred')]
                    if model_index == 0:
                        sources.append(('JENDL_reference', 'Yield_ref'))
                    for label, column in sources:
                        folder = output/label/f'{axis}_energy_{energy_index}'
                        folder.mkdir(parents=True)
                        identity = dict(model_id=label, axis=axis, E=float(energy), source='JENDL', support_scope='all_rows',
                            family=curve.family.iloc[0] if column == 'Yield_pred' else 'reference',
                            stage=curve.stage.iloc[0] if column == 'Yield_pred' else 'reference',
                            seed=int(curve.seed.iloc[0]) if column == 'Yield_pred' else -1,
                            n_input_records=int(curve.n_records.sum()),
                            n_clipped_records=int(curve.n_clipped_records.sum()) if column == 'Yield_pred' else 0)
                        try:
                            record, details, points = fit_curve(curve[axis], curve[column], axis, options)
                        except ValueError as exc:
                            rows.append(dict(**identity, status='fit_failed', error=str(exc)))
                            continue
                        rows.append(dict(**identity, status='ok', **record))
                        points.to_csv(folder/'points.csv', index=False)
                        write_json(folder/'formulas.json', details)
                        _plot(points, details, folder/'decomposition.png', f'{label} | {axis} | E={energy:g} MeV')
                        if column == 'Yield_pred' and config.get('interventions', True):
                            interventions.extend(matched_component_contrasts(source, model_id, axis, energy, details, points, manifest['inputs']))
            manifest['results'] = rows
            write_json(output/'manifest.json', manifest)
        for path, digest in manifest['inputs'].items():
            if sha256(path) != digest:
                raise RuntimeError(f'Source changed during analysis: {path}')
        table = pd.DataFrame(rows)
        table.to_csv(output/'curve_summary.csv', index=False)
        pd.DataFrame(interventions).to_csv(output/'component_intervention_contrasts.csv', index=False)
        from .report import markdown_table
        report = ['# 观测曲线的显式符号分解', '',
            '对 JENDL 来源、每个入射能量的观测支持域边际产额取自然对数。缺失或非正点不填补；拟合/选择/评估坐标按奇偶分层拆为 60/20/20。频率、局部峰中心与宽度由拟合点自由优化，公式由选择点决定。', '',
            '**解释范围：这些是 KAN 输出的曲线代理。all_rows 包括原训练数据；留出的曲线点只检验代理插值，不是神经网络的独立测试集。边际产额仍受观测核素覆盖及裁剪影响。**', '',
            markdown_table(table, ['model_id','axis','E','kind','positive_fraction','assessment_nrmse','background_improvement','period','parity_candidate','shell_candidate']), '',
            '## 非谐波背景后的弱周期搜索', '',
            '为避免总体双峰形状掩盖小的奇偶残差，另从同一候选库选取非谐波背景，在拟合残差上搜索自由频率，并与残差常数/线性式比较。两个阶段复用选择集，评估集保持未使用；这是单独的输出代理诊断，尚未接入分量干预表。', '',
            markdown_table(table, ['model_id','axis','E','residual_kind','residual_period','residual_total_assessment_nrmse','residual_background_improvement','residual_parity_candidate']), '',
            '候选标准：留出 log-yield NRMSE ≤ 0.15，较选择集选出的纯多项式背景 RMSE 至少下降 10%；另要求周期接近 2（±0.2），或正局部峰中心接近 Z=50/N=82（±3，宽度≤6）。位置/周期只用于事后标注，不作为拟合约束。阈值与全部候选公式均保存于 manifest/formulas。', '',
            '整数坐标上 Nyquist 边界的连续相位不唯一，故报告离散 (-1)^x 投影；局部峰不是壳机制的唯一解释。所有拟合失败者保留。seed 1 为方法开发，跨种子仅描述稳定性。', '',
            '数值可辨识筛选另限制拟合基矩阵条件数和单项/信号幅度比（阈值见配置），防止两个巨大分量互相抵消后被误认为可解释峰。拒绝的候选仍保存在公式搜索记录中。', '',
            '整数采样边界的严格周期2是一个特殊情况：sin/cos只对应一个离散可识别方向，使用有效秩上的条件数及最小范数系数，并保留相位不可识别标记；不会按一般病态基函数剔除。', '',
            '若启用干预，component_intervention_contrasts.csv 对候选和去重匹配对照取共同正支持，固定基线非线性形式，只在原拟合坐标重估系数，并在原评估坐标报告分量变化及代理误差。共同支持不足或失真大的代理不能支持机制结论；总体性能变化需联合原 physical_contrasts.csv 阅读。']
        (output/'report.md').write_text('\n'.join(report), encoding='utf-8')
        manifest.update(status='complete', completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        n_intervention_contrasts=len(interventions))
        write_json(output/'manifest.json', manifest)
        print(f'Complete: {output / "report.md"}', flush=True)
        return output
    except Exception as exc:
        manifest.update(status='failed', error=str(exc), results=rows)
        write_json(output/'manifest.json', manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pipeline/configs/interpretability/w_observable_symbolic.yaml')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    execute(args.config, args.run_id)


if __name__ == '__main__':
    main()
