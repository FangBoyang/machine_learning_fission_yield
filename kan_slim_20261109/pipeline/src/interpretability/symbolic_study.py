"""Local native-edge symbolic regression with held-out network replacement tests."""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import PROJECT_ROOT, load_config
from .audit import read_dataset, label_split, validate_split, balanced_probe, write_json, sha256, versions
from .attribution import _temporary_capture
from .model_adapter import ModelAdapter
from .observables import compute_observables
from .quantification import measurement_units, score_units, compare_units
from .runner import model_ids, attach_predictions
from .symbolic import fit_univariate, evaluate, expression, fidelity, physical_input_expression, replace_edges


def calibration_split(frame, seed=42, selection_fraction=.25, per_stratum=16):
    """Use target training rows only, grouping every energy/source of a nucleus."""
    train = frame.loc[frame.split == 'train'].copy()
    nuclei = train[['Z', 'A']].drop_duplicates().sort_values(['Z', 'A'])
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(len(nuclei))[:max(1, int(len(nuclei)*selection_fraction))]
    selected = set(map(tuple, nuclei.iloc[chosen].to_numpy()))
    mask = np.array([(z, a) in selected for z, a in zip(train.Z, train.A)])
    fit = balanced_probe(train.loc[~mask], per_stratum, seed)
    select = balanced_probe(train.loc[mask], per_stratum, seed+1)
    return fit, select


def native_capture(adapter, frame, attribution=False):
    with _temporary_capture(adapter.model), torch.no_grad():
        adapter.model(torch.as_tensor(adapter.encode(frame), dtype=adapter.dtype, device=adapter.device))
        values = adapter.model.spline_postacts[0].detach().cpu().numpy().copy()
        if attribution:
            adapter.model.attribute(plot=False, out_score=torch.ones(1, dtype=adapter.dtype, device=adapter.device))
            scores = adapter.model.edge_scores[0].detach().cpu().numpy().copy()
        else:
            scores = None
    return values, scores


def analyze_model(adapter, frame, fit_frame, select_frame, output, options):
    output.mkdir(parents=True, exist_ok=False)
    fit_x, select_x, full_x = [adapter.encode(f) for f in (fit_frame, select_frame, frame)]
    fit_edges, importance = native_capture(adapter, fit_frame, attribution=True)
    select_edges, _ = native_capture(adapter, select_frame)
    full_edges, _ = native_capture(adapter, frame)
    baseline = adapter.predict(full_x)
    metadata = attach_predictions(adapter, frame, baseline)
    baseline_norm = baseline.pred_norm.to_numpy()
    val = frame.split.eq('val').to_numpy()
    replacements, selected_records, candidates = {}, [], []
    symbolic_options = options.get('regression', {})
    # One highest-attribution active first-layer edge per physical input. This
    # rule uses calibration training data, not the final validation outcomes.
    numeric = adapter.model.act_fun[0].mask.detach().cpu().numpy().T
    symbolic = adapter.model.symbolic_fun[0].mask.detach().cpu().numpy()
    active = (numeric != 0) | (symbolic != 0)
    fig, axes = plt.subplots(1, len(adapter.features), figsize=(4*len(adapter.features), 3.6), squeeze=False, layout='constrained')
    for input_, feature in enumerate(adapter.features):
        scores = np.where(active[:, input_], importance[:, input_], -np.inf)
        if not np.isfinite(scores).any():
            continue
        node = int(np.argmax(scores))
        best, search = fit_univariate(fit_x[:, input_], fit_edges[:, node, input_],
            select_x[:, input_], select_edges[:, node, input_], **symbolic_options)
        edge = (0, input_, node)
        replacements[edge] = best
        final = fidelity(full_edges[val, node, input_], evaluate(best, full_x[val, input_]))
        best['formula_normalized'] = str(expression(best))
        best['formula_physical'] = str(expression(best, physical_input_expression(adapter, input_)))
        record = dict(model_id=adapter.model_id, edge_id=f'L0:I{input_}:O{node}', feature=feature,
            attribution=float(scores[node]), kind=best['kind'], complexity=best['complexity'],
            selection_nrmse=best['selection']['normalized_rmse'], validation_nrmse=final['normalized_rmse'],
            validation_r2=final['r2'], formula_physical=best['formula_physical'],
            interpretation='local network edge; delta_np is supplied prior' if feature == 'delta_np' else 'local network edge only')
        selected_records.append(record)
        candidates.append(dict(edge=list(edge), feature=feature, selected=best, search=search, validation=final))
        ax = axes[0, input_]
        ax.scatter(full_x[val, input_], full_edges[val, node, input_], s=7, alpha=.3, label='KAN validation activations')
        grid = np.linspace(full_x[:, input_].min(), full_x[:, input_].max(), 400)
        ax.plot(grid, evaluate(best, grid), color='black', label=best['kind'])
        ax.set(title=f'{feature}: {record["edge_id"]}', xlabel='Saved encoded input', ylabel='Full edge activation')
        ax.legend(fontsize=7)
    fig.savefig(output/'edge_formulas.png', dpi=170)
    plt.close(fig)
    write_json(output/'formulas.json', candidates)
    pd.DataFrame(selected_records).to_csv(output/'edge_fits.csv', index=False)
    baseline.to_csv(output/'baseline_predictions.csv', index=False)
    obs_options = dict(prediction_column='Yield_post', energy_unit='MeV')
    baseline_units = measurement_units(metadata, compute_observables(metadata, obs_options), obs_options)
    all_effects, network_rows = [], []
    scenarios = [(f'L{l}_I{i}_O{j}', {edge: spec}) for edge, spec in replacements.items() for l, i, j in [edge]]
    scenarios.append(('joint_selected_edges', replacements))
    saved_state = {k: v.detach().clone() for k, v in adapter.model.state_dict().items()}
    for name, replacement in scenarios:
        with replace_edges(adapter.model, replacement):
            changed = adapter.predict(full_x)
        if any(not torch.equal(value, adapter.model.state_dict()[key]) for key, value in saved_state.items()):
            raise RuntimeError('Symbolic replacement failed exact parameter restoration')
        joined = attach_predictions(adapter, frame, changed)
        units = measurement_units(joined, compute_observables(joined, obs_options), obs_options)
        effect = compare_units(baseline_units, units).assign(model_id=adapter.model_id, scenario=name)
        all_effects.append(effect)
        normalized = fidelity(baseline_norm[val], changed.pred_norm.to_numpy()[val])
        physical = fidelity(baseline.Yield_post.to_numpy()[val], changed.Yield_post.to_numpy()[val])
        reference_rmse = np.sqrt(np.mean((frame.loc[val, 'Yield_ref']-baseline.loc[val, 'Yield_post'])**2))
        changed_rmse = np.sqrt(np.mean((frame.loc[val, 'Yield_ref']-changed.loc[val, 'Yield_post'])**2))
        delta_clipped = float(changed.loc[val, 'clipped'].mean()-baseline.loc[val, 'clipped'].mean())
        view = effect.loc[(effect.source == 'JENDL') & (effect.split == 'val') & (effect.support_scope == 'by_split')]
        supported = view.n_common.gt(0) & view.common_fraction.ge(options.get('minimum_common_fraction', .8))
        metric_relative = abs(view.delta_right_minus_left)/np.maximum(abs(view.left_value), 1e-8)
        passed = bool(physical['normalized_rmse'] <= options.get('yield_fidelity_tolerance', .05) and
            changed_rmse <= reference_rmse*(1+options.get('rmse_increase_tolerance', .05)) and
            supported.all() and (metric_relative <= options.get('physical_metric_relative_tolerance', .1)).all())
        network_rows.append(dict(model_id=adapter.model_id, scenario=name, n_replaced_edges=len(replacement),
            normalized_output_nrmse=normalized['normalized_rmse'], physical_yield_nrmse=physical['normalized_rmse'],
            validation_reference_rmse=float(reference_rmse), validation_replacement_rmse=float(changed_rmse),
            delta_clipped_fraction=delta_clipped, preservation_screen_passed=passed,
            maximum_relative_physics_error_change=float(metric_relative.max()),
            minimum_common_fraction=float(view.common_fraction.min()),
            interpretation='engineering fidelity screen; not physics mechanism evidence'))
        changed.to_csv(output/f'{name}_predictions.csv', index=False)
    restored = adapter.predict(full_x)
    restored_error = float(np.max(abs(restored.pred_norm.to_numpy()-baseline_norm)))
    if restored_error != 0:
        raise RuntimeError('Network predictions changed after restoring symbolic edits')
    pd.concat(all_effects, ignore_index=True).to_csv(output/'physical_preservation.csv', index=False)
    pd.DataFrame(network_rows).to_csv(output/'network_preservation.csv', index=False)
    return dict(model_id=adapter.model_id, edge_fits=selected_records, network_preservation=network_rows,
                restored_max_abs=restored_error, n_fit=len(fit_frame), n_selection=len(select_frame), n_validation=int(val.sum()))


def execute(config_path, run_id):
    root = Path(PROJECT_ROOT)
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = root/config_path
    config = load_config(config_path)
    if Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('run-id must be one folder name')
    output = root/'pipeline/output/interpretability'/run_id
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(int(config.get('num_threads', 4)))
    manifest = dict(status='running', run_id=run_id, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        python=sys.executable, versions=versions(), config=config, inputs={}, models=[],
        source_hashes={str(p.relative_to(root)):sha256(p) for p in (root/'pipeline/src').rglob('*.py')})
    write_json(output/'manifest.json', manifest)
    try:
        reference = ModelAdapter(root, config.get('reference_variant', 'w1_ft_235UALL_power'))
        frame, _, csv = read_dataset(root, 'target', reference.scalers)
        train, val = validate_split(reference.pdata, len(frame), 3096)
        frame = label_split(frame, train, val)
        manifest['inputs'][str(csv.relative_to(root))] = sha256(csv)
        fit, select = calibration_split(frame, **config.get('calibration', {}))
        fit.to_csv(output/'calibration_fit.csv', index=False)
        select.to_csv(output/'calibration_selection.csv', index=False)
        del reference
        selected = model_ids(config['models'])
        for index, model_id in enumerate(selected, 1):
            print(f'[{index}/{len(selected)}] Native symbolic fit {model_id}', flush=True)
            adapter = ModelAdapter(root, model_id)
            if adapter.stage in ('finetuned', 'scratch'):
                training, validation = validate_split(adapter.pdata, len(frame), 3096)
                if not np.array_equal(train, training) or not np.array_equal(val, validation):
                    raise ValueError('Native study currently requires the full fixed target split')
                adapter.training_groups = set(frame.iloc[training].group_id)
            for path in (adapter.checkpoint_path, adapter.preprocessed_path):
                manifest['inputs'][str(path.relative_to(root))] = sha256(path)
            result = analyze_model(adapter, frame, fit, select, output/model_id, config.get('symbolic', {}))
            manifest['models'].append(result)
            write_json(output/'manifest.json', manifest)
            del adapter
            gc.collect()
        for path, digest in manifest['inputs'].items():
            if sha256(root/path) != digest:
                raise RuntimeError(f'Input changed: {path}')
        edges = pd.DataFrame([row for m in manifest['models'] for row in m['edge_fits']])
        preservation = pd.DataFrame([row for m in manifest['models'] for row in m['network_preservation']])
        edges.to_csv(output/'edge_fits.csv', index=False)
        preservation.to_csv(output/'network_preservation.csv', index=False)
        from .report import markdown_table
        report = ['# 原网络局部边函数符号回归', '',
            '拟合与公式选择均只使用目标训练行，按核素分组拆开；最终检查使用原 619 行 JENDL 验证集。每种输入选择一个训练激活归因最高的第一层边。', '',
            '此处给出的是原网络局部边的近似解析式，剩余网络仍是原 KAN。delta_np 是已有奇偶先验；正弦或高斯形状本身不证明奇偶/壳机制。', '',
            markdown_table(edges, ['model_id','feature','kind','complexity','selection_nrmse','validation_nrmse','validation_r2']), '',
            '## 符号替换后的网络保真度', '',
            markdown_table(preservation, ['model_id','scenario','physical_yield_nrmse','validation_replacement_rmse','delta_clipped_fraction','preservation_screen_passed']), '',
            '筛选阈值是工程保真标准，不是物理效应判定标准。所有公式与失败者保存在 formulas.json；精确恢复检查、物理指标变化及覆盖也随运行保存。', '',
            '后续需要结合物理观测量的符号分解、原网络匹配干预，以及 scratch/transfer 配对结果，才能逐级检验相关物理结构。']
        (output/'report.md').write_text('\n'.join(report), encoding='utf-8')
        manifest.update(status='complete', completed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        write_json(output/'manifest.json', manifest)
        print(f'Complete: {output / "report.md"}', flush=True)
        return output
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        write_json(output/'manifest.json', manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pipeline/configs/interpretability/w_symbolic.yaml')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    execute(args.config, args.run_id)


if __name__ == '__main__':
    main()
