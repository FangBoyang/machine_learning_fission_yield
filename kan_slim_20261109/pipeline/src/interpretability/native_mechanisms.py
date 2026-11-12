"""W native-edge symbolic regression with physics-directed selection and edits.

No output proxy is fitted. Native full edge functions (base+spline+symbolic)
are sampled, fitted, inserted into the original network and restored exactly.
N is used for an N=82 shell diagnostic, never for neutron even/odd analysis.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
import torch

from common import PROJECT_ROOT, load_config
from .audit import sha256, write_json, validate_split
from .attribution import _temporary_capture
from .interventions import masked_edges
from .model_adapter import ModelAdapter
from .runner import model_ids
from .symbolic import (fit_univariate, evaluate, expression, fidelity,
                       physical_input_expression, replace_edges)

TARGETS = ['charge_odd_even', 'shell_Z50', 'shell_N82', 'log_total']
BANDS = {'shell_Z50': ('Z', 50), 'shell_N82': ('N', 82),
         'shifted_Z44': ('Z', 44), 'shifted_Z56': ('Z', 56),
         'shifted_N76': ('N', 76), 'shifted_N88': ('N', 88)}


def edge_name(edge):
    l, i, j = edge
    return f'L{l}_I{i}_O{j}'


def target_affine(adapter):
    values = adapter.scalers[adapter.target_key].inverse_transform(np.array([[0.], [1.]])).ravel()
    return float(values[1]-values[0]), float(values[0])


def physical_torch(adapter, normalized):
    slope, intercept = target_affine(adapter)
    transformed = slope*normalized+intercept
    if adapter.space == 'log':
        y = torch.exp(transformed)
    elif adapter.power == 1:
        y = transformed
    else:
        y = torch.clamp(transformed, min=0)**(1/adapter.power)
    return torch.clamp(y, min=adapter.clip_min)


def objective_tensors(frame, y, include_shifted=False):
    """Dimensionless shape objectives and log observed total, per energy."""
    result = {}
    bands = BANDS if include_shifted else {k: BANDS[k] for k in ['shell_Z50', 'shell_N82']}
    for e in sorted(frame.E.unique()):
        mask = torch.as_tensor(frame.E.to_numpy() == e, device=y.device)
        yy = y[mask]
        g = frame[frame.E == e]
        total = yy.sum()
        parity = torch.as_tensor((-1.)**g.Z.to_numpy(), dtype=y.dtype, device=y.device)
        result[('charge_odd_even', float(e))] = (parity*yy).sum()/total
        result[('log_total', float(e))] = torch.log(total)
        for name, (coord, center) in bands.items():
            distance = np.abs(g[coord].to_numpy()-center)
            inside = torch.as_tensor(distance <= 2, device=y.device)
            local = torch.as_tensor(distance <= 5, device=y.device)
            denominator = yy[local].sum()
            if inside.any() and local.any() and float(denominator.detach()) > 0:
                result[(name, float(e))] = yy[inside].sum()/denominator
    return result


def descriptors(frame, y):
    y = np.asarray(y, float)
    if not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError('Invalid physical predictions')
    tensors = objective_tensors(frame, torch.as_tensor(y, dtype=torch.float64), True)
    rows = [dict(metric=m, E=e, value=float(v)) for (m, e), v in tensors.items()]
    for e, g in frame.groupby('E'):
        values = y[g.index.to_numpy()]
        rows.extend([dict(metric='total_yield', E=float(e), value=float(values.sum())),
                     dict(metric='total_over_reference', E=float(e), value=float(values.sum()/g.Yield_ref.sum()))])
    return pd.DataFrame(rows)


def capture(adapter, frame):
    with _temporary_capture(adapter.model), torch.no_grad():
        y = adapter.model(torch.as_tensor(adapter.encode(frame), dtype=adapter.dtype, device=adapter.device))
        acts = [x.detach().cpu().numpy().copy() for x in adapter.model.acts]
        edges = [x.detach().cpu().numpy().copy() for x in adapter.model.spline_postacts]
    return acts, edges, y.detach().cpu().numpy().ravel()


def mask_sensitivities(adapter, frame):
    """Derivative of each objective w.r.t. fractional full-edge attenuation."""
    parameters, flags = [], []
    for layer in range(adapter.model.depth):
        for fun in [adapter.model.act_fun[layer], adapter.model.symbolic_fun[layer]]:
            parameters.append(fun.mask)
            flags.append(fun.mask.requires_grad)
            fun.mask.requires_grad_(True)
    rows = []
    try:
        output = adapter.model(torch.as_tensor(adapter.encode(frame), dtype=adapter.dtype, device=adapter.device))[:, 0]
        y = physical_torch(adapter, output)
        for (metric, energy), value in objective_tensors(frame, y).items():
            grad = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
            for layer in range(adapter.model.depth):
                nm, sm = parameters[2*layer:2*layer+2]
                ng, sg = grad[2*layer:2*layer+2]
                derivative = torch.zeros_like(nm)
                if ng is not None:
                    derivative -= ng*nm
                if sg is not None and adapter.model.symbolic_enabled:
                    derivative -= (sg*sm).T
                array = derivative.detach().cpu().numpy()
                active = (nm.detach().cpu().numpy() != 0) | ((sm.detach().cpu().numpy().T != 0) & adapter.model.symbolic_enabled)
                for i, j in np.argwhere(active):
                    rows.append(dict(metric=metric, E=energy, layer=layer, input=int(i), output=int(j),
                                     edge_id=edge_name((layer, i, j)), derivative=float(array[i, j])))
    finally:
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)
    return pd.DataFrame(rows)


def select_edges(sensitivities, edge_acts):
    """One highest sensitivity edge per layer/target; activity-matched controls."""
    subset = sensitivities[(sensitivities.metric != 'charge_odd_even') | (sensitivities.E < 1)]
    scores = subset.groupby(['metric', 'layer', 'input', 'output', 'edge_id']).derivative.agg(
        lambda x: float(np.sqrt(np.mean(x*x)))).rename('sensitivity').reset_index()
    selected = scores.sort_values(['sensitivity', 'edge_id'], ascending=[False, True]).groupby(['metric', 'layer'], sort=True).head(1).copy()
    selected['role'] = 'candidate'
    candidate_edges = set(zip(selected.layer, selected.input, selected.output))
    controls = []
    for row in selected.to_dict('records'):
        layer, i, j = int(row['layer']), int(row['input']), int(row['output'])
        pool = scores[(scores.metric == row['metric']) & (scores.layer == layer)].copy()
        pool = pool[[tuple(v) not in candidate_edges for v in pool[['layer', 'input', 'output']].to_numpy()]]
        scale = max(float(np.std(edge_acts[layer][:, j, i])), 1e-10)
        if pool.empty:
            continue
        pool['activity_distance'] = [abs(np.log(max(float(np.std(edge_acts[layer][:, r.output, r.input])), 1e-10)/scale)) for r in pool.itertuples()]
        control = pool.sort_values(['activity_distance', 'edge_id']).iloc[0].to_dict()
        control.update(role='activity_matched_control', matched_to=row['edge_id'])
        controls.append(control)
    selected['matched_to'] = selected.edge_id
    return scores, pd.concat([selected, pd.DataFrame(controls)], ignore_index=True)


def native_curve(adapter, acts, edge, n=301):
    layer, i, j = edge
    low, high = float(acts[layer][:, i].min()), float(acts[layer][:, i].max())
    if high-low < 1e-10:
        raise ValueError('Constant native edge input')
    grid = np.linspace(low, high, n)
    inputs = np.tile(np.median(acts[layer], axis=0), (n, 1))
    inputs[:, i] = grid
    with torch.no_grad():
        x = torch.as_tensor(inputs, dtype=adapter.dtype, device=adapter.device)
        y = adapter.model.act_fun[layer](x)[2][:, j, i]
        if adapter.model.symbolic_enabled:
            y = y+adapter.model.symbolic_fun[layer](x)[1][:, j, i]
    return grid, y.detach().cpu().numpy()


def parameter_metadata(spec, adapter, edge):
    layer, i, _ = edge
    data = dict(period_native=np.nan, period_physical=np.nan, center_native=np.nan,
                center_physical=np.nan, width_native=np.nan, physical_coordinate='latent')
    if spec['kind'] in ['harmonic', 'harmonic_gaussian']:
        data['period_native'] = 2*np.pi*spec['scale']/spec['parameters'][0]
    if spec['kind'] in ['gaussian', 'tanh', 'lorentzian']:
        data['center_native'] = spec['center']+spec['scale']*spec['parameters'][0]
        data['width_native'] = abs(spec['scale']*spec['parameters'][1])
    if layer == 0:
        coord = adapter.features[i][0]
        scaler = adapter.scalers[f'standard_{coord}']
        inv = scaler.inverse_transform(np.array([[0.], [1.]])).ravel()
        factor, offset = inv[1]-inv[0], inv[0]
        data['physical_coordinate'] = coord
        data['period_physical'] = data['period_native']*abs(factor)
        data['center_physical'] = offset+factor*data['center_native']
    return data


def compare_predictions(frame, baseline, changed):
    y, p = baseline.Yield_post.to_numpy(), changed.Yield_post.to_numpy()
    val = frame.split.eq('val').to_numpy()
    native = fidelity(y[val], p[val])
    ref = frame.Yield_ref.to_numpy()
    base_rmse = np.sqrt(np.mean((y[val]-ref[val])**2))
    new_rmse = np.sqrt(np.mean((p[val]-ref[val])**2))
    before, after = descriptors(frame, y), descriptors(frame, p)
    effect = before.merge(after, on=['metric', 'E'], suffixes=('_before', '_after'), validate='one_to_one')
    effect['delta'] = effect.value_after-effect.value_before
    def maximum(metric):
        return float(effect.loc[effect.metric.eq(metric), 'delta'].abs().max())
    norm = effect[effect.metric.eq('total_yield')]
    total_relative = float(((norm.value_after/norm.value_before)-1).abs().max())
    summary = dict(validation_output_nrmse=native['normalized_rmse'], validation_reference_rmse=float(base_rmse),
                   validation_changed_rmse=float(new_rmse), reference_rmse_relative_change=float(new_rmse/base_rmse-1),
                   maximum_total_relative_change=total_relative, maximum_charge_asymmetry_change=maximum('charge_odd_even'),
                   maximum_shell_Z50_change=maximum('shell_Z50'), maximum_shell_N82_change=maximum('shell_N82'),
                   delta_clipped_fraction=float(changed.loc[val, 'clipped'].mean()-baseline.loc[val, 'clipped'].mean()))
    summary['network_preserved'] = bool(native['normalized_rmse'] <= .05 and new_rmse <= 1.05*base_rmse and
        total_relative <= .02 and maximum('charge_odd_even') <= .01 and maximum('shell_Z50') <= .01 and maximum('shell_N82') <= .01)
    return summary, effect


def components(spec):
    """Components of the learned edge formula, never fitted to an output curve."""
    start = spec['degree']+1
    result = [('constant', [0])]
    if spec['kind'] in ['harmonic', 'harmonic_gaussian']:
        result.append(('harmonic', [start, start+1]))
        if spec['kind'] == 'harmonic_gaussian':
            result.append(('gaussian', [start+2]))
    elif spec['kind'] == 'gaussian_sum':
        result.extend((f'gaussian_{k}', [index]) for k, index in enumerate(range(start, len(spec['coefficients']))))
    elif spec['kind'] in ['gaussian', 'tanh', 'lorentzian']:
        result.append((spec['kind'], [start]))
    elif spec['degree'] >= 2:
        result.append(('polynomial_curvature', list(range(2, start))))
    return result


def module_expression(adapter, edge, specs):
    """Compose three actual input edges with one second-layer edge, as a DAG."""
    l, i, j = edge
    if l != 1 or any(w[1] != 0 for w in adapter.model.width):
        raise ValueError('Module composition currently supports additive second-layer paths')
    incoming = [(0, f, i) for f in range(len(adapter.features))]
    terms = [expression(specs[e], physical_input_expression(adapter, e[1])) for e in incoming]
    ns = float(adapter.model.node_scale[0][i]); nb = float(adapter.model.node_bias[0][i])
    ss = float(adapter.model.subnode_scale[0][i]); sb = float(adapter.model.subnode_bias[0][i])
    h = ns*(ss*sum(terms)+sb)+nb
    z = sp.Symbol(f'h1_{i}')
    return dict(edges=[list(e) for e in incoming+[edge]], hidden_node=f'h1_{i}', hidden_formula=str(h),
                outgoing_edge=edge_name(edge), outgoing_formula=str(expression(specs[edge], z)),
                meaning='Actual composed local path; other paths and downstream KAN remain native')


def carrier_maps(frame, acts, edge):
    """Descriptive mappings of latent input; never call its center a magic number."""
    layer, i, _ = edge
    if layer == 0:
        return []
    records = []
    for e, group in frame.groupby('E'):
        idx = group.index.to_numpy()
        for coord in ['Z', 'A', 'N']:
            train = group.split.eq('train').to_numpy()
            test = ~train
            x = np.column_stack([np.ones(len(group)), group[coord]])
            y = acts[layer][idx, i]
            beta = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
            records.append(dict(E=e, coordinate=coord, offset=beta[0], slope=beta[1],
                                validation_r2=fidelity(y[test], (x@beta)[test])['r2']))
    return records


def analyze(adapter, frame, fit_frame, out, options):
    out.mkdir(exist_ok=False)
    full_x = adapter.encode(frame)
    baseline = adapter.predict(full_x)
    full_acts, full_edges, _ = capture(adapter, frame)
    fit_acts, fit_edges, _ = capture(adapter, fit_frame)
    sensitivity = mask_sensitivities(adapter, fit_frame)
    sensitivity.to_csv(out/'mask_derivatives.csv', index=False)
    scores, selected = select_edges(sensitivity, fit_edges)
    scores.to_csv(out/'edge_sensitivity_scores.csv', index=False)
    selected.to_csv(out/'selected_edges.csv', index=False)
    candidate_set = set(map(tuple, selected[selected.role.eq('candidate')][['layer', 'input', 'output']].to_numpy(dtype=int)))
    edges = set(map(tuple, selected[['layer', 'input', 'output']].to_numpy(dtype=int)))
    # Scan every active first-layer Z edge, including those not selected by attribution.
    for j in range(adapter.model.act_fun[0].mask.shape[1]):
        if adapter.model.act_fun[0].mask[0, j] != 0 or adapter.model.symbolic_fun[0].mask[j, 0] != 0:
            edges.add((0, 0, j))
    modules = [edge for edge in sorted(candidate_set) if edge[0] == 1]
    for _, node, _ in modules:
        edges.update((0, feature, node) for feature in range(len(adapter.features)))
    state = {k: v.detach().clone() for k, v in adapter.model.state_dict().items()}
    val = frame.split.eq('val').to_numpy()
    specs, formulas, fit_rows, replacements, effects, edits, curves, carrier = {}, [], [], [], [], [], [], []
    baselines_by_edge = {}
    for pos, edge in enumerate(sorted(edges), 1):
        l, i, j = edge
        name = edge_name(edge)
        try:
            grid, native = native_curve(adapter, fit_acts, edge, n=int(options.get('grid_points', 301)))
            fitting = np.arange(len(grid)) % 3 != 1
            spec, search = fit_univariate(grid[fitting], native[fitting], grid[~fitting], native[~fitting], **options['regression'])
            specs[edge] = spec
            score = fidelity(full_edges[l][val, j, i], evaluate(spec, full_acts[l][val, i]))
            coordinate = physical_input_expression(adapter, i) if l == 0 else sp.Symbol(f'h{l}_{i}')
            formula = str(expression(spec, coordinate))
            info = dict(edge_id=name, layer=l, input=i, output=j, kind=spec['kind'], complexity=spec['complexity'],
                        selected_candidate=edge in candidate_set, selection_nrmse=spec['selection']['normalized_rmse'],
                        validation_edge_nrmse=score['normalized_rmse'], formula=formula, status='fitted',
                        **parameter_metadata(spec, adapter, edge))
            with replace_edges(adapter.model, {edge: spec}):
                changed = adapter.predict(full_x)
            metrics, delta = compare_predictions(frame, baseline, changed)
            passed = bool(metrics['network_preserved'] and score['normalized_rmse'] <= .1 and spec['selection']['normalized_rmse'] <= .1)
            info['qualified_local_formula'] = passed
            fit_rows.append(info)
            replacements.append(dict(scenario=name, scenario_type='single_edge', qualified_local_formula=passed, **metrics))
            effects.append(delta.assign(scenario=name, scenario_type='single_edge'))
            baselines_by_edge[edge] = changed
            formulas.append(dict(edge=list(edge), selected=spec, all_candidates=search, expression=formula, validation=score))
            curves.append(pd.DataFrame(dict(edge_id=name, x=grid, native=native, symbolic=evaluate(spec, grid), use=np.where(fitting, 'fit', 'select'))))
            carrier.extend(dict(edge_id=name, **r) for r in carrier_maps(frame, full_acts, edge))
            print(f'  edge {pos}/{len(edges)} {name}: {spec["kind"]}, preserve={passed}', flush=True)
            # Component edits are performed only for physics-selected candidates
            # with accepted native-function and network fidelity.
            if passed and edge in candidate_set:
                for component_name, indices in components(spec):
                    removed = copy.deepcopy(spec)
                    for idx in indices:
                        removed['coefficients'][idx] = 0.
                    contribution = evaluate(spec, fit_acts[l][:, i])-evaluate(removed, fit_acts[l][:, i])
                    magnitude = float(np.sqrt(np.mean(contribution**2)))
                    if magnitude < 1e-9:
                        continue
                    variants = [('component_half', .5), ('component_remove', 1.), ('constant_control_plus', 1.), ('constant_control_minus', -1.)]
                    for edit_kind, dose in variants:
                        altered = copy.deepcopy(spec)
                        if edit_kind.startswith('component'):
                            for idx in indices:
                                altered['coefficients'][idx] *= 1-dose
                        else:
                            altered['coefficients'][0] += dose*magnitude
                        with replace_edges(adapter.model, {edge: altered}):
                            edited = adapter.predict(full_x)
                        info_edit, effect = compare_predictions(frame, changed, edited)
                        edit_id = f'{name}__{component_name}__{edit_kind}'
                        edits.append(dict(edit_id=edit_id, edge_id=name, component=component_name, kind=edit_kind,
                                          native_perturbation_rms=magnitude*abs(dose), **info_edit))
                        effects.append(effect.assign(scenario=edit_id, scenario_type='component_edit'))
        except ValueError as error:
            fit_rows.append(dict(edge_id=name, layer=l, input=i, output=j, selected_candidate=edge in candidate_set,
                                 status='fit_failed', error=str(error), qualified_local_formula=False))
            print(f'  edge {name} failed: {error}', flush=True)
    # Direct attenuation of selected candidates and activity-matched controls.
    attenuation = []
    for edge in sorted(set(map(tuple, selected[['layer', 'input', 'output']].to_numpy(dtype=int)))):
        for dose in [.1, .5]:
            with masked_edges(adapter.model, [edge], dose=dose):
                altered = adapter.predict(full_x)
            metrics, effect = compare_predictions(frame, baseline, altered)
            scenario = f'{edge_name(edge)}__attenuate_{dose}'
            attenuation.append(dict(edge_id=edge_name(edge), dose=dose, scenario=scenario, **metrics))
            effects.append(effect.assign(scenario=scenario, scenario_type='native_attenuation'))
    # Explicit composition across two layers, never just independent edge plots.
    module_records = []
    for edge in modules:
        _, node, _ = edge
        needed = [(0, feature, node) for feature in range(len(adapter.features))]+[edge]
        if not all(e in specs for e in needed):
            module_records.append(dict(edge_id=edge_name(edge), status='missing_formula'))
            continue
        with replace_edges(adapter.model, {e: specs[e] for e in needed}):
            changed = adapter.predict(full_x)
        metrics, effect = compare_predictions(frame, baseline, changed)
        all_edge_pass = all(next(r for r in fit_rows if r['edge_id']==edge_name(e))['qualified_local_formula'] for e in needed)
        description = module_expression(adapter, edge, specs)
        module_records.append(dict(edge_id=edge_name(edge), status='evaluated',
                                   qualified_module=bool(all_edge_pass and metrics['network_preserved']), **metrics, **description))
        effects.append(effect.assign(scenario=f'module__{edge_name(edge)}', scenario_type='composed_module'))
    # A union replacement exposes accumulated approximation error.
    accepted = {edge: specs[edge] for edge in specs if next(r for r in fit_rows if r['edge_id']==edge_name(edge))['qualified_local_formula']}
    if accepted:
        with replace_edges(adapter.model, accepted):
            changed = adapter.predict(full_x)
        metrics, effect = compare_predictions(frame, baseline, changed)
        replacements.append(dict(scenario='all_qualified_edges_joint', scenario_type='joint_edges', n_edges=len(accepted), **metrics))
        effects.append(effect.assign(scenario='all_qualified_edges_joint', scenario_type='joint_edges'))
    restored = adapter.predict(full_x)
    restore_error = float(np.max(np.abs(restored.pred_norm-baseline.pred_norm)))
    if restore_error != 0 or any(not torch.equal(v, adapter.model.state_dict()[k]) for k, v in state.items()):
        raise RuntimeError('Model was not restored exactly')
    norm = descriptors(frame, baseline.Yield_post.to_numpy())
    norm.to_csv(out/'baseline_observables.csv', index=False)
    external = descriptors(frame, .9*baseline.Yield_post.to_numpy())
    control = norm.merge(external, on=['metric', 'E'], suffixes=('_native', '_rescaled'))
    control.to_csv(out/'external_uniform_rescaling_control.csv', index=False)
    inverse = physical_torch(adapter, torch.as_tensor(baseline.pred_norm.to_numpy(), dtype=adapter.dtype)).numpy()
    write_json(out/'normalization_contract.json', dict(target_inverse_affine=target_affine(adapter), target_power=adapter.power,
        inverse_expression='Y_post=max(max(a_y*f_theta+b_y,0)^(1/p),clip_min)',
        input_formulas={feature: str(physical_input_expression(adapter, i)) for i, feature in enumerate(adapter.features)},
        mass_conservation_postprocess=adapter.config.get('postprocess', {}).get('mass_conservation', False),
        inverse_max_abs_difference=float(np.max(abs(inverse-baseline.Yield_post))),
        statement='Saved affine/power preprocessing is exact bookkeeping, not a learned conservation law. Observed sums are not complete fission probabilities.'))
    write_json(out/'formulas.json', formulas)
    write_json(out/'composed_modules.json', module_records)
    pd.DataFrame(fit_rows).to_csv(out/'edge_fits.csv', index=False)
    pd.DataFrame(replacements).to_csv(out/'replacement_tests.csv', index=False)
    pd.DataFrame(edits).to_csv(out/'component_edits.csv', index=False)
    pd.DataFrame(attenuation).to_csv(out/'native_attenuations.csv', index=False)
    pd.DataFrame(carrier).to_csv(out/'latent_coordinate_maps.csv', index=False)
    pd.concat(effects, ignore_index=True).to_csv(out/'observable_changes.csv', index=False)
    if curves:
        pd.concat(curves, ignore_index=True).to_csv(out/'native_symbolic_curves.csv', index=False)
    make_edge_figure(out, pd.DataFrame(fit_rows), pd.concat(curves, ignore_index=True))
    return dict(model_id=adapter.model_id, seed=adapter.seed, n_edges=len(edges),
                n_fitted=sum(r['status']=='fitted' for r in fit_rows),
                n_qualified_edges=sum(r['qualified_local_formula'] for r in fit_rows),
                n_modules=len(module_records), n_qualified_modules=sum(r.get('qualified_module', False) for r in module_records),
                n_component_edits=len(edits), restored_max_abs=restore_error)


def make_edge_figure(out, fits, curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen = fits[fits.status.eq('fitted') & fits.selected_candidate].sort_values(['layer', 'selection_nrmse']).head(9)
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), layout='constrained')
    for ax, row in zip(axes.ravel(), chosen.itertuples()):
        g = curves[curves.edge_id.eq(row.edge_id)]
        ax.plot(g.x, g.native, color='#202934', lw=1.6, label='Native full edge')
        ax.plot(g.x, g.symbolic, '--', color='#1374ac', lw=1.3, label=row.kind)
        ax.set_title(f'{row.edge_id}; accepted={row.qualified_local_formula}', fontsize=10)
        ax.set_xlabel('Encoded / latent input')
        ax.set_ylabel('Native edge output')
        ax.legend(fontsize=7)
    for ax in axes.ravel()[len(chosen):]:
        ax.set_visible(False)
    fig.savefig(out/'native_edge_fits.png', dpi=170)
    plt.close(fig)


def execute(config_path, run_id):
    root = Path(PROJECT_ROOT)
    path = root/config_path
    cfg = load_config(path)
    if Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('run-id must be one folder name')
    out = root/'pipeline/output/interpretability'/run_id
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(int(cfg.get('num_threads', 4)))
    manifest = dict(status='running', config=cfg, models=[], inputs={},
                    started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    interpretation='Native edge formulas and actual network replacements; no output-proxy regression',
                    exclusions=['V models', 'neutron odd-even observables'],
                    shell_scope='Z=50 and N=82 are hypothesis bands, not inferred magic centers; shifted bands retained',
                    thresholds=dict(native_edge_selection_nrmse=.1, native_edge_validation_nrmse=.1,
                        validation_output_nrmse=.05, reference_rmse_relative_increase=.05, total_relative_change=.02,
                        charge_and_shell_absolute_change=.01),
                    source_hashes={str(p.relative_to(root)): sha256(p) for p in [Path(__file__), root/'pipeline/src/interpretability/symbolic.py']})
    write_json(out/'manifest.json', manifest)
    try:
        source = root/'pipeline/output/interpretability/quant_20261018_01/predictions/w1_ft_235UALL_power__target.csv'
        raw = pd.read_csv(source)
        frame = raw[raw.source.eq('JENDL')].reset_index(drop=True)
        train = frame[frame.split.eq('train')]
        nuclei = train[['Z', 'A']].drop_duplicates().sort_values(['Z', 'A'])
        rng = np.random.default_rng(7321)
        chosen = rng.permutation(len(nuclei))[:int(.75*len(nuclei))]
        keys = set(map(tuple, nuclei.iloc[chosen].to_numpy()))
        fit = train[[tuple(v) in keys for v in train[['Z', 'A']].to_numpy()]].reset_index(drop=True)
        frame.to_csv(out/'assessment_support.csv', index=False)
        fit.to_csv(out/'edge_selection_support.csv', index=False)
        manifest.update(inputs={str(source.relative_to(root)): sha256(source)}, n_selection_rows=len(fit), n_validation_rows=int(frame.split.eq('val').sum()),
                        selection='Mask-gradient ranking and native input ranges use a grouped 75% subset of JENDL training nuclei only. '
                        '301 native curve points interleaved 2:1 for coefficient fitting and formula selection. '
                        'Final edge/network fidelity uses the saved 619 validation rows; these also served original early stopping.')
        write_json(out/'manifest.json', manifest)
        for model_id in model_ids(cfg['models']):
            print(f'Analyzing {model_id}', flush=True)
            adapter = ModelAdapter(root, model_id)
            if adapter.family != 'w':
                raise ValueError('Only W models are authorized in this study')
            training, validation = validate_split(adapter.pdata, 4127, 3096)
            assert set(validation) == set(frame.loc[frame.split.eq('val'), 'row_id'])
            assert set(fit.row_id).issubset(set(training))
            for p in [adapter.checkpoint_path, adapter.preprocessed_path]:
                manifest['inputs'][str(p.relative_to(root))] = sha256(p)
            result = analyze(adapter, frame, fit, out/model_id, cfg['symbolic'])
            manifest['models'].append(result)
            write_json(out/'manifest.json', manifest)
            print(f'Completed {model_id}: {result}', flush=True)
            del adapter
            gc.collect()
        for p, expected in manifest['inputs'].items():
            assert sha256(root/p) == expected, f'Input changed: {p}'
        manifest.update(status='complete', completed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        pd.DataFrame(manifest['models']).to_csv(out/'model_summary.csv', index=False)
        write_json(out/'manifest.json', manifest)
    except Exception as error:
        manifest.update(status='failed', error=repr(error))
        write_json(out/'manifest.json', manifest)
        raise
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pipeline/configs/interpretability/w_native_mechanisms.yaml')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    print(execute(args.config, args.run_id))


if __name__ == '__main__':
    main()
