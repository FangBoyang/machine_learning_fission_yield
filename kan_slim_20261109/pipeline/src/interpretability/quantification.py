"""Physical error scores, common-support comparisons and intervention contrasts.

Every score is reduced from identifiable residual units. Pairing intersects
finite units before reducing either model, so losing D3 windows cannot itself
produce a better score. Seed intervals describe seed variability only.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


SCOPE = ['dataset', 'source', 'split_id', 'support_scope', 'split',
         'prediction_column', 'metric']
IDENTITY = ['model_id', 'family', 'seed', 'stage', 'arm', 'jendl_fraction']
DEFAULT_REGIONS = [dict(name='Z50', axis='Z', center=50, half_width=2),
                   dict(name='N82', axis='N', center=82, half_width=2)]


def _groups(frame, keys):
    for values, part in frame.groupby(keys, dropna=False, sort=True):
        yield dict(zip(keys, values if isinstance(values, tuple) else (values,))), part


def _unit_id(frame, columns):
    return frame[columns].apply(lambda row: '|'.join(
        f'{v:.12g}' if isinstance(v, (float, np.floating)) else str(v)
        for v in row), axis=1)


def measurement_units(frame, tables, options=None):
    """Extract residuals without filling missing/invalid physical observations.

    Row yield/shell scores weight recorded rows; aggregate scores weight observed
    coordinates, D3 windows, or energy intervals equally across their scope.
    Both all_rows (descriptive) and by_split views remain separate.
    """
    options = dict(options or {})
    column = options.get('prediction_column', 'Yield_post')
    parts = []

    def append(table, metric, ref, pred, ids, valid=None):
        if table.empty:
            return
        out = table[['dataset', 'source', 'split_id', 'support_scope', 'split']].copy()
        out['prediction_column'], out['metric'] = column, metric
        out['unit_id'] = _unit_id(table, ids)
        out['reference'] = table[ref].to_numpy(float)
        out['prediction'] = table[pred].to_numpy(float)
        out['valid'] = np.isfinite(out.reference) & np.isfinite(out.prediction)
        if valid is not None:
            out['valid'] &= np.asarray(valid, bool)
        out['error'] = (out.prediction - out.reference).where(out.valid)
        parts.append(out)

    scoped = frame.assign(support_scope='by_split')
    if options.get('include_all_rows', True):
        scoped = pd.concat([scoped, frame.assign(support_scope='all_rows', split='all_rows')], ignore_index=True)
    include_invalid = options.get('include_flagged_invalid', column == 'Yield_post')
    valid = np.ones(len(scoped), bool) if include_invalid else ~scoped.invalid.to_numpy(bool)
    append(scoped, 'yield_rmse', 'Yield_ref', column, ['row_id'], valid)
    for region in options.get('shell_regions', DEFAULT_REGIONS):
        distance = abs(scoped[region['axis']] - float(region['center']))
        width, gap = float(region.get('half_width', 2)), float(region.get('control_gap', 1))
        masks = [('candidate', distance <= width),
                 ('adjacent', (distance > width + gap) & (distance <= width + gap + float(region.get('control_width', 2))))]
        for role, mask in masks:
            append(scoped.loc[mask], f'shell_{region["name"]}_{role}_rmse',
                   'Yield_ref', column, ['row_id'], valid[np.asarray(mask)])
    specs = [('charge_yields', 'charge_yield_rmse', 'Yield_ref', 'Yield_pred', ['E', 'Z']),
             ('mass_yields', 'mass_yield_rmse', 'Yield_ref', 'Yield_pred', ['E', 'A']),
             ('log_d3', 'D3_rmse', 'D3_ref', 'D3_pred', ['E', 'Z_start']),
             ('energy_deltas', 'energy_delta_rmse', 'delta_Yield_ref', 'delta_Yield_pred', ['Z', 'A', 'E_low', 'E_high'])]
    for name, metric, ref, pred, ids in specs:
        table = tables[name]
        if not table.empty:
            append(table, metric, ref, pred, ids, table.status.eq('ok'))
    for axis in ('Z', 'N'):
        table = tables['odd_even']
        if not table.empty:
            table = table.loc[table.axis == axis]
            append(table, f'odd_even_{axis}_mae', 'asymmetry_ref', 'asymmetry_pred', ['E'], table.status.eq('ok'))
    result = pd.concat(parts, ignore_index=True)
    if result.duplicated(SCOPE + ['unit_id']).any():
        raise ValueError('Duplicate quantification unit within one model/scenario')
    return result


def _score(errors, metric):
    errors = np.asarray(errors, float)
    return float(np.mean(abs(errors))) if metric.endswith('_mae') else float(np.sqrt(np.mean(errors**2)))


def _support_hash(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()[:16]


def score_units(units, identity):
    rows = []
    for meta, part in _groups(units, SCOPE):
        valid = part.loc[part.valid]
        rows.append(dict(**{k: identity[k] for k in IDENTITY}, **meta,
            value=_score(valid.error, meta['metric']) if len(valid) else np.nan,
            n_units=len(part), n_valid=len(valid), coverage=len(valid)/len(part),
            valid_support_hash=_support_hash(valid.unit_id),
            status='ok' if len(valid) == len(part) else 'partial_support' if len(valid) else 'no_valid_units'))
    return pd.DataFrame(rows)


def model_pairs(models):
    """Produce explicit pairs; ambiguous same-arm experiments must be separated."""
    pairs = []
    for right in models:
        if right['stage'] != 'finetuned':
            continue
        same = [m for m in models if m['family'] == right['family'] and m['seed'] == right['seed']]
        for stage, label in [('pretrained', 'adaptation'), ('scratch', 'transfer_vs_scratch')]:
            candidates = [m for m in same if m['stage'] == stage and
                          (stage == 'pretrained' or m['jendl_fraction'] == right['jendl_fraction'])]
            if len(candidates) > 1:
                raise ValueError(f'Ambiguous {label} baseline for {right["model_id"]}')
            if candidates:
                pairs.append(dict(left=candidates[0], right=right, comparison=label))
    return pairs


def compare_units(left, right):
    joined = left.merge(right, on=SCOPE + ['unit_id'], how='outer', suffixes=('_left', '_right'), validate='one_to_one')
    rows = []
    for meta, part in _groups(joined, SCOPE):
        valid = part.valid_left.eq(True) & part.valid_right.eq(True)
        common = part.loc[valid]
        if len(common) and not np.allclose(common.reference_left, common.reference_right, rtol=1e-7, atol=1e-12):
            raise ValueError(f'References disagree on paired units: {meta}')
        a = _score(common.error_left, meta['metric']) if len(common) else np.nan
        b = _score(common.error_right, meta['metric']) if len(common) else np.nan
        rows.append(dict(**meta, left_value=a, right_value=b, delta_right_minus_left=b-a,
            n_units_union=len(part), n_left_valid=int(part.valid_left.eq(True).sum()),
            n_right_valid=int(part.valid_right.eq(True).sum()), n_common=len(common),
            common_fraction=len(common)/len(part), common_support_hash=_support_hash(common.unit_id)))
    return pd.DataFrame(rows)


def paired_scores(pairs, unit_store):
    rows = []
    for pair in pairs:
        a, b = pair['left'], pair['right']
        table = compare_units(unit_store[a['model_id']], unit_store[b['model_id']])
        table = table.assign(left_model=a['model_id'], right_model=b['model_id'],
            family=b['family'], seed=b['seed'], arm=b['arm'], jendl_fraction=b['jendl_fraction'],
            comparison=pair['comparison'])
        rows.append(table)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def seed_summary(scores, paired=False, bootstrap_samples=2000, seed=42):
    """Equal-weight seed summary; no observation-independence or calibrated CI claim."""
    if scores.empty:
        return pd.DataFrame()
    if int(bootstrap_samples) < 1:
        raise ValueError('bootstrap_samples must be positive')
    keys = ['family', 'arm', 'jendl_fraction'] + SCOPE
    keys += ['comparison'] if paired else ['stage']
    value = 'delta_right_minus_left' if paired else 'value'
    rows, rng = [], np.random.default_rng(seed)
    for meta, part in _groups(scores, keys):
        if part.seed.duplicated().any():
            raise ValueError(f'Multiple models per seed in a summary: {meta}')
        valid = part.loc[np.isfinite(part[value])]
        values = valid[value].to_numpy(float)
        n = len(values)
        lo = hi = np.nan
        if paired and n >= 2:
            means = rng.choice(values, size=(int(bootstrap_samples), n), replace=True).mean(axis=1)
            lo, hi = np.quantile(means, [.025, .975])
        support = 'common_support_hash' if paired else 'valid_support_hash'
        rows.append(dict(**meta, n_seeds_total=len(part), n_seeds_valid=n,
            mean=float(values.mean()) if n else np.nan, seed_sd=float(values.std(ddof=1)) if n > 1 else np.nan,
            minimum=float(values.min()) if n else np.nan, maximum=float(values.max()) if n else np.nan,
            bootstrap_seed_mean_low=lo, bootstrap_seed_mean_high=hi,
            support_identical_across_seeds=valid[support].nunique() == 1 if n else False,
            interval_interpretation='exploratory seed variability only; not data uncertainty'))
    return pd.DataFrame(rows)


def intervention_contrasts(scenarios, plan, identity):
    """Compare candidate and controls on one shared support per dose/metric.

    `scenarios` maps (scenario, dose) to measurement units. Repeated draws of the
    same control edge count once within each control kind. Small exploratory
    control pools yield descriptive contrasts, never automatic significance.
    """
    effects, contrasts = [], []
    baseline = scenarios[('baseline', 0.0)]
    doses = sorted({dose for _, dose in scenarios if dose > 0})
    for candidate, group in plan.groupby('candidate', sort=True):
        unique = group.drop_duplicates(['kind', 'edge_id'])
        for dose in doses:
            members = [('baseline', baseline)] + [(row.scenario, scenarios[(row.scenario, dose)]) for row in unique.itertuples()]
            combined = None
            for index, (_, units) in enumerate(members):
                part = units[SCOPE + ['unit_id', 'reference', 'error', 'valid']].rename(
                    columns={k: f'{k}_{index}' for k in ('reference', 'error', 'valid')})
                combined = part if combined is None else combined.merge(part, on=SCOPE + ['unit_id'], how='outer', validate='one_to_one')
            for meta, part in _groups(combined, SCOPE):
                valid = np.logical_and.reduce([part[f'valid_{i}'].eq(True).to_numpy() for i in range(len(members))])
                common = part.loc[valid]
                for i in range(1, len(members)):
                    if len(common) and not np.allclose(common.reference_0, common[f'reference_{i}'], rtol=1e-7, atol=1e-12):
                        raise ValueError('Intervention references differ on common support')
                values = {name: _score(common[f'error_{i}'], meta['metric']) if len(common) else np.nan
                          for i, (name, _) in enumerate(members)}
                base = values['baseline']
                shared = dict(**{k: identity[k] for k in IDENTITY}, **meta, candidate=candidate, dose=dose,
                    n_units_union=len(part), n_common=len(common), common_fraction=len(common)/len(part),
                    common_support_hash=_support_hash(common.unit_id), baseline_value=base)
                for row in unique.itertuples():
                    effects.append(dict(**shared, scenario=row.scenario, kind=row.kind, edge_id=row.edge_id,
                        value=values[row.scenario], delta_from_baseline=values[row.scenario]-base))
                candidate_row = unique.loc[unique.kind == 'candidate'].iloc[0]
                candidate_delta = values[candidate_row.scenario]-base
                for kind in ('random_same_layer', 'nearest_attribution'):
                    control = unique.loc[unique.kind == kind]
                    deltas = np.array([values[s]-base for s in control.scenario])
                    finite = deltas[np.isfinite(deltas)]
                    mean = float(finite.mean()) if len(finite) else np.nan
                    contrasts.append(dict(**shared, control_kind=kind, candidate_delta=candidate_delta,
                        n_control_draws=int((group.kind == kind).sum()), n_unique_controls=len(control),
                        n_valid_controls=len(finite), control_delta_mean=mean,
                        control_delta_min=float(finite.min()) if len(finite) else np.nan,
                        control_delta_max=float(finite.max()) if len(finite) else np.nan,
                        candidate_minus_control_mean=candidate_delta-mean,
                        interpretation='descriptive physical error contrast; not mechanism proof'))
    return pd.DataFrame(effects), pd.DataFrame(contrasts)
