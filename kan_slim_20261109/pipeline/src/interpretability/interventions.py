"""Reversible full-edge attenuation with deterministic matched controls."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .attribution import _probe_metadata


@contextmanager
def masked_edges(model, edges, dose=1.0):
    """Attenuate both numeric [in,out] and symbolic [out,in] masks.

    ``dose=1`` removes the full edge; ``dose=.5`` halves both branches.
    Restore exact mask tensors even if prediction raises. Affine node biases
    remain unchanged because they are not properties of individual edges.
    """
    dose = float(dose)
    if not np.isfinite(dose) or not 0 <= dose <= 1:
        raise ValueError('dose must be in [0,1]')
    parsed = []
    for edge in edges:
        if isinstance(edge, dict):
            parsed.append((int(edge['layer']), int(edge['input']), int(edge['output'])))
        else:
            parsed.append(tuple(int(v) for v in edge))
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError('At least one distinct (layer,input,output) edge is required')
    originals = {}
    try:
        with torch.no_grad():
            for layer, input_, output in parsed:
                if layer < 0 or input_ < 0 or output < 0:
                    raise ValueError('Edge indices must be nonnegative')
                numeric = model.act_fun[layer].mask
                symbolic = model.symbolic_fun[layer].mask
                # Check both orientations before mutating either branch.
                numeric[input_, output]
                symbolic[output, input_]
                if layer not in originals:
                    originals[layer] = (numeric.detach().clone(), symbolic.detach().clone())
                numeric[input_, output] *= 1.0-dose
                symbolic[output, input_] *= 1.0-dose
        yield
    finally:
        with torch.no_grad():
            for layer, (numeric, symbolic) in originals.items():
                model.act_fun[layer].mask.copy_(numeric)
                model.symbolic_fun[layer].mask.copy_(symbolic)


def make_intervention_plan(edge_table, top_k=2, repeats=3, seed=42, candidate_edges=None):
    """Singleton candidates with same-layer random and nearest-score controls.

    Candidates and controls have the same edge count (one). Candidate selection
    is exploratory unless explicit ``candidate_edges`` were predeclared.
    Controls never reuse a candidate. Nearest-score controls are taken in order
    of absolute attribution distance, cycling only when the pool is too small.
    """
    edges = pd.read_csv(edge_table) if isinstance(edge_table, (str, Path)) else edge_table.copy()
    required = {'layer', 'input', 'output', 'attribution', 'active'}
    if not required <= set(edges):
        raise ValueError(f'Missing edge columns: {sorted(required-set(edges))}')
    if int(top_k) < 1 or int(repeats) < 1:
        raise ValueError('top_k and repeats must be positive')
    if edges[['layer', 'input', 'output']].duplicated().any():
        raise ValueError('Edge table has duplicate edge coordinates')
    active = edges['active'].map(lambda value: str(value).lower() in ('true', '1'))
    edges = edges.loc[active & np.isfinite(edges['attribution'])].copy()
    edges['edge_id'] = [f'L{int(r.layer)}:I{int(r.input)}:O{int(r.output)}' for r in edges.itertuples()]
    edges = edges.sort_values(['attribution', 'layer', 'input', 'output'], ascending=[False, True, True, True])
    if candidate_edges is None:
        candidates = edges.head(int(top_k))
    else:
        wanted = [f'L{int(e[0])}:I{int(e[1])}:O{int(e[2])}' for e in candidate_edges]
        candidates = edges.loc[edges['edge_id'].isin(wanted)]
        if len(candidates) != len(set(wanted)):
            raise ValueError('An explicit candidate is inactive, missing, or nonfinite')
    if candidates.empty:
        raise ValueError('No active candidate edges')
    rng, rows = np.random.default_rng(int(seed)), []
    candidate_ids = set(candidates['edge_id'])
    for candidate in candidates.to_dict('records'):
        cid = candidate['edge_id']
        pool = edges.loc[(edges['layer'] == candidate['layer']) & ~edges['edge_id'].isin(candidate_ids)].copy()
        if pool.empty:
            raise ValueError(f'No same-layer control available for {cid}; reduce top_k')
        pool['distance'] = np.abs(pool['attribution']-candidate['attribution'])
        nearest = pool.sort_values(['distance', 'input', 'output']).reset_index(drop=True)
        selected = [('candidate', 0, candidate)]
        for repeat in range(int(repeats)):
            selected.append(('random_same_layer', repeat, pool.iloc[int(rng.integers(len(pool)))].to_dict()))
            selected.append(('nearest_attribution', repeat, nearest.iloc[repeat % len(nearest)].to_dict()))
        for kind, repeat, chosen in selected:
            rows.append(dict(scenario=f'{cid}__{kind}__{repeat}', candidate=cid, kind=kind,
                repeat=repeat, layer=int(chosen['layer']), input=int(chosen['input']),
                output=int(chosen['output']), edge_id=chosen['edge_id'],
                attribution=float(chosen['attribution']),
                candidate_attribution=float(candidate['attribution']),
                attribution_distance=float(abs(chosen['attribution']-candidate['attribution'])),
                control_pool_size=len(pool), seed=int(seed)))
    return pd.DataFrame(rows)


def run_interventions(adapter, X, metadata, edge_table, out_dir, options=None):
    """Save every altered prediction and verify exact masks/output restoration.

    Returns ``summary``, ``predictions``, ``effects``, and ``plan``. The caller
    can run the usual physical observables on ``predictions`` grouped by
    scenario/dose; selection by overall attribution alone is not a test of
    parity or shell specificity. Options: top_k, repeats, seed, doses,
    candidate_edges, batch_size, rtol, atol.
    """
    options = options or {}
    X = np.asarray(X)
    metadata = _probe_metadata(metadata, len(X))
    reserved = {'scenario', 'candidate', 'kind', 'repeat', 'dose'}
    if reserved & set(metadata):
        raise ValueError('Probe metadata contains reserved intervention columns')
    plan = make_intervention_plan(edge_table, options.get('top_k', 2),
        options.get('repeats', 3), options.get('seed', 42), options.get('candidate_edges'))
    doses = [float(v) for v in options.get('doses', [0.5, 1.0])]
    if not doses or len(set(doses)) != len(doses) or any(not np.isfinite(v) or v <= 0 or v > 1 for v in doses):
        raise ValueError('doses must be distinct values in (0,1]')
    model = adapter.model
    saved_masks = [(layer.mask.detach().clone(), model.symbolic_fun[i].mask.detach().clone())
                   for i, layer in enumerate(model.act_fun)]
    saved_flag, saved_training = model.save_act, model.training
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_size = int(options.get('batch_size', 256))
    tables, effects = [], []
    try:
        model.save_act = False
        model.eval()
        baseline = adapter.predict(X, batch_size=batch_size).reset_index(drop=True)
        baseline_table = pd.concat([metadata, baseline], axis=1)
        baseline_table = baseline_table.assign(scenario='baseline', candidate='', kind='baseline', repeat=0, dose=0.0)
        tables.append(baseline_table)
        for row in plan.to_dict('records'):
            edge = (row['layer'], row['input'], row['output'])
            for dose in doses:
                with masked_edges(model, [edge], dose):
                    prediction = adapter.predict(X, batch_size=batch_size).reset_index(drop=True)
                table = pd.concat([metadata, prediction], axis=1)
                for field in ('scenario', 'candidate', 'kind', 'repeat'):
                    table[field] = row[field]
                table['dose'] = dose
                for column in ('pred_norm', 'target_inverse', 'Yield_physical', 'Yield_post'):
                    table[f'baseline_{column}'] = baseline[column].to_numpy()
                    table[f'delta_{column}'] = prediction[column].to_numpy() - baseline[column].to_numpy()
                tables.append(table)
                norm_delta = table['delta_pred_norm'].to_numpy()
                yield_delta = table['delta_Yield_post'].to_numpy()
                finite = np.isfinite(yield_delta)
                effects.append(dict(**row, dose=dose, n=len(X),
                    rms_output_change=float(np.sqrt(np.mean(norm_delta**2))),
                    mean_abs_output_change=float(np.mean(np.abs(norm_delta))),
                    rms_yield_post_change=float(np.sqrt(np.mean(yield_delta[finite]**2))) if finite.any() else np.nan,
                    finite_yield_fraction=float(finite.mean()),
                    invalid_fraction=float(prediction['invalid'].mean()),
                    clipped_fraction=float(prediction['clipped'].mean())))
        for layer, (numeric, symbolic) in enumerate(saved_masks):
            if not torch.equal(model.act_fun[layer].mask, numeric) or not torch.equal(model.symbolic_fun[layer].mask, symbolic):
                raise RuntimeError('Intervention did not restore masks exactly')
        restored = adapter.predict(X, batch_size=batch_size)
        if not np.allclose(restored['pred_norm'], baseline['pred_norm'],
                           rtol=float(options.get('rtol', 1e-5)), atol=float(options.get('atol', 1e-6)), equal_nan=True):
            raise RuntimeError('Intervention did not restore baseline predictions')
        restoration_error = float(np.max(np.abs(restored['pred_norm']-baseline['pred_norm'])))
    finally:
        with torch.no_grad():
            for layer, (numeric, symbolic) in enumerate(saved_masks):
                model.act_fun[layer].mask.copy_(numeric)
                model.symbolic_fun[layer].mask.copy_(symbolic)
        model.save_act = saved_flag
        model.train(saved_training)
    predictions, effect_table = pd.concat(tables, ignore_index=True), pd.DataFrame(effects)
    paths = {name: str(out_dir / filename) for name, filename in (
        ('predictions', 'predictions.csv.gz'), ('effects', 'effects.csv'),
        ('plan', 'plan.csv'), ('summary', 'intervention_summary.json'))}
    predictions.to_csv(paths['predictions'], index=False)
    effect_table.to_csv(paths['effects'], index=False)
    plan.to_csv(paths['plan'], index=False)
    summary = dict(model_id=getattr(adapter, 'model_id', 'unknown'), probe_rows=len(X),
        candidate_count=int((plan['kind'] == 'candidate').sum()), scenarios=len(plan)*len(doses),
        doses=doses, seed=int(options.get('seed', 42)), masks_restored_exactly=True,
        restored_max_abs_error=restoration_error, paths=paths,
        selection='explicit' if options.get('candidate_edges') is not None else 'exploratory largest native attribution',
        intervention='both numeric and symbolic edge masks multiplied by 1-dose; node affines unchanged',
        controls='singleton same-layer random and nearest-attribution edges; candidates excluded',
        interpretation='Output sensitivity under edge attenuation; not physical mechanism specificity.')
    Path(paths['summary']).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return dict(summary=summary, predictions=predictions, effects=effect_table, plan=plan)
