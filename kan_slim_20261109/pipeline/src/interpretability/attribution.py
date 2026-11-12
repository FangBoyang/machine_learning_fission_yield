"""Fixed-probe KAN diagnostics in normalized network-output space.

The native pykan attribution is a heuristic based on propagated activation
variation, not a physical-yield derivative or evidence of physical causation.
The cached ``spline_postacts`` name is misleading: pykan 0.2.8 includes the
masked spline + base + symbolic branches, before the next affine transform.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


_CACHE_NAMES = (
    'cache_data', 'acts', 'acts_premult', 'spline_preacts', 'spline_postsplines',
    'spline_postacts', 'acts_scale', 'acts_scale_spline', 'subnode_actscale',
    'edge_actscale', 'node_scores', 'edge_scores', 'subnode_scores',
    'node_scores_all', 'edge_scores_all', 'subnode_scores_all',
)


def linear_cka(X, Y):
    """Centered linear CKA; rows must be the same physical samples in order.

    Feature-space computation avoids an N-by-N Gram matrix. Constant or
    numerically degenerate representations return NaN instead of a false 0.
    """
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y) or len(X) < 2:
        raise ValueError('CKA requires 2D arrays with >=2 identically ordered rows')
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError('CKA does not accept nonfinite representations')
    X, Y = X - X.mean(axis=0), Y - Y.mean(axis=0)
    nx, ny = np.linalg.norm(X), np.linalg.norm(Y)
    if nx == 0 or ny == 0:
        return float('nan')
    X, Y = X / nx, Y / ny
    numerator = np.sum((X.T @ Y) ** 2)
    denominator = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    if denominator <= np.finfo(float).tiny:
        return float('nan')
    return float(np.clip(numerator / denominator, 0, 1))


@contextmanager
def _temporary_capture(model):
    absent = object()
    saved = {name: getattr(model, name, absent) for name in _CACHE_NAMES}
    save_act, training = model.save_act, model.training
    try:
        model.eval()
        model.save_act = True
        yield
    finally:
        model.save_act = save_act
        model.train(training)
        for name, value in saved.items():
            if value is absent:
                if hasattr(model, name):
                    delattr(model, name)
            else:
                setattr(model, name, value)


def _array(tensor):
    return tensor.detach().cpu().numpy().copy()


def _probe_metadata(metadata, n):
    frame = pd.DataFrame(metadata).reset_index(drop=True).copy()
    if len(frame) != n:
        raise ValueError('Probe metadata must have exactly one row per input')
    if 'probe_row' not in frame:
        frame.insert(0, 'probe_row', np.arange(n))
    if frame['probe_row'].duplicated().any():
        raise ValueError('probe_row must identify probe rows uniquely')
    if {'Z', 'A'} <= set(frame):
        z, a = np.rint(frame['Z']).astype(int), np.rint(frame['A']).astype(int)
        frame['parity'] = [('e' if zi % 2 == 0 else 'o') + ('e' if ni % 2 == 0 else 'o')
                           for zi, ni in zip(z, a-z)]
        # Descriptive coverage strata, not a definition of a shell region.
        if 'mass_region' not in frame:
            frame['mass_region'] = pd.cut(a, [-np.inf, 109, 140, np.inf],
                                          labels=['A<110', '110<=A<=140', 'A>140']).astype(str)
    return frame


def analyze_structure(adapter, X, metadata, out_dir, options=None):
    """Save node/edge summaries, fixed-probe activations and native attribution.

    ``X`` is the encoded version of ``metadata`` in exactly the same order.
    ``options`` supports rtol/atol and stratify (metadata column names).
    Uses one full-probe forward so native attribution's standard deviations
    reflect the full probe, never the last minibatch. The caller bounds probe
    size. Model flags/caches are restored; weights and checkpoint files are not
    modified. Returns a JSON-serializable summary with output paths.
    """
    options = options or {}
    X = np.asarray(X)
    if X.ndim != 2 or len(X) < 2 or X.shape[1] != len(adapter.features):
        raise ValueError('Structure analysis needs >=2 rows and matching features')
    if not np.isfinite(X).all():
        raise ValueError('Nonfinite probe inputs')
    metadata = _probe_metadata(metadata, len(X))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = adapter.model
    required = ('save_act', 'attribute', 'act_fun', 'symbolic_fun')
    if any(not hasattr(model, name) for name in required):
        raise TypeError('Structure analysis requires pykan activation/attribution APIs')
    x = torch.as_tensor(X, dtype=adapter.dtype, device=adapter.device)
    with _temporary_capture(model), torch.no_grad():
        model.save_act = False
        before = _array(model(x))
        model.save_act = True
        captured = _array(model(x))
        rtol, atol = float(options.get('rtol', 1e-5)), float(options.get('atol', 1e-6))
        if not np.allclose(before, captured, rtol=rtol, atol=atol, equal_nan=False):
            raise RuntimeError('Enabling activation capture changed predictions')
        if len(model.spline_postacts) != len(model.act_fun):
            raise RuntimeError('Incomplete pykan edge activation capture')
        # Explicit output scores avoid pykan constructing a float32 eye for a
        # float64 checkpoint. Ones gives its default identity output scoring.
        model.attribute(plot=False, out_score=torch.ones(captured.shape[1],
                        dtype=adapter.dtype, device=adapter.device))
        acts = [_array(t) for t in model.acts]
        edge_acts = [_array(t) for t in model.spline_postacts]
        edge_scores = [_array(t) for t in model.edge_scores]
        node_scores = [_array(t) for t in model.node_scores]
        numeric_masks = [_array(layer.mask) for layer in model.act_fun]
        symbolic_masks = [_array(layer.mask) for layer in model.symbolic_fun]
        symbolic_enabled = bool(model.symbolic_enabled)
        # Verify cached edges really equal all contributing branches in this
        # installed version; this catches an incompatible cache convention.
        max_branch_error = 0.0
        for layer, edges in enumerate(edge_acts):
            layer_input = torch.as_tensor(acts[layer], dtype=adapter.dtype, device=adapter.device)
            numeric = model.act_fun[layer](layer_input)[2]
            combined = numeric
            if symbolic_enabled:
                combined = combined + model.symbolic_fun[layer](layer_input)[1]
            expected = _array(combined)
            if expected.shape != edges.shape or not np.allclose(expected, edges, rtol=rtol, atol=atol):
                raise RuntimeError(f'Layer {layer}: cache does not contain full edge functions')
            max_branch_error = max(max_branch_error, float(np.max(np.abs(expected-edges))))

    edge_rows, node_rows, stratum_rows = [], [], []
    for layer, values in enumerate(edge_acts):
        if values.ndim != 3 or values.shape[1:] != edge_scores[layer].shape:
            raise RuntimeError('Unexpected pykan edge orientation; expected [row,out,in]')
        for output in range(values.shape[1]):
            for input_ in range(values.shape[2]):
                value = values[:, output, input_]
                numeric = float(numeric_masks[layer][input_, output])
                symbolic = float(symbolic_masks[layer][output, input_])
                edge_rows.append(dict(layer=layer, input=input_, output=output,
                    edge_id=f'L{layer}:I{input_}:O{output}',
                    feature=adapter.features[input_] if layer == 0 else '',
                    attribution=float(edge_scores[layer][output, input_]),
                    mean=float(value.mean()), mean_abs=float(np.abs(value).mean()),
                    std=float(value.std(ddof=1)), min=float(value.min()), max=float(value.max()),
                    numeric_mask=numeric, symbolic_mask=symbolic,
                    active=bool(numeric != 0 or (symbolic_enabled and symbolic != 0))))
    for layer, values in enumerate(acts):
        for node in range(values.shape[1]):
            value = values[:, node]
            node_rows.append(dict(layer=layer, node=node,
                feature=adapter.features[node] if layer == 0 else '',
                attribution=float(node_scores[layer][node]), mean=float(value.mean()),
                mean_abs=float(np.abs(value).mean()), std=float(value.std(ddof=1)),
                min=float(value.min()), max=float(value.max())))
    stratify = options.get('stratify', ['source', 'split', 'E', 'parity', 'mass_region'])
    for column in stratify:
        if column not in metadata:
            continue
        for key, rows in metadata.groupby(column, dropna=False, observed=True).groups.items():
            indices = np.asarray(list(rows), dtype=int)
            for layer, values in enumerate(edge_acts):
                subset = values[indices]
                mean_abs = np.mean(np.abs(subset), axis=0)
                std = np.std(subset, axis=0, ddof=1) if len(indices) > 1 else np.full(values.shape[1:], np.nan)
                for output in range(values.shape[1]):
                    for input_ in range(values.shape[2]):
                        stratum_rows.append(dict(stratum=column, value=str(key), n=len(indices),
                            layer=layer, input=input_, output=output,
                            mean_abs=float(mean_abs[output, input_]), std=float(std[output, input_])))

    paths = {name: str(out_dir / filename) for name, filename in (
        ('edges', 'edges.csv'), ('nodes', 'nodes.csv'), ('edge_strata', 'edge_strata.csv'),
        ('activations', 'activations.npz'), ('probe', 'probe.csv'), ('summary', 'structure_summary.json'))}
    pd.DataFrame(edge_rows).to_csv(paths['edges'], index=False)
    pd.DataFrame(node_rows).to_csv(paths['nodes'], index=False)
    pd.DataFrame(stratum_rows).to_csv(paths['edge_strata'], index=False)
    metadata.to_csv(paths['probe'], index=False)
    arrays = {'X': X, 'pred_norm': captured, 'probe_row': metadata['probe_row'].to_numpy()}
    arrays.update({f'layer_{i}': value for i, value in enumerate(acts)})
    arrays.update({f'edge_layer_{i}': value for i, value in enumerate(edge_acts)})
    np.savez_compressed(paths['activations'], **arrays)
    summary = dict(model_id=getattr(adapter, 'model_id', 'unknown'), probe_rows=len(X),
        features=list(adapter.features), layer_widths=[a.shape[1] for a in acts],
        edges=len(edge_rows), active_edges=sum(r['active'] for r in edge_rows),
        capture_max_abs_error=float(np.max(np.abs(before-captured))),
        branch_capture_max_abs_error=max_branch_error,
        symbolic_enabled=symbolic_enabled, paths=paths,
        attribution_method='pykan.attribute; activation-variation propagation',
        attribution_space='normalized network output; not physical-yield attribution',
        edge_activation='masked spline + base + enabled symbolic, before node/subnode affine',
        parity_order='Z parity then N=A-Z parity',
        strata_method='activation mean absolute value and sample standard deviation, not attribution',
        interpretation='Exploratory candidates; importance does not establish physical mechanism.')
    Path(paths['summary']).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary
