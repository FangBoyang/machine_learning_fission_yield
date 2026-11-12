"""Train-selected one-dimensional symbolic regression and reversible KAN edits.

Search a small grammar (polynomials, harmonic, Gaussian, tanh, Lorentzian),
including nonlinear constants fitted only on calibration data. Selection data
choose a complexity/error tradeoff; final assessment data never select a form.
These are local edge formulas, not a claim that a whole KAN is symbolized.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
import sympy as sp
import torch


def _basis(t, kind, parameters, degree):
    base = [t**i for i in range(degree+1)]
    if kind == 'harmonic':
        base += [np.sin(parameters[0]*t), np.cos(parameters[0]*t)]
    elif kind in ('gaussian', 'tanh', 'lorentzian'):
        u = (t-parameters[0])/parameters[1]
        base += [np.exp(-u*u) if kind == 'gaussian' else np.tanh(u) if kind == 'tanh' else 1/(1+u*u)]
    elif kind == 'gaussian_sum':
        base += [np.exp(-((t-c)/w)**2) for c, w in zip(parameters[::2], parameters[1::2])]
    elif kind == 'harmonic_gaussian':
        base += [np.sin(parameters[0]*t), np.cos(parameters[0]*t),
                 np.exp(-((t-parameters[1])/parameters[2])**2)]
    return np.column_stack(base)


def evaluate(spec, x):
    x = np.asarray(x, dtype=float)
    if spec['kind'] == 'sum':
        return sum(evaluate(term, x) for term in spec['terms'])
    t = (x-float(spec['center']))/float(spec['scale'])
    return _basis(t, spec['kind'], spec['parameters'], int(spec['degree'])) @ np.asarray(spec['coefficients'])


def evaluate_torch(spec, x):
    if spec['kind'] == 'sum':
        return sum(evaluate_torch(term, x) for term in spec['terms'])
    t = (x-float(spec['center']))/float(spec['scale'])
    values = [t**i for i in range(int(spec['degree'])+1)]
    p = spec['parameters']
    if spec['kind'] == 'harmonic':
        values += [torch.sin(float(p[0])*t), torch.cos(float(p[0])*t)]
    elif spec['kind'] in ('gaussian', 'tanh', 'lorentzian'):
        u = (t-float(p[0]))/float(p[1])
        values += [torch.exp(-u*u) if spec['kind'] == 'gaussian' else torch.tanh(u) if spec['kind'] == 'tanh' else 1/(1+u*u)]
    elif spec['kind'] == 'gaussian_sum':
        values += [torch.exp(-((t-float(c))/float(w))**2) for c, w in zip(p[::2], p[1::2])]
    elif spec['kind'] == 'harmonic_gaussian':
        values += [torch.sin(float(p[0])*t), torch.cos(float(p[0])*t), torch.exp(-((t-float(p[1]))/float(p[2]))**2)]
    result = torch.zeros_like(x)
    for coefficient, value in zip(spec['coefficients'], values):
        result = result + float(coefficient)*value
    return result


def expression(spec, variable=None):
    variable = sp.Symbol('x') if variable is None else variable
    if spec['kind'] == 'sum':
        return sum(expression(term, variable) for term in spec['terms'])
    number = lambda value: sp.Float(float(value), 17)
    t = (variable-number(spec['center']))/number(spec['scale'])
    values = [t**i for i in range(int(spec['degree'])+1)]
    p = spec['parameters']
    if spec['kind'] == 'harmonic':
        values += [sp.sin(number(p[0])*t), sp.cos(number(p[0])*t)]
    elif spec['kind'] in ('gaussian', 'tanh', 'lorentzian'):
        u = (t-number(p[0]))/number(p[1])
        values += [sp.exp(-u*u) if spec['kind'] == 'gaussian' else sp.tanh(u) if spec['kind'] == 'tanh' else 1/(1+u*u)]
    elif spec['kind'] == 'gaussian_sum':
        values += [sp.exp(-((t-number(c))/number(w))**2) for c, w in zip(p[::2], p[1::2])]
    elif spec['kind'] == 'harmonic_gaussian':
        values += [sp.sin(number(p[0])*t), sp.cos(number(p[0])*t), sp.exp(-((t-number(p[1]))/number(p[2]))**2)]
    return sum(number(c)*v for c, v in zip(spec['coefficients'], values))


def fidelity(reference, prediction):
    reference, prediction = np.asarray(reference, float), np.asarray(prediction, float)
    valid = np.isfinite(reference) & np.isfinite(prediction)
    if not valid.any():
        return dict(n=len(reference), n_valid=0, rmse=np.nan, normalized_rmse=np.nan, r2=np.nan)
    y, p = reference[valid], prediction[valid]
    rmse = float(np.sqrt(np.mean((y-p)**2)))
    std = float(np.std(y))
    return dict(n=len(reference), n_valid=int(valid.sum()), rmse=rmse,
                normalized_rmse=rmse/std if std > 1e-12 else (0. if rmse < 1e-12 else np.inf),
                r2=1-float(np.sum((y-p)**2))/float(np.sum((y-y.mean())**2)) if std > 1e-12 else np.nan)


def basis_diagnostics(spec, x, y):
    """Expose degenerate bases and huge cancelling terms before interpretation."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    matrix = _basis((x-spec['center'])/spec['scale'], spec['kind'], spec['parameters'], spec['degree'])
    terms = matrix*np.asarray(spec['coefficients'])
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular > singular[0]*1e-10))
    effective = float(singular[0]/singular[rank-1]) if rank else float('inf')
    # At the integer-lattice Nyquist boundary, sine and cosine have only one
    # identifiable sampled direction. The minimum-norm coefficients encode it
    # uniquely on integers, but continuous phase remains non-identifiable.
    alias = bool(spec['kind'] in ('harmonic', 'harmonic_gaussian') and
        np.allclose(x, np.round(x), atol=1e-10, rtol=0) and len(np.unique(np.round(x).astype(int) % 2)) == 2 and
        np.isclose(spec['parameters'][0]/spec['scale'], np.pi, atol=1e-12, rtol=0) and
        rank == matrix.shape[1]-1)
    condition = float(np.linalg.cond(matrix))
    return dict(condition_number=float(np.linalg.cond(matrix)),
                effective_condition_number=effective, rank=rank, n_columns=int(matrix.shape[1]),
                discrete_nyquist_alias=alias, usable_condition_number=effective if alias else condition,
                component_ratio=float(np.max(abs(terms))/max(float(np.max(abs(y))), 1e-12)))


def fit_univariate(x_fit, y_fit, x_select, y_select, max_degree=5, max_frequency=80.,
                   complexity_weight=1e-4, nonlinear=True, background_degree=1,
                   gaussian_terms=1, harmonic_with_gaussian=False,
                   max_condition_number=float('inf'), max_component_ratio=float('inf')):
    """Fit all candidates on fit data; choose on separate selection data.

    Complexity counts fitted coefficients plus nonlinear constants. Frequency
    is searched continuously within a generic normalized domain; no parity
    period, shell center, or nuclear coordinate is injected by this routine.
    Returns the selected full-precision specification and all candidate scores.
    """
    x, y, xs, ys = [np.asarray(v, float).reshape(-1) for v in (x_fit, y_fit, x_select, y_select)]
    if len(x) != len(y) or len(xs) != len(ys) or len(x) < 4 or len(xs) < 2:
        raise ValueError('Symbolic fit needs aligned fit>=4 and selection>=2 observations')
    if not all(np.isfinite(v).all() for v in (x, y, xs, ys)):
        raise ValueError('Symbolic regression never repairs nonfinite observations')
    if not np.isfinite(max_frequency) or max_frequency <= .25:
        raise ValueError('max_frequency must exceed .25')
    center, scale = float((x.min()+x.max())/2), float((x.max()-x.min())/2)
    if scale <= 1e-12:
        raise ValueError('Constant edge input has no identifiable functional shape')
    t, ts = (x-center)/scale, (xs-center)/scale
    variance = max(float(np.var(y)), 1e-20)
    candidates, seen = [], set()

    def fitted(kind, parameters, degree):
        matrix = _basis(t, kind, parameters, degree)
        coefficients = np.linalg.lstsq(matrix, y, rcond=1e-10)[0]
        return coefficients, matrix@coefficients

    def add(kind, parameters, degree):
        key = (kind, degree, tuple(np.round(parameters, 6)))
        if key in seen:
            return
        seen.add(key)
        coefficients, prediction = fitted(kind, parameters, degree)
        selection = _basis(ts, kind, parameters, degree)@coefficients
        if not np.isfinite(selection).all():
            return
        complexity = len(coefficients)+len(parameters)
        score = float(np.mean((ys-selection)**2)/variance + complexity_weight*complexity)
        spec = dict(kind=kind, degree=int(degree), parameters=[float(v) for v in parameters],
            coefficients=coefficients.tolist(), center=center, scale=scale, complexity=complexity,
            selection_objective=score, fit=fidelity(y, prediction), selection=fidelity(ys, selection),
            fitting_range=[float(x.min()), float(x.max())],
            selection_extrapolation_fraction=float(np.mean((xs < x.min()) | (xs > x.max()))))
        diagnostics = basis_diagnostics(spec, x, y)
        if diagnostics['discrete_nyquist_alias']:
            spec['complexity'] -= 1  # one sampled harmonic coefficient, not two
            spec['selection_objective'] = float(np.mean((ys-selection)**2)/variance + complexity_weight*spec['complexity'])
        spec.update(**diagnostics, eligible=bool(diagnostics['usable_condition_number'] <= max_condition_number and
                                                diagnostics['component_ratio'] <= max_component_ratio))
        candidates.append(spec)

    unique = len(np.unique(x))
    background_degree = min(int(background_degree), unique-4)
    for degree in range(min(int(max_degree), unique-2)+1):
        add('polynomial', [], degree)
    if nonlinear and unique >= 8:
        grid = np.linspace(.25, float(max_frequency), 81)
        # Bounded optimizers generally do not evaluate their exact endpoints.
        # Include both explicitly, especially the sampled Nyquist boundary.
        add('harmonic', [grid[0]], background_degree)
        add('harmonic', [grid[-1]], background_degree)
        losses = [np.mean((y-fitted('harmonic', [frequency], background_degree)[1])**2) for frequency in grid]
        harmonic_starts = []
        for index in np.argsort(losses)[:5]:
            lo, hi = grid[max(index-1, 0)], grid[min(index+1, len(grid)-1)]
            fit = minimize_scalar(lambda frequency: np.mean((y-fitted('harmonic', [frequency], background_degree)[1])**2),
                                  bounds=(lo, hi), method='bounded', options={'xatol': 1e-8})
            add('harmonic', [fit.x], background_degree)
            harmonic_starts.append(fit.x)
        for kind in ('gaussian', 'tanh', 'lorentzian'):
            for midpoint in (-.8, 0., .8):
                for width in (.25, 1.):
                    result = least_squares(lambda p: (fitted(kind, p, background_degree)[1]-y)/np.sqrt(variance),
                        [midpoint, width], bounds=([-1.5, .05], [1.5, 3.]), max_nfev=100)
                    add(kind, result.x, background_degree)
        rng = np.random.default_rng(42)
        for count in range(2, int(gaussian_terms)+1):
            if unique <= background_degree+3*count+2:
                continue
            for start in range(6):
                centers = np.linspace(-.75, .75, count) if start < 2 else rng.uniform(-1, 1, count)
                widths = np.full(count, .2 if start % 2 == 0 else .5)
                initial = np.column_stack([centers, widths]).ravel()
                fit = least_squares(lambda p: (fitted('gaussian_sum', p, background_degree)[1]-y)/np.sqrt(variance),
                    initial, bounds=(np.tile([-1.5, .025], count), np.tile([1.5, 3.], count)), max_nfev=200)
                add('gaussian_sum', fit.x, background_degree)
        if harmonic_with_gaussian:
            for frequency in harmonic_starts[:3]:
                for center_start in (-.6, .6):
                    fit = least_squares(lambda p: (fitted('harmonic_gaussian', p, background_degree)[1]-y)/np.sqrt(variance),
                        [frequency, center_start, .3], bounds=([.25, -1.5, .05], [max_frequency, 1.5, 3.]), max_nfev=150)
                    add('harmonic_gaussian', fit.x, background_degree)
    candidates.sort(key=lambda candidate: (not candidate['eligible'], candidate['selection_objective'], candidate['complexity']))
    if not candidates or not candidates[0]['eligible']:
        raise ValueError('No numerically eligible symbolic candidate')
    return copy.deepcopy(candidates[0]), candidates


def physical_input_expression(adapter, input_index):
    """Decode a first-layer formula using the exact saved affine scaler."""
    feature = adapter.features[input_index]
    key = f'standard_{feature[0]}' if feature in ('Z_norm', 'A_norm', 'E_norm') else feature
    scaler = adapter.scalers[key]
    variable = sp.Symbol(feature[0] if feature.endswith('_norm') else feature)
    if hasattr(scaler, 'min_'):
        return variable*float(scaler.scale_[0])+float(scaler.min_[0])
    if hasattr(scaler, 'mean_'):
        return (variable-float(scaler.mean_[0]))/float(scaler.scale_[0])
    raise ValueError('Physical formulas require a documented affine scaler')


@contextmanager
def replace_edges(model, replacements):
    """Replace full edge functions with formulas, then restore every touched state.

    Numeric and existing symbolic branches are both replaced. Node affines and
    all other edges remain untouched. Formula callables are reconstructed from
    JSON-compatible specs, so no unsafe expression eval or serialized lambdas
    are needed to reproduce an edit.
    """
    if not replacements:
        raise ValueError('At least one edge replacement is required')
    saved = []
    enabled = model.symbolic_enabled
    try:
        model.symbolic_enabled = True
        with torch.no_grad():
            for (layer, input_, output), spec in replacements.items():
                if min(layer, input_, output) < 0:
                    raise ValueError('Edge indices cannot be negative')
                numeric, symbolic = model.act_fun[layer], model.symbolic_fun[layer]
                saved.append((numeric, symbolic, input_, output,
                    numeric.mask[input_, output].detach().clone(), symbolic.mask[output, input_].detach().clone(),
                    symbolic.affine[output, input_].detach().clone(),
                    [getattr(symbolic, name)[output][input_] for name in
                     ('funs', 'funs_sympy', 'funs_name', 'funs_avoid_singularity')]))
                numeric.mask[input_, output] = 0
                symbolic.mask[output, input_] = 1
                symbolic.affine[output, input_] = torch.tensor([1., 0., 1., 0.], dtype=symbolic.affine.dtype, device=symbolic.affine.device)
                immutable = copy.deepcopy(spec)
                symbolic.funs[output][input_] = lambda x, spec=immutable: evaluate_torch(spec, x)
                symbolic.funs_sympy[output][input_] = lambda x, spec=immutable: expression(spec, x)
                symbolic.funs_name[output][input_] = f'symbolic_{spec["kind"]}'
                symbolic.funs_avoid_singularity[output][input_] = lambda x, threshold, spec=immutable: ((), evaluate_torch(spec, x))
        yield
    finally:
        with torch.no_grad():
            for numeric, symbolic, i, j, numeric_mask, symbolic_mask, affine, functions in reversed(saved):
                numeric.mask[i, j].copy_(numeric_mask)
                symbolic.mask[j, i].copy_(symbolic_mask)
                symbolic.affine[j, i].copy_(affine)
                for name, function in zip(('funs', 'funs_sympy', 'funs_name', 'funs_avoid_singularity'), functions):
                    getattr(symbolic, name)[j][i] = function
        model.symbolic_enabled = enabled
