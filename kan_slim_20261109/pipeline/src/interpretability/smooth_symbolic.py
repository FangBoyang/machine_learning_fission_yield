"""Free harmonic search against a flexible, explicitly piecewise polynomial background.

Spline knot spacing and curvature penalty are selected using selection points;
coefficients and frequency are optimized on fit points only. This is a hybrid
output proxy: an explicit harmonic plus an exported piecewise cubic background,
not a short formula for the original KAN or a discovered physical mechanism.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.interpolate import BSpline, PPoly
from scipy.optimize import minimize_scalar
import sympy as sp

from .observable_symbolic import coordinate_partition
from .symbolic import fidelity


def matrix(spec, x):
    x = np.asarray(x, float)
    background = BSpline.design_matrix(x, spec['knots'], spec['degree'], extrapolate=True).toarray()
    if spec['kind'] == 'smooth_harmonic':
        angle = spec['frequency']*(x-spec['center'])
        return np.column_stack([background, np.sin(angle), np.cos(angle)])
    return background


def evaluate(spec, x):
    return matrix(spec, x) @ np.asarray(spec['coefficients'])


def components(spec, x):
    basis = matrix(spec, x)
    coefficients = np.asarray(spec['coefficients'])
    if spec['kind'] == 'smooth_harmonic':
        return dict(background=basis[:, :-2]@coefficients[:-2], harmonic=basis[:, -2:]@coefficients[-2:])
    return dict(background=basis@coefficients)


def refit(spec, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 4 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Insufficient finite aligned smooth fit support')
    result = copy.deepcopy(spec)
    design = matrix(spec, x)
    count = len(spec['knots'])-spec['degree']-1
    penalty = np.zeros((count-2, design.shape[1]))
    penalty[:, :count] = np.diff(np.eye(count), n=2, axis=0)*np.sqrt(spec['penalty'])
    augmented = np.vstack([design, penalty])
    coefficients = np.linalg.lstsq(augmented, np.r_[y, np.zeros(len(penalty))], rcond=1e-10)[0]
    singular = np.linalg.svd(design, compute_uv=False)
    rank = int(np.sum(singular > singular[0]*1e-10))
    alias = bool(spec['kind'] == 'smooth_harmonic' and np.isclose(spec['frequency'], np.pi, rtol=0, atol=1e-12)
        and np.allclose(x, np.round(x), atol=1e-10, rtol=0) and rank == design.shape[1]-1)
    effective = float(singular[0]/singular[rank-1]) if rank else np.inf
    ratio = float(np.max(abs(design*coefficients))/max(np.max(abs(y)), 1e-12))
    if len(x) <= rank+2 or (rank < design.shape[1] and not alias):
        raise ValueError('Insufficient identifiable smooth common fit support')
    if effective > 1e5 or ratio > 10:
        raise ValueError('Degenerate/cancelling smooth basis')
    result.update(coefficients=coefficients.tolist(), rank=rank, usable_condition_number=effective,
                  discrete_nyquist_alias=alias, component_ratio=ratio)
    return result


def expression(spec, variable=None):
    variable = sp.Symbol('x') if variable is None else variable
    count = len(spec['knots'])-spec['degree']-1
    polynomial = PPoly.from_spline((spec['knots'], spec['coefficients'][:count], spec['degree']))
    parts = []
    for index, (left, right) in enumerate(zip(polynomial.x[:-1], polynomial.x[1:])):
        if right <= left:
            continue
        delta = variable-sp.Float(float(left), 17)
        formula = sum(sp.Float(float(c), 17)*delta**(spec['degree']-power) for power, c in enumerate(polynomial.c[:, index]))
        condition = sp.And(variable >= float(left), variable <= float(right))
        parts.append((formula, condition))
    result = sp.Piecewise(*parts, (sp.nan, True))
    if spec['kind'] == 'smooth_harmonic':
        angle = sp.Float(spec['frequency'], 17)*(variable-sp.Float(spec['center'], 17))
        result += sp.Float(spec['coefficients'][-2], 17)*sp.sin(angle)+sp.Float(spec['coefficients'][-1], 17)*sp.cos(angle)
    return result


def fit_curve(x, yields, axis, options):
    x, y = np.asarray(x, float), np.asarray(yields, float)
    if x.shape != y.shape:
        raise ValueError('Coordinates/yields must align')
    split = coordinate_partition(x, options.get('split_seed', 42))
    positive = np.isfinite(y) & (y > 0)
    masks = {k:positive & (split == k) for k in ('fit', 'selection', 'assessment')}
    if any(masks[k].sum() < n for k,n in [('fit',12), ('selection',4), ('assessment',4)]):
        raise ValueError('Insufficient positive support')
    xf, xs, xa = [x[masks[k]] for k in ('fit','selection','assessment')]
    yf, ys, ya = [np.log(y[masks[k]]) for k in ('fit','selection','assessment')]
    variance = max(float(np.var(yf)), 1e-20)
    candidates, failed = [], []
    degree = 3
    for spacing in options.get('knot_spacings', [6, 8, 12]):
        if spacing < 4:
            raise ValueError('Background knot spacing must be at least four integer steps')
        interior = np.arange(x.min()+spacing, x.max(), spacing)
        knots = np.r_[np.repeat(x.min(), degree+1), interior, np.repeat(x.max(), degree+1)].tolist()
        for penalty in options.get('penalties', [0., .01, .1, 1.]):
            if penalty < 0:
                raise ValueError('Penalty must be nonnegative')
            base = dict(kind='smooth', degree=degree, knots=knots, penalty=float(penalty), spacing=float(spacing), center=float((x.min()+x.max())/2))

            def fitted(frequency=None):
                spec = dict(base) if frequency is None else dict(base, kind='smooth_harmonic', frequency=float(frequency))
                return refit(spec, xf, yf)

            def objective(frequency):
                try:
                    spec = fitted(frequency)
                except ValueError:
                    return 1e30
                count = len(knots)-degree-1
                roughness = np.diff(spec['coefficients'][:count], n=2)
                return float(np.mean((evaluate(spec, xf)-yf)**2)+penalty*np.sum(roughness**2)/len(xf))

            def add(frequency=None):
                try:
                    spec = fitted(frequency)
                except ValueError as exc:
                    failed.append(dict(spacing=spacing, penalty=penalty, frequency=frequency, reason=str(exc)))
                    return
                spec['fit'] = fidelity(yf, evaluate(spec, xf))
                spec['selection'] = fidelity(ys, evaluate(spec, xs))
                spec['complexity'] = spec['rank']+int(frequency is not None)
                spec['selection_objective'] = spec['selection']['rmse']**2/variance + options.get('complexity_weight', .001)*spec['complexity']
                candidates.append(spec)

            add()
            grid = np.linspace(2*np.pi/(x.max()-x.min()), np.pi, 121)
            losses = np.asarray([objective(w) for w in grid])
            add(float(grid[0]))
            add(float(grid[-1]))
            for index in np.argsort(losses)[:5]:
                fit = minimize_scalar(objective, bounds=(grid[max(index-1,0)], grid[min(index+1,len(grid)-1)]), method='bounded', options={'xatol':1e-9})
                add(float(fit.x))
    if not candidates:
        raise ValueError('No identifiable smooth candidate')
    candidates.sort(key=lambda c:(c['selection_objective'], c['complexity']))
    best = copy.deepcopy(candidates[0])
    background = copy.deepcopy(next(c for c in candidates if c['kind'] == 'smooth'))
    score, control = fidelity(ya, evaluate(best, xa)), fidelity(ya, evaluate(background, xa))
    gain = 1-score['rmse']/control['rmse'] if control['rmse'] > 1e-10 else 0.
    period = 2*np.pi/best['frequency'] if best['kind'] == 'smooth_harmonic' else np.nan
    terms = components(best, x)
    amplitude = float(np.mean(terms['harmonic'][positive]*(-1.)**x[positive].astype(int))) if 'harmonic' in terms else np.nan
    adequate = score['normalized_rmse'] <= options.get('maximum_assessment_nrmse', .15)
    candidate = bool(adequate and gain >= options.get('minimum_background_improvement', .1) and abs(period-2) <= options.get('period_tolerance', .2))
    record = dict(kind=best['kind'], complexity=best['complexity'], n_observed=len(x), n_positive=int(positive.sum()),
        n_fit=int(masks['fit'].sum()), n_selection=int(masks['selection'].sum()), n_assessment=int(masks['assessment'].sum()),
        positive_fraction=float(positive.mean()), assessment_nrmse=score['normalized_rmse'], assessment_log_rmse=score['rmse'],
        background_assessment_log_rmse=control['rmse'], background_improvement=float(gain), period=float(period),
        parity_projection=amplitude, exact_alternation_delta=float(np.tanh(amplitude)) if best['discrete_nyquist_alias'] else np.nan,
        adequate_proxy=bool(adequate), parity_candidate=candidate, shell_candidate=False,
        usable_condition_number=best['usable_condition_number'], discrete_nyquist_alias=best['discrete_nyquist_alias'],
        knot_spacing=best['spacing'], curvature_penalty=best['penalty'])
    import pandas as pd
    points = pd.DataFrame(dict(coordinate=x, yield_observed=y, positive=positive, split=split,
        log_proxy=evaluate(best,x), log_background=evaluate(background,x)))
    for term, value in terms.items():
        points[f'component_{term}'] = value
    details = dict(selected=best, smooth_background=background, candidates=candidates, rejected=failed,
        background_label='smooth-only control',
        formula_log_yield=str(expression(best, sp.Symbol(axis))), assessment=score, background_assessment=control,
        interpretation='hybrid explicit piecewise background and free harmonic output proxy; not native KAN formula')
    return record, details, points
