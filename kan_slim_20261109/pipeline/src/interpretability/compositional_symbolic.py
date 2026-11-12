"""Bounded expression-tree search with genuine products and quotients.

Only edge query data fit constants. No charge coordinate, parity bit, fixed
frequency, nuclear peak location, or prescribed energy damping enters here.
Quotients have denominator 1+q(t)^2, globally >=1; no protected-division clamp.
This is a finite grammar search, not an exhaustive symbolic discovery claim.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
import sympy as sp
from scipy.optimize import least_squares
from .symbolic import fit_univariate, fidelity, evaluate, evaluate_torch, expression


def tree_value(tree, t, parameters, backend=np):
    """Same explicit tree in NumPy, Torch and SymPy; never eval source text."""
    op = tree[0]
    if op == 'x':
        return t
    if op == 'constant':
        return tree[1] + 0*t
    if op == 'parameter':
        return parameters[tree[1]] + 0*t
    a = tree_value(tree[1], t, parameters, backend)
    if op in ('sin', 'cos', 'exp', 'tanh'):
        return getattr(backend, op)(a)
    if op == 'square':
        return a*a
    b = tree_value(tree[2], t, parameters, backend)
    if op == 'add':
        return a+b
    if op == 'subtract':
        return a-b
    if op == 'multiply':
        return a*b
    if op == 'divide':
        return a/b
    raise ValueError(f'Unknown expression operator {op}')


def tree_evaluate(spec, x, backend=np):
    t = (x-spec['center'])/spec['scale']
    return sum(c*tree_value(v, t, spec['parameters'], backend)
               for c, v in zip(spec['coefficients'], spec['basis']))


def evaluate_any(spec, x):
    return tree_evaluate(spec, np.asarray(x, float)) if spec['kind'] == 'algebra' else evaluate(spec, x)


def evaluate_any_torch(spec, x):
    return tree_evaluate(spec, x, torch) if spec['kind'] == 'algebra' else evaluate_torch(spec, x)


def expression_any(spec, variable=None):
    variable = sp.Symbol('x') if variable is None else variable
    return tree_evaluate(spec, variable, sp) if spec['kind'] == 'algebra' else expression(spec, variable)


def tree_size(tree):
    return 1+sum(tree_size(child) for child in tree[1:] if isinstance(child, (tuple, list)))


def fit_compositional(x_fit, y_fit, x_select, y_select, max_frequency=80.,
                      complexity_weight=1e-4):
    """Compare additive families and fitted multiplicative/rational trees.

    Candidate structures: polynomial times harmonic/Gaussian/tanh;
    Gaussian times harmonic/tanh; polynomial or harmonic divided by
    1+(learned linear/quadratic polynomial)^2. A linear background is allowed.
    Frequency is freely fitted over [.25,max_frequency], never fixed to pi.
    Linear amplitudes use variable projection; only fit queries fit constants.
    """
    x, y, xs, ys = [np.asarray(v, float) for v in (x_fit, y_fit, x_select, y_select)]
    _, candidates = fit_univariate(x, y, xs, ys, max_degree=5,
        max_frequency=max_frequency, gaussian_terms=2, harmonic_with_gaussian=True,
        max_condition_number=1e10, max_component_ratio=100.,
        complexity_weight=complexity_weight)
    center, scale = float((x.max()+x.min())/2), float((x.max()-x.min())/2)
    t, ts = (x-center)/scale, (xs-center)/scale
    variance = max(float(y.var()), 1e-20)
    X, ONE = ['x'], ['constant', 1.]
    P = lambda i: ['parameter', i]
    mul = lambda a, b: ['multiply', a, b]
    add = lambda a, b: ['add', a, b]
    div = lambda a, b: ['divide', a, b]
    sq = lambda a: ['square', a]
    harmonic = [['sin', mul(P(0), X)], ['cos', mul(P(0), X)]]
    gaussian = lambda c, w: ['exp', mul(['constant', -1.], sq(div(['subtract', X, P(c)], P(w))))]
    powers = [ONE, X, sq(X), mul(X, sq(X)), sq(sq(X)), mul(X, sq(sq(X)))]
    harmonics = sorted([s for s in candidates if s['kind'] == 'harmonic'],
                       key=lambda s: s['fit']['rmse'])
    freqs = list(dict.fromkeys(round(s['parameters'][0], 8) for s in harmonics[:3]))
    # These are starts, not fixed frequencies. Alternate products may have
    # different minima from the additive harmonic fit.
    freqs += [f for f in np.linspace(.25, max_frequency, 5) if all(abs(f-v)>1 for v in freqs)]
    structures = []
    structures.append(('polynomial_times_harmonic',
        powers[:2]+[mul(p, h) for p in powers[:3] for h in harmonic],
        [[f] for f in freqs], [.25], [max_frequency]))
    structures.append(('gaussian_times_harmonic',
        powers[:2]+[mul(gaussian(1, 2), h) for h in harmonic],
        [[f, c, .45] for f in freqs[:4] for c in [-.6, 0., .6]],
        [.25, -1.5, .025], [max_frequency, 1.5, 3.]))
    structures.append(('polynomial_times_gaussian',
        powers[:2]+[mul(p, gaussian(0, 1)) for p in powers[:3]],
        [[c, w] for c in [-.8, 0., .8] for w in [.2, .7]],
        [-1.5, .025], [1.5, 3.]))
    tanh = ['tanh', div(['subtract', X, P(0)], P(1))]
    structures.append(('polynomial_times_tanh',
        powers[:2]+[mul(p, tanh) for p in powers[:3]],
        [[c, .4] for c in [-.8, 0., .8]], [-1.5, .025], [1.5, 3.]))
    for degree in [1, 2]:
        q = add(P(0), mul(P(1), X))
        if degree == 2:
            q = add(q, mul(P(2), sq(X)))
        denom = add(ONE, sq(q))
        starts = [[c, s]+([.4] if degree == 2 else []) for c in [-.6, .6] for s in [.5, 2.]]
        structures.append((f'polynomial_divided_by_positive_degree{degree}',
            [div(p, denom) for p in powers], starts,
            [-8.]*(degree+1), [8.]*(degree+1)))
    q = add(P(1), mul(P(2), X))
    denom = add(ONE, sq(q))
    structures.append(('harmonic_divided_by_positive_quadratic',
        powers[:2]+[div(h, denom) for h in harmonic],
        [[f, c, 1.] for f in freqs[:4] for c in [-.6, .6]],
        [.25, -8., -8.], [max_frequency, 8., 8.]))

    for family, basis, starts, lower, upper in structures:
        def matrix(v, p):
            return np.column_stack([tree_value(b, v, p) for b in basis])
        def fitted(p):
            m = matrix(t, p)
            c = np.linalg.lstsq(m, y, rcond=1e-10)[0]
            return c, m@c
        for start in starts:
            result = least_squares(lambda p: (fitted(p)[1]-y)/np.sqrt(variance),
                                   start, bounds=(lower, upper), max_nfev=120)
            p = result.x
            c, yp = fitted(p)
            m, ms = matrix(t, p), matrix(ts, p)
            pred = ms@c
            condition = float(np.linalg.cond(m))
            ratio = float(abs(m*c).max()/max(abs(y).max(), 1e-12))
            # Include operator cost for compositional candidates, so adding
            # a multiply/divide tree is not rewarded merely for being new.
            complexity = len(c)+len(p)
            ops = sum(tree_size(b) for b in basis)
            objective = float(np.mean((ys-pred)**2)/variance
                              +complexity_weight*(complexity+.05*ops))
            candidates.append(dict(kind='algebra', family=family, basis=copy.deepcopy(basis),
                center=center, scale=scale, parameters=p.tolist(), coefficients=c.tolist(),
                complexity=complexity, operator_nodes=ops, selection_objective=objective,
                fit=fidelity(y, yp), selection=fidelity(ys, pred),
                condition_number=condition, component_ratio=ratio,
                eligible=bool(np.isfinite(pred).all() and condition<=1e10 and ratio<=100.),
                denominator_guarantee='all fitted quotient denominators are 1+q(t)^2 >= 1',
                fitting_range=[float(x.min()), float(x.max())]))
    candidates.sort(key=lambda s: (not s['eligible'], s['selection_objective'], s['complexity']))
    return copy.deepcopy(candidates[0]), candidates
