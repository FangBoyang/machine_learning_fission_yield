"""Bounded symbolic searches on a learned thermal KAN edge, not yield labels.

Global grammar: affine + up to four Gaussian envelopes, optionally modulated
by a single freely fitted shared frequency. Local grammar: cubic background
plus an affine-amplitude harmonic. No fixed parity frequency is inserted.
"""
import copy
import numpy as np
from scipy.optimize import least_squares, minimize_scalar


def basis(spec, z, oscillation_only=False):
    z = np.asarray(z, float).reshape(-1)
    t = (z-spec['center'])/spec['scale']
    if spec['kind'] == 'local':
        degree, amplitude_degree = spec.get('degree', 3), spec.get('amplitude_degree', 1)
        values = [t**i for i in range(degree+1)]
        if oscillation_only:
            values = [np.zeros_like(t) for _ in values]
        if spec['harmonic']:
            angle = spec['omega']*(z-spec['center'])
            values += [t**i*func(angle) for func in [np.cos,np.sin] for i in range(amplitude_degree+1)]
    else:
        values = [np.ones_like(t), t]
        if oscillation_only:
            values = [np.zeros_like(t), np.zeros_like(t)]
        for c, w in np.asarray(spec['geometry']).reshape(-1, 2):
            g = np.exp(-((z-c)/w)**2)
            values.append(np.zeros_like(g) if oscillation_only else g)
            if spec['harmonic']:
                angle = spec['omega']*(z-spec['center'])
                values += [g*np.cos(angle), g*np.sin(angle)]
    return np.column_stack(values)


def evaluate(spec, z, oscillation_only=False):
    shape = np.asarray(z).shape
    return (basis(spec, z, oscillation_only)@np.asarray(spec['coefficients'])).reshape(shape)


def _diagnose(spec, z, y):
    matrix = basis(spec, z)
    terms = matrix*np.asarray(spec['coefficients'])
    condition = float(np.linalg.cond(matrix))
    ratio = float(np.max(np.abs(terms))/max(float(np.max(np.abs(y))), 1e-12))
    return dict(condition_number=condition, component_ratio=ratio,
                eligible=bool(condition <= 1e8 and ratio <= 20))


def _fit_coefficients(spec, z, y):
    matrix = basis(spec, z)
    coeff = np.linalg.lstsq(matrix, y, rcond=1e-10)[0]
    return coeff, matrix@coeff


def fit_global(z, y, zs, ys, max_gaussians=4, max_nfev=200):
    """Fit on native edge queries; select on disjoint native edge queries."""
    z, y, zs, ys = [np.asarray(a, float) for a in [z, y, zs, ys]]
    variance = max(float(np.var(y)), 1e-16)
    candidates = []
    def add(spec):
        spec = copy.deepcopy(spec)
        coeff, yp = _fit_coefficients(spec, z, y)
        spec['coefficients'] = coeff.tolist()
        n = len(coeff)+len(spec['geometry'])+int(spec['harmonic'])
        mse = float(np.mean((evaluate(spec, zs)-ys)**2))
        spec.update(complexity=n, selection_nrmse=float(np.sqrt(mse/variance)),
                    fit_nrmse=float(np.sqrt(np.mean((yp-y)**2)/variance)),
                    selection_objective=mse/variance+5e-5*n, **_diagnose(spec, z, y))
        candidates.append(spec)
        return spec
    rng = np.random.default_rng(762)
    for count in range(1, max_gaussians+1):
        baseline = []
        for start in range(6):
            centers = np.linspace(z.min()+6, z.max()-6, count) if start < 2 else rng.uniform(z.min()+3, z.max()-3, count)
            widths = np.full(count, 4. if start % 2 == 0 else 8.)
            initial = np.column_stack([centers, widths]).ravel()
            def spec_for(p, harmonic=False):
                return dict(kind='global', center=47., scale=24., harmonic=harmonic,
                            geometry=np.asarray(p[:2*count]).tolist(), omega=float(p[-1]) if harmonic else 0.)
            lower, upper = np.tile([23., .5], count), np.tile([71., 20.], count)
            result = least_squares(lambda p: (_fit_coefficients(spec_for(p), z, y)[1]-y)/np.sqrt(variance),
                                   initial, bounds=(lower, upper), max_nfev=max_nfev)
            baseline.append(add(spec_for(result.x)))
        best = min(baseline, key=lambda s: s['selection_objective'])
        frequencies = np.linspace(.2, 4.5, 129)
        losses = []
        for omega in frequencies:
            s = copy.deepcopy(best); s.update(harmonic=True, omega=float(omega))
            losses.append(float(np.mean((_fit_coefficients(s, z, y)[1]-y)**2)))
        # Distinct initial basins avoid spending every restart at one minimum.
        starts = []
        for i in np.argsort(losses):
            if all(abs(frequencies[i]-f) > .12 for f in starts):
                starts.append(float(frequencies[i]))
            if len(starts) == 5:
                break
        for frequency in starts:
            initial = np.r_[best['geometry'], frequency]
            result = least_squares(lambda p: (_fit_coefficients(spec_for(p, True), z, y)[1]-y)/np.sqrt(variance),
                initial, bounds=(np.r_[lower, .2], np.r_[upper, 4.5]), max_nfev=max_nfev)
            add(spec_for(result.x, True))
    eligible = [s for s in candidates if s['eligible']]
    if not eligible:
        raise ValueError('No eligible global formula')
    candidates.sort(key=lambda s: (not s['eligible'], s['selection_objective']))
    return copy.deepcopy(candidates[0]), candidates


def fit_local(z, y, zs, ys, degree=3, amplitude_degree=1):
    z, y, zs, ys = [np.asarray(a, float) for a in [z, y, zs, ys]]
    variance = max(float(np.var(y)), 1e-16)
    center, scale = (z.min()+z.max())/2, (z.max()-z.min())/2
    def spec_for(omega):
        return dict(kind='local', center=float(center), scale=float(scale),
                    harmonic=omega is not None, omega=float(omega or 0.),
                    degree=degree, amplitude_degree=amplitude_degree)
    candidates = []
    def add(omega):
        s = spec_for(omega)
        coeff, pred = _fit_coefficients(s, z, y)
        s['coefficients'] = coeff.tolist()
        mse = float(np.mean((evaluate(s, zs)-ys)**2))
        n = len(coeff)+int(s['harmonic'])
        s.update(complexity=n, selection_nrmse=float(np.sqrt(mse/variance)),
                 fit_nrmse=float(np.sqrt(np.mean((pred-y)**2)/variance)),
                 selection_objective=mse/variance+5e-5*n, **_diagnose(s, z, y))
        candidates.append(s)
    add(None)
    grid = np.linspace(.2, 4.5, 161)
    losses = [np.mean((_fit_coefficients(spec_for(w), z, y)[1]-y)**2) for w in grid]
    for i in range(1, len(grid)-1):
        if losses[i] <= losses[i-1] and losses[i] <= losses[i+1]:
            result = minimize_scalar(lambda w: np.mean((_fit_coefficients(spec_for(w), z, y)[1]-y)**2),
                bounds=(grid[i-1], grid[i+1]), method='bounded', options={'xatol': 1e-10})
            add(result.x)
    add(grid[0]); add(grid[-1])
    candidates.sort(key=lambda s: (not s['eligible'], s['selection_objective']))
    if not candidates[0]['eligible']:
        raise ValueError('No eligible local formula')
    return copy.deepcopy(candidates[0]), candidates


def native_intervention(raw, component, scale, dose=1.):
    """Remove a fitted component from the original edge, retaining its residual."""
    raw, component = np.asarray(raw), np.asarray(component)
    original = scale*np.maximum(raw, 0)**2
    perturbed = scale*np.maximum(raw-dose*component, 0)**2
    return original, perturbed, original-perturbed


def explicit_lines(spec):
    c = spec['coefficients']
    lines = [f"t=(Z-{spec['center']:.10g})/{spec['scale']:.10g}"]
    if spec['harmonic']:
        lines += [f"q={spec['omega']:.10g}*(Z-{spec['center']:.10g})",
                  f"period={2*np.pi/spec['omega']:.10g}"]
    if spec['kind'] == 'local':
        nb, na = spec.get('degree',3)+1, spec.get('amplitude_degree',1)+1
        lines += ['B(Z)='+' + '.join(f'({v:.10g})*t**{i}' for i, v in enumerate(c[:nb]))]
        if spec['harmonic']:
            a = ' + '.join(f'({v:.10g})*t**{i}' for i,v in enumerate(c[nb:nb+na]))
            b = ' + '.join(f'({v:.10g})*t**{i}' for i,v in enumerate(c[nb+na:nb+2*na]))
            lines += [f'C(Z)=({a})*cos(q)+({b})*sin(q)']
        else:
            lines += ['C(Z)=0']
    else:
        base, oscillations = [f'({c[0]:.10g})', f'({c[1]:.10g})*t'], []
        cursor = 2
        for i, (mu, w) in enumerate(np.asarray(spec['geometry']).reshape(-1, 2), 1):
            lines += [f'g{i}(Z)=exp(-((Z-{mu:.10g})/{w:.10g})**2)']
            base.append(f'({c[cursor]:.10g})*g{i}(Z)'); cursor += 1
            if spec['harmonic']:
                oscillations.append(f'g{i}(Z)*(({c[cursor]:.10g})*cos(q)+({c[cursor+1]:.10g})*sin(q))')
                cursor += 2
        lines += ['B(Z)='+' + '.join(base), 'C(Z)='+(' + '.join(oscillations) if oscillations else '0')]
    return lines+['f_symbolic(Z)=B(Z)+C(Z)']
