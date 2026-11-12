"""Direct-yield source discovery with separate Z complexity and E stability."""
from __future__ import annotations
import copy
import numpy as np
from scipy.optimize import least_squares
from .product_symbolic import matrix, bounds, atom, search_dictionary
from .compact_source import source_groups
from .separable_exploration import condition_columns, energy_values, energy_layout, starts
from .source_complexity import energy_geometry
from .frozen_product_transfer import digest


def discover(z, yields, additions=12, progress=None):
    return search_dictionary((np.asarray(z)-47)/24, np.asarray(yields).T,
        max_terms=additions, max_frequency=80., axis="direct_yield_z", seed=20261023, progress=progress)


def refine_atoms(atoms, z, yields, budget=220):
    sizes = [len(a["parameters"]) for a in atoms]
    initial = np.concatenate([a["parameters"] for a in atoms])
    limits = [bounds(a["family"], 80.) for a in atoms]
    lo = np.concatenate([x[0] for x in limits]); hi = np.concatenate([x[1] for x in limits])
    def unpack(v):
        output, offset = [], 0
        for a, size in zip(atoms, sizes):
            output.append(atom(a["family"], v[offset:offset+size])); offset += size
        return output
    def projected(v):
        phi = matrix(unpack(v), (np.asarray(z)-47)/24)
        coef = np.linalg.lstsq(phi, np.asarray(yields).T, rcond=1e-10)[0]
        return (phi@coef).T
    result = least_squares(lambda v: ((projected(v)-yields)/(20*np.sqrt(np.size(yields)))).ravel(),
        np.clip(initial, lo+1e-10, hi-1e-10), bounds=(lo, hi), max_nfev=budget,
        ftol=1e-9, xtol=1e-9, gtol=1e-10)
    best = unpack(result.x)
    groups = source_groups(dict(z=best))
    phi = matrix(best, (np.asarray(z)-47)/24)
    return best, dict(success=bool(result.success), nfev=int(result.nfev),
        optimality=float(result.optimality), projection_rmse=float(np.sqrt(np.mean((projected(result.x)-yields)**2))),
        scalar_z_basis=phi.shape[1], shape_constants=sum(sizes), groups=groups,
        frequencies=[a["parameters"][-1] for a in best if a["family"].endswith("harmonic")])


def energy(family, e, p):
    if family == "quadratic":
        u = np.asarray(e)/14.
        return np.column_stack([u*0+1, u, u*u])
    if family == "tanh2":
        u = np.asarray(e)/7.-1
        return np.column_stack([u*0+1, np.tanh((u-p[0])/np.exp(p[1]))])
    return energy_values(family, e, p)


def layout(family):
    if family == "quadratic":
        return np.empty(0), np.empty(0), [np.empty(0)]
    if family == "tanh2":
        return np.array([-1.4, np.log(.04)]), np.array([1.4, np.log(3.)]), starts("linear_tanh")
    lower, upper = energy_layout(family)
    return lower, upper, starts(family)


def fit_source(z_atoms, z, e, y, family, anchors, transfer_aware=False, budget=600):
    """Variable projection solves every Z coefficient exactly at each E trial.

    Sparse-anchor source replay and interpolation gain are explicit source
    training terms. They never use target yields.
    """
    z, e, y = np.asarray(z), np.asarray(e), np.asarray(y)
    raw = matrix(z_atoms, (z-47)/24)
    transform = condition_columns(raw); phi = raw@transform
    coeff_by_energy = np.linalg.lstsq(phi, y.T, rcond=1e-11)[0]
    sparse_indices = np.array([0, 1, len(e)-1])
    query = np.array([i for i in range(len(e)) if i not in sparse_indices])
    dense_e = np.linspace(0, 14, 57)
    def calculate(p, details=False):
        g = energy(family, e, p)
        coeff = np.linalg.lstsq(g, coeff_by_energy.T, rcond=1e-11)[0].T
        prediction = g@coeff.T@phi.T
        residual = [((prediction-y)/(20*np.sqrt(y.size))).ravel()]
        source_map = energy(family, e[query], p)@np.linalg.pinv(g[sparse_indices], rcond=1e-11)
        sparse_prediction = source_map@y[sparse_indices]
        target_map = energy(family, dense_e, p)@np.linalg.pinv(energy(family, anchors, p), rcond=1e-11)
        if transfer_aware:
            residual += [((sparse_prediction-y[query])/(20*np.sqrt(y[query].size))).ravel(),
                         np.sqrt(1e-5/target_map.size)*target_map.ravel()]
        if details:
            return transform@coeff, prediction, sparse_prediction, target_map
        return np.concatenate(residual)
    lower, upper, initial = layout(family)
    records, best_p, best_score = [], None, float("inf")
    for k, p in enumerate(initial):
        if len(p):
            result = least_squares(calculate, p, bounds=(lower, upper), max_nfev=budget,
                ftol=1e-10, xtol=1e-10, gtol=1e-10)
            p = result.x
            record = dict(start=k, success=bool(result.success), nfev=int(result.nfev), optimality=float(result.optimality))
        else:
            record = dict(start=k, success=True, nfev=1, optimality=0.)
        score = float(np.sum(calculate(p)**2)); record["objective"] = score
        records.append(record)
        if score < best_score:
            best_score, best_p, best_record = score, p.copy(), record
    coefficient, prediction, sparse_prediction, target_map = calculate(best_p, True)
    geometry = energy_geometry(energy(family, np.linspace(0, 14, 281), best_p), energy(family, anchors, best_p))
    spec = dict(format="direct_grouped_source_v1", output="identity", domain=[0., 14.],
        z=copy.deepcopy(z_atoms), z_coeff=coefficient.tolist(), energy_family=family, energy_parameters=best_p.tolist(),
        oscillatory_terms=source_groups(dict(z=z_atoms)), transfer_aware=transfer_aware,
        source_sparse_task_weight=1. if transfer_aware else 0., source_gain_weight=1e-5 if transfer_aware else 0.)
    info = dict(source_rmse=float(np.sqrt(np.mean((prediction-y)**2))),
        sparse_source_rmse=float(np.sqrt(np.mean((sparse_prediction-y[query])**2))),
        source_min_yield=float(prediction.min()), objective=best_score, success=best_record["success"],
        nfev=best_record["nfev"], starts=records, amplification=geometry["max_identifiable_l2_gain"],
        invisible=geometry["invisible_directions"], geometry=geometry,
        z_basis=raw.shape[1], energy_dimension=coefficient.shape[1], e_shape_constants=len(best_p),
        fitted_constants=sum(len(a["parameters"]) for a in z_atoms)+coefficient.size+len(best_p))
    return spec, info


def source_predict(spec, ze):
    phi = matrix(spec["z"], (ze[:, 0]-47)/24)
    g = energy(spec["energy_family"], ze[:, 1], np.asarray(spec["energy_parameters"]))
    return np.sum((phi@np.asarray(spec["z_coeff"]))*g, axis=1)


def groups(spec):
    chosen, offset = [], 0
    for i, a in enumerate(spec["z"]):
        width = len(a["trees"])
        if i in spec["oscillatory_terms"]: chosen.extend(range(offset, offset+width))
        offset += width
    return np.array([i for i in range(offset) if i not in chosen]), np.array(chosen)


def make_bank(spec, z, e, y, mode):
    """A retained fourth Z direction is fitted only to GEF residuals."""
    raw = matrix(spec["z"], (np.asarray(z)-47)/24)
    coefficient = np.asarray(spec["z_coeff"])
    if mode == "atoms":
        # Keep the dictionary itself; conditioning in the target solver is only numerical.
        return np.eye(raw.shape[1])
    if mode == "combined": return coefficient
    if mode != "retained4": raise ValueError(mode)
    bank = coefficient.copy()
    while bank.shape[1] < 4:
        f = raw@bank
        residual = y.T-f@np.linalg.lstsq(f, y.T, rcond=1e-11)[0]
        projection = raw@np.linalg.lstsq(raw, residual, rcond=1e-11)[0]
        u, s, _ = np.linalg.svd(projection, full_matrices=False)
        extra = np.linalg.lstsq(raw, u[:, 0]*np.sqrt(len(z)), rcond=1e-11)[0]
        bank = np.column_stack([bank, extra])
    return bank


def design(model, ze, components=False):
    spec = model["source"]
    phi = matrix(spec["z"], (ze[:, 0]-47)/24)
    g = energy(spec["energy_family"], ze[:, 1], np.asarray(spec["energy_parameters"]))
    bank = np.asarray(model["z_bank"])
    rest, osc = groups(spec)
    if model["bank_mode"] == "atoms":
        # Each raw Z basis already has its independent E weights; group only for attribution.
        first = np.zeros_like(phi); second = np.zeros_like(phi)
        first[:, rest], second[:, osc] = phi[:, rest], phi[:, osc]
    else:
        a, b = phi[:, rest]@bank[rest], phi[:, osc]@bank[osc]
        first, second = np.column_stack([a, np.zeros_like(b)]), np.column_stack([np.zeros_like(a), b])
    def outer(f): return np.einsum("ni,nj->nij", f, g).reshape(len(ze), -1)
    return (outer(first), outer(second)) if components else outer(first+second)


def target_predict(model, ze):
    return design(model, ze)@np.asarray(model["weights"])


def target_components(model, ze):
    rest, osc = design(model, ze, True); w = np.asarray(model["weights"])
    return rest@w, osc@w


def fit_target(spec, bank, mode, ze, y, dense, smooth=0.):
    model = dict(format="direct_grouped_target_v1", output="identity", source=copy.deepcopy(spec),
        source_digest=digest(spec), z_bank=bank.tolist(), bank_mode=mode)
    d, dc = design(model, ze), design(model, dense)
    transform = condition_columns(dc); a, ac = d@transform, dc@transform
    s = np.linalg.svd(a, compute_uv=False); rank = int(np.sum(s > s[0]*1e-10))
    ne, nz = len(np.unique(dense[:, 1])), len(np.unique(dense[:, 0]))
    left, right = [a/(20*np.sqrt(len(y)))], [np.asarray(y)/(20*np.sqrt(len(y)))]
    if smooth:
        factor = np.sqrt(smooth/((ne-2)*nz))*(ne-1)**2/20
        left.append(factor*np.diff(ac.reshape(ne, nz, -1), n=2, axis=0).reshape(-1, ac.shape[1]))
        right.append(np.zeros((ne-2)*nz))
    left, right = np.vstack(left), np.concatenate(right)
    v = np.linalg.lstsq(left, right, rcond=1e-11)[0]; residual = left@v-right
    model["weights"] = (transform@v).tolist()
    return model, dict(objective=float(residual@residual), smooth=smooth,
        rmse=float(np.sqrt(np.mean((target_predict(model, ze)-y)**2))),
        nominal_weights=d.shape[1], dense_rank=ac.shape[1], target_rank=rank, invisible=ac.shape[1]-rank,
        normal_equation_max_abs=float(np.abs(left.T@residual).max()), success=True,
        solver="Global linear least squares, direct yield; no clipping or positivity transform")
