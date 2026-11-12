"""Two-dimensional local energy spans and source-only sparse-anchor training."""
from __future__ import annotations
import copy
import numpy as np
from scipy.optimize import least_squares
from .product_symbolic import matrix
from .separable_exploration import condition_columns
from .source_complexity import energy_geometry


def energy(family, energies, p):
    e = np.asarray(energies)
    if np.any(e < -1e-6) or np.any(e > 4.000001):
        raise ValueError("Local model is defined only on 0--4 MeV")
    u = e / 4.
    one = np.ones_like(u, dtype=np.result_type(p, float))
    if family == "linear":
        return np.column_stack([one, u])
    if family == "exponential":
        return np.column_stack([one, -np.expm1(-np.exp(p[0])*u)])
    if family == "rational":
        return np.column_stack([one, u/(1+np.exp(p[0])*u)])
    if family == "tanh":
        return np.column_stack([one, np.tanh((u-p[0])/np.exp(p[1]))])
    if family == "free4":
        h = np.tanh((2*u-1)[:, None]*p[:4]+p[4:8])
        return h@p[8:].reshape(4, 2)
    raise ValueError(family)


def energy_jac(family, e, p):
    g = energy(family, e, p)
    j = np.empty(g.shape+(len(p),))
    for k in range(len(p)):
        v = np.asarray(p, complex).copy()
        v[k] += 1e-25j
        j[:, :, k] = energy(family, e, v).imag/1e-25
    return g, j


def mapping(family, e, anchors, p, jac=False):
    if not jac:
        return energy(family, e, p)@np.linalg.inv(energy(family, anchors, p))
    g, j = energy_jac(family, e, p)
    a, ja = energy_jac(family, anchors, p)
    inv = np.linalg.inv(a)
    k = g@inv
    dk = np.einsum("eip,ij->ejp", j-np.einsum("ea,aip->eip", k, ja), inv)
    return k, dk


def layout(family):
    if family == "linear":
        return np.empty(0), np.empty(0), [np.empty(0)]
    if family in ("exponential", "rational"):
        return np.array([-4.]), np.array([4.]), [np.array([x]) for x in [-1., 1., 3.]]
    if family == "tanh":
        return np.array([-.5, np.log(.03)]), np.array([1.5, np.log(3.)]), [
            np.array([c, np.log(w)]) for c, w in [(.1, .2), (.5, .6), (.9, .3)]]
    if family == "free4":
        return np.full(16, -6.), np.full(16, 6.), [
            np.random.default_rng(seed).normal(0, .7, 16) for seed in [21, 53]]
    raise ValueError(family)


def loss_blocks(s, y, derivative):
    n = y.size
    s, y = s.ravel(), y.ravel()
    return (np.r_[(s*s-y)/(20*np.sqrt(n)), (s-np.sqrt(y))/np.sqrt(20*n)],
            np.vstack([2*s[:, None]*derivative/(20*np.sqrt(n)), derivative/np.sqrt(20*n)]))


class Objective:
    def __init__(self, phi, e, y, family, anchors, stability=0., sparse_task=0.):
        self.phi, self.e, self.y = np.asarray(phi), np.asarray(e), np.asarray(y)
        self.family, self.anchors = family, np.asarray(anchors)
        self.stability, self.sparse_task = stability, sparse_task
        self.nc = phi.shape[1]*2

    def evaluate(self, v):
        c, p = v[:self.nc].reshape(-1, 2), v[self.nc:]
        g, dg = energy_jac(self.family, self.e, p)
        f = self.phi@c
        s = g@f.T
        jc = np.einsum("zi,ej->ezij", self.phi, g).reshape(self.y.size, self.nc)
        jp = np.einsum("ejk,zj->ezk", dg, f).reshape(self.y.size, len(p))
        residual, derivative = loss_blocks(s, self.y, np.column_stack([jc, jp]))
        rs, js = [residual], [derivative]
        if self.sparse_task:
            k, dk = mapping(self.family, self.e[2:], self.e[:2], p, True)
            roots = np.sqrt(self.y[:2])
            prediction = k@roots
            dj = np.einsum("eak,az->ezk", dk, roots).reshape(prediction.size, len(p))
            tr, tj = loss_blocks(prediction, self.y[2:],
                                 np.column_stack([np.zeros((prediction.size, self.nc)), dj]))
            rs.append(np.sqrt(self.sparse_task)*tr)
            js.append(np.sqrt(self.sparse_task)*tj)
        if self.stability:
            k, dk = mapping(self.family, np.linspace(0, 4, 41), self.anchors, p, True)
            factor = np.sqrt(self.stability/k.size)
            rs.append(factor*k.ravel())
            js.append(factor*np.column_stack([np.zeros((k.size, self.nc)), dk.reshape(k.size, len(p))]))
        return np.concatenate(rs), np.vstack(js)


def fit(z_atoms, z, e, y, family, anchors, stability=0., sparse_task=0., budget=2000):
    raw = matrix(z_atoms, (np.asarray(z)-47)/24)
    transform = condition_columns(raw)
    phi = raw@transform
    obj = Objective(phi, e, y, family, anchors, stability, sparse_task)
    lower, upper, starts = layout(family)
    root_coef = np.linalg.lstsq(phi, np.sqrt(y).T, rcond=1e-11)[0]
    records, best = [], None
    for index, p in enumerate(starts):
        def projected(p0):
            c0 = np.linalg.lstsq(energy(family, e, p0), root_coef.T, rcond=1e-11)[0].T
            return np.r_[c0.ravel(), p0]
        if len(p):
            pre = least_squares(lambda pp: obj.evaluate(projected(pp))[0], p,
                                bounds=(lower, upper), max_nfev=200,
                                ftol=1e-9, xtol=1e-9, gtol=1e-9)
            p = pre.x
        initial = projected(p)
        bounds = (np.r_[np.full(obj.nc, -np.inf), lower], np.r_[np.full(obj.nc, np.inf), upper])
        cache = [None, None]
        def calculate(v):
            if cache[0] is None or not np.array_equal(cache[0], v):
                cache[:] = [v.copy(), obj.evaluate(v)]
            return cache[1]
        result = least_squares(lambda v: calculate(v)[0], initial, jac=lambda v: calculate(v)[1],
                               bounds=bounds, x_scale="jac", max_nfev=budget,
                               ftol=1e-9, xtol=1e-9, gtol=1e-9)
        records.append(dict(start=index, success=bool(result.success), nfev=int(result.nfev),
                            objective=float(2*result.cost), optimality=float(result.optimality)))
        if best is None or result.cost < best.cost:
            best = result
    coeff = transform@best.x[:obj.nc].reshape(-1, 2)
    p = best.x[obj.nc:]
    spec = dict(format="local_energy_source_v1", domain=[0., 4.], z=copy.deepcopy(z_atoms),
        z_coeff=coeff.tolist(), energy_family=family, energy_parameters=p.tolist(),
        source_stability=stability, sparse_task_weight=sparse_task, target_anchors=list(anchors))
    prediction = (energy(family, e, p)@(raw@coeff).T)**2
    geometry = energy_geometry(energy(family, np.linspace(0, 4, 401), p), energy(family, anchors, p))
    sparse = (mapping(family, e[2:], e[:2], p)@np.sqrt(y[:2]))**2
    info = dict(success=bool(best.success), nfev=int(best.nfev), optimality=float(best.optimality),
        starts=records, source_rmse=float(np.sqrt(np.mean((prediction-y)**2))),
        sparse_source_query_rmse=float(np.sqrt(np.mean((sparse-y[2:])**2))),
        objective=float(2*best.cost), amplification=geometry["max_identifiable_l2_gain"],
        invisible=geometry["invisible_directions"], geometry=geometry,
        fitted_constants=sum(len(a["parameters"]) for a in z_atoms)+coeff.size+len(p),
        z_basis=raw.shape[1], e_parameters=len(p), source_z_shapes_frozen=True)
    return spec, info


def source_predict(spec, ze):
    phi = matrix(spec["z"], (ze[:, 0]-47)/24)
    g = energy(spec["energy_family"], ze[:, 1], np.asarray(spec["energy_parameters"]))
    return np.sum((phi@np.asarray(spec["z_coeff"]))*g, axis=1)**2


def design(spec, bank, ze):
    phi = matrix(spec["z"], (ze[:, 0]-47)/24)@bank
    g = energy(spec["energy_family"], ze[:, 1], np.asarray(spec["energy_parameters"]))
    return np.einsum("ni,nj->nij", phi, g).reshape(len(ze), -1)


def target_predict(model, ze):
    return (design(model["source"], np.asarray(model["z_bank"]), ze)@np.asarray(model["weights"]))**2


def fit_target(spec, z, ze, y, seed=0):
    bank = condition_columns(matrix(spec["z"], (np.asarray(z)-47)/24))
    dm = design(spec, bank, ze)
    transform = condition_columns(dm)
    a = dm@transform
    # Independent dense check prevents a target-only SVD from hiding null modes.
    ez, zz = np.meshgrid(np.linspace(0, 4, 81), z, indexing="ij")
    dense = design(spec, bank, np.column_stack([zz.ravel(), ez.ravel()]))
    dr, ar = np.linalg.matrix_rank(dense), np.linalg.matrix_rank(dm)
    if dr != ar or ar != dm.shape[1]:
        raise ValueError("Local target still has an unobserved energy direction")
    initial = np.linalg.lstsq(a, np.sqrt(y), rcond=1e-11)[0]
    if seed:
        initial += np.random.default_rng(seed).normal(0, .03, initial.size)
    def calc(v):
        return loss_blocks(a@v, y, a)
    result = least_squares(lambda v: calc(v)[0], initial, jac=lambda v: calc(v)[1],
        max_nfev=1000, ftol=1e-11, xtol=1e-11, gtol=1e-10)
    model = dict(format="local_energy_target_v1", domain=[0., 4.], source=copy.deepcopy(spec),
                 z_bank=bank.tolist(), weights=(transform@result.x).tolist())
    return model, dict(success=bool(result.success), nfev=int(result.nfev), objective=float(2*result.cost),
        nominal_weights=dm.shape[1], target_rank=int(ar), dense_rank=int(dr), invisible=0, seed=seed)
