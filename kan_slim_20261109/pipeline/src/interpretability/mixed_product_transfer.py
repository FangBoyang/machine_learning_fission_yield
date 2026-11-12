"""Small mixed edges: immutable learned GEF functions plus trainable tanh.

No source-weight anchoring, invisible-direction anchoring, parity feature, or
normalization is used. Optional energy curvature is an explicit generic prior.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import torch
from torch import nn

from .product_symbolic import SymbolicProduct, tensor
from .frozen_product_transfer import factors_numpy, digest

BLOCKS = ["az", "bz", "kz", "cz", "ae", "be", "ke", "ce"]


def unpack(p, rank=4):
    out = {"W": p[:rank*rank].reshape(rank, rank)}
    for j, name in enumerate(BLOCKS):
        out[name] = p[rank*rank+j*rank:rank*rank+(j+1)*rank]
    return out


def coordinates(ze):
    ze = np.asarray(ze, float)
    return (ze[:, 0:1]-47)/24, (ze[:, 1:2]-7)/7


def latent_jacobian(p, ze, frozen_factors, rank=4):
    """Exact Jacobian with respect to the 48 external/new-edge constants."""
    v = unpack(p, rank)
    x, t = coordinates(ze)
    f0, g0 = frozen_factors
    tz = np.tanh(x*v["kz"]+v["cz"])
    te = np.tanh(t*v["ke"]+v["ce"])
    f = f0*v["az"]+tz*v["bz"]
    g = g0*v["ae"]+te*v["be"]
    fg = f @ v["W"]
    gf = g @ v["W"].T
    latent = np.sum(fg*g, axis=1)
    jac = np.concatenate([
        np.einsum("ni,nj->nij", f, g).reshape(len(ze), -1),
        gf*f0, gf*tz, gf*v["bz"]*(1-tz**2)*x, gf*v["bz"]*(1-tz**2),
        fg*g0, fg*te, fg*v["be"]*(1-te**2)*t, fg*v["be"]*(1-te**2)
    ], axis=1)
    return latent, jac


def numpy_predict(spec, p, ze):
    latent, _ = latent_jacobian(np.asarray(p), ze, factors_numpy(spec, ze), spec["rank"])
    return latent**2


def initialize(seed, source_weight=1., rank=4):
    rng = np.random.default_rng(seed)
    p = np.zeros(rank*rank+8*rank)
    v = unpack(p, rank)
    v["W"][:] = np.eye(rank)
    v["az"][:] = source_weight
    v["ae"][:] = source_weight
    amplitude = .08 if source_weight else 1.
    v["bz"][:] = rng.normal(0., amplitude, rank)
    v["be"][:] = rng.normal(0., amplitude, rank)
    v["kz"][:] = rng.uniform(2., 8., rank)
    v["ke"][:] = rng.uniform(.7, 2., rank)
    # Spread across the normalized domain, with randomized positions.
    # No physical peak, period, parity, or energy cutoff is supplied.
    zcenters = np.linspace(-.75, .75, rank)+rng.uniform(-.1, .1, rank)
    ecenters = np.linspace(-.75, .75, rank)+rng.uniform(-.1, .1, rank)
    v["cz"][:] = -v["kz"]*zcenters
    v["ce"][:] = -v["ke"]*ecenters
    return p


def bounds(rank=4):
    lo = np.full(rank*rank+8*rank, -np.inf)
    hi = np.full_like(lo, np.inf)
    l, h = unpack(lo, rank), unpack(hi, rank)
    for key in ["kz", "ke"]:
        l[key][:], h[key][:] = .05, 40.
    for key in ["cz", "ce"]:
        l[key][:], h[key][:] = -40., 40.
    return lo, hi


GAUGE_BLOCKS = ["theta_z", "kz", "cz", "theta_e", "ke", "ce"]


def gauge_unpack(q, rank=4):
    v = {"W": q[:rank*rank].reshape(rank, rank)}
    for j, name in enumerate(GAUGE_BLOCKS):
        v[name] = q[rank*rank+j*rank:rank*rank+(j+1)*rank]
    return v


def to_gauge(p, rank=4):
    """Remove eight redundant edge-amplitude scalings without changing Y."""
    v = unpack(np.asarray(p), rank)
    q = np.zeros(rank*rank+6*rank)
    w = gauge_unpack(q, rank)
    rz, re = np.hypot(v["az"], v["bz"]), np.hypot(v["ae"], v["be"])
    w["W"][:] = rz[:, None]*v["W"]*re[None, :]
    w["theta_z"][:] = np.arctan2(v["bz"], v["az"])
    w["theta_e"][:] = np.arctan2(v["be"], v["ae"])
    for key in ["kz", "cz", "ke", "ce"]:
        w[key][:] = v[key]
    return q


def from_gauge(q, rank=4):
    w = gauge_unpack(np.asarray(q), rank)
    p = np.zeros(rank*rank+8*rank)
    v = unpack(p, rank)
    v["W"][:] = w["W"]
    v["az"][:], v["bz"][:] = np.cos(w["theta_z"]), np.sin(w["theta_z"])
    v["ae"][:], v["be"][:] = np.cos(w["theta_e"]), np.sin(w["theta_e"])
    for key in ["kz", "cz", "ke", "ce"]:
        v[key][:] = w[key]
    return p


def gauge_jacobian(jac, q, rank=4):
    w = gauge_unpack(q, rank)
    # Each row of the original Jacobian follows the original parameter order.
    offset = rank*rank
    blocks = {key: jac[:, offset+j*rank:offset+(j+1)*rank]
              for j, key in enumerate(BLOCKS)}
    ztheta = -np.sin(w["theta_z"])*blocks["az"]+np.cos(w["theta_z"])*blocks["bz"]
    etheta = -np.sin(w["theta_e"])*blocks["ae"]+np.cos(w["theta_e"])*blocks["be"]
    return np.concatenate([jac[:, :offset], ztheta, blocks["kz"], blocks["cz"],
                           etheta, blocks["ke"], blocks["ce"]], axis=1)


class MixedObjective:
    def __init__(self, source_spec, ze, y, smooth=0., n_energy=29):
        self.spec = copy.deepcopy(source_spec)
        self.ze, self.y = np.asarray(ze, float), np.asarray(y, float)
        if not np.isfinite(self.y).all() or self.y.min() < 0:
            raise ValueError("Finite nonnegative targets required")
        self.factors = factors_numpy(source_spec, ze)
        self.smooth = float(smooth)
        self.rank = source_spec["rank"]
        self.n_energy = n_energy
        self.smooth_ze = None
        if smooth:
            charges = np.sort(np.unique(self.ze[:, 0]))
            ee, zz = np.meshgrid(np.linspace(0, 14, n_energy), charges, indexing="ij")
            self.smooth_ze = np.column_stack([zz.ravel(), ee.ravel()])
            self.smooth_factors = factors_numpy(source_spec, self.smooth_ze)
            self.n_charge = len(charges)
        self.cached_p = None
        self.history = []

    def evaluate(self, p):
        if self.cached_p is not None and np.array_equal(p, self.cached_p):
            return self.cached_r, self.cached_j
        s, j = latent_jacobian(p, self.ze, self.factors, self.rank)
        n, scale = len(s), 20.
        r = [(s*s-self.y)/(scale*np.sqrt(n)),
             (s-np.sqrt(self.y))/np.sqrt(scale*n)]
        jac = [2*s[:, None]*j/(scale*np.sqrt(n)), j/np.sqrt(scale*n)]
        if self.smooth:
            sc, jc = latent_jacobian(p, self.smooth_ze, self.smooth_factors, self.rank)
            # Finite second differences in normalized energy e=E/14.
            # No GEF/reference yield is used as a smoothing target.
            yc = sc.reshape(self.n_energy, self.n_charge)**2
            yj = (2*sc[:, None]*jc).reshape(self.n_energy, self.n_charge, -1)
            factor = np.sqrt(self.smooth/((self.n_energy-2)*self.n_charge))
            factor *= (self.n_energy-1)**2/20.
            r.append((factor*np.diff(yc, n=2, axis=0)).ravel())
            jac.append((factor*np.diff(yj, n=2, axis=0)).reshape(-1, len(p)))
        self.cached_p = p.copy()
        self.cached_r, self.cached_j = np.concatenate(r), np.vstack(jac)
        self.history.append(dict(evaluation=len(self.history)+1,
                                 objective=float(self.cached_r@self.cached_r)))
        return self.cached_r, self.cached_j

    def fun(self, p):
        return self.evaluate(p)[0]

    def jac(self, p):
        return self.evaluate(p)[1]


def fit(spec, ze, y, seed=0, source_weight=1., smooth=0., max_nfev=2000,
        initial=None, progress=None):
    p0 = initialize(seed, source_weight, spec["rank"]) if initial is None else np.asarray(initial)
    objective = MixedObjective(spec, ze, y, smooth=smooth)
    last = [0]

    def fun(p):
        residual = objective.fun(p)
        count = len(objective.history)
        if progress and count >= last[0]+200:
            progress(objective.history[-1])
            last[0] = count
        return residual

    result = least_squares(fun, p0, jac=objective.jac, bounds=bounds(spec["rank"]),
                           method="trf", x_scale="jac", max_nfev=max_nfev,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    pred = numpy_predict(spec, result.x, ze)
    latent, _ = latent_jacobian(result.x, ze, objective.factors, spec["rank"])
    data_loss = np.mean(((pred-y)/20)**2)+np.mean(((latent-np.sqrt(y))/np.sqrt(20))**2)
    info = dict(seed=seed, initial_source_weight=source_weight, smooth=smooth,
                parameters=len(result.x), target_rows=len(y), heldout_rows=0,
                objective=float(2*result.cost), point_objective=float(data_loss),
                smooth_penalty=float(2*result.cost-data_loss),
                rmse=float(np.sqrt(np.mean((pred-y)**2))),
                success=bool(result.success), status=int(result.status),
                optimality=float(result.optimality), message=result.message,
                nfev=int(result.nfev), njev=int(result.njev),
                latent_min=float(latent.min()), max_parameter=float(abs(result.x).max()),
                active_bounds=int(np.count_nonzero(result.active_mask)),
                source_canonical_digest=digest(spec))
    return result.x, info, objective.history


def refine_gauged(spec, ze, y, initial, smooth=0., max_nfev=4000, progress=None):
    objective = MixedObjective(spec, ze, y, smooth=smooth)
    rank = spec["rank"]
    q0 = to_gauge(initial, rank)
    lower = np.full_like(q0, -np.inf)
    upper = np.full_like(q0, np.inf)
    lo, hi = gauge_unpack(lower, rank), gauge_unpack(upper, rank)
    for key in ["kz", "ke"]:
        lo[key][:], hi[key][:] = .05, 40.
    for key in ["cz", "ce"]:
        lo[key][:], hi[key][:] = -40., 40.
    last = [0]

    def fun(q):
        residual = objective.fun(from_gauge(q, rank))
        count = len(objective.history)
        if progress and count >= last[0]+500:
            progress(objective.history[-1]); last[0] = count
        return residual

    def jac(q):
        return gauge_jacobian(objective.jac(from_gauge(q, rank)), q, rank)

    result = least_squares(fun, q0, jac=jac, bounds=(lower, upper),
                           method="trf", x_scale="jac", max_nfev=max_nfev,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    p = from_gauge(result.x, rank)
    pred = numpy_predict(spec, p, ze)
    s, _ = latent_jacobian(p, ze, objective.factors, rank)
    data_loss = np.mean(((pred-y)/20)**2)+np.mean(((s-np.sqrt(y))/np.sqrt(20))**2)
    info = dict(parameters=48, independent_parameters=len(result.x), smooth=smooth,
                rmse=float(np.sqrt(np.mean((pred-y)**2))), objective=float(2*result.cost),
                point_objective=float(data_loss), smooth_penalty=float(2*result.cost-data_loss),
                success=bool(result.success), status=int(result.status), message=result.message,
                optimality=float(result.optimality), nfev=int(result.nfev), njev=int(result.njev),
                active_bounds=int(np.count_nonzero(result.active_mask)),
                max_parameter=float(abs(p).max()),
                gauge="a=cos(theta), b=sin(theta), absorbed edge radii into W; exact function-class equivalence")
    return p, result.x, info, objective.history


class MixedProduct(nn.Module):
    def __init__(self, source_spec, parameters):
        super().__init__()
        self.bank = SymbolicProduct.frozen_bank(copy.deepcopy(source_spec))
        self.parameters_flat = nn.Parameter(tensor(parameters).clone().contiguous())

    def latent(self, ze):
        v = unpack(self.parameters_flat, self.bank.rank)
        x, t = (ze[:, 0:1]-47)/24, (ze[:, 1:2]-7)/7
        f0, g0 = self.bank.factors(ze)
        f = f0*v["az"]+v["bz"]*torch.tanh(x*v["kz"]+v["cz"])
        g = g0*v["ae"]+v["be"]*torch.tanh(t*v["ke"]+v["ce"])
        return ((f @ v["W"])*g).sum(-1)

    def forward(self, ze):
        return self.latent(ze).square()

    def export(self):
        source = self.bank.export()
        return dict(format="mixed_frozen_gef_tanh_product_v1",
                    source_formula=source, source_digest=digest(source),
                    parameters=self.parameters_flat.detach().tolist(),
                    parameter_order=["W row major"]+BLOCKS,
                    edge="a*fixed_GEF(u)+b*tanh(k*u+c)",
                    expression="Y=(mixed_f(Z)^T W mixed_g(E))^2",
                    frozen_source_constants=187)

    @classmethod
    def from_export(cls, spec):
        if digest(spec["source_formula"]) != spec["source_digest"]:
            raise ValueError("Frozen formula digest mismatch")
        return cls(spec["source_formula"], spec["parameters"])


def write_numpy_export(folder, model_spec, source_numpy_path):
    folder = Path(folder)
    (folder/"formula.json").write_text(
        json.dumps(model_spec["source_formula"], indent=2), encoding="utf-8")
    text = Path(source_numpy_path).read_text(encoding="utf-8")
    text += "\nMIXED_PARAMETERS = np.array(" + repr(model_spec["parameters"]) + ")\n"
    text += """
def mixed_yield_ze(z,e):
    z,e=np.broadcast_arrays(z,e)
    p=MIXED_PARAMETERS
    rank=SPEC['rank']
    W=p[:rank*rank].reshape(rank,rank)
    az,bz,kz,cz,ae,be,ke,ce=p[rank*rank:].reshape(8,rank)
    f0,g0=factors_ze(z,e)
    f=f0*az+bz*np.tanh(((z-47)/24)[...,None]*kz+cz)
    g=g0*ae+be*np.tanh(((e-7)/7)[...,None]*ke+ce)
    return np.einsum('...i,ij,...j->...',f,W,g)**2
"""
    (folder/"formula_numpy.py").write_text(text, encoding="utf-8")
