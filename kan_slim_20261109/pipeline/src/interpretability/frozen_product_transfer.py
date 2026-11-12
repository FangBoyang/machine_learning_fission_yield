"""Target readout over an immutable, completely analytic stage-one bank.

Y = [f(Z)^T W g(E)]^2. Only W is target-fitted; no input transforms or
parameters inside the four f and four g functions may change.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
from scipy.optimize import least_squares
import torch
from torch import nn

from .product_symbolic import SymbolicProduct, matrix, tensor


def digest(spec):
    return hashlib.sha256(json.dumps(
        spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def factors_numpy(spec, ze):
    ze = np.asarray(ze, float)
    f = matrix(spec["z"], (ze[:, 0]-47)/24) @ np.asarray(spec["z_coeff"])
    g = matrix(spec["e"], (ze[:, 1]-7)/7) @ np.asarray(spec["e_coeff"])
    return f, g


def design_numpy(spec, ze):
    f, g = factors_numpy(spec, ze)
    return np.einsum("ni,nj->nij", f, g).reshape(len(f), -1)


def predict_numpy(spec, weights, ze):
    return (design_numpy(spec, ze) @ np.asarray(weights).ravel())**2


def observable_space(design, rtol=1e-11):
    """Fit only directions visible at the labeled coordinates.

    Exact null directions retain source initialization W=I. Weak, nonzero
    directions are NOT truncated away or silently regularized.
    """
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    rank = int(np.sum(s > rtol*s[0]))
    return u[:, :rank], s[:rank], vt[:rank].T, dict(
        nominal_weights=design.shape[1], identifiable_rank=rank,
        frozen_null_directions=design.shape[1]-rank,
        singular_values=s.tolist(), rank_relative_tolerance=rtol,
        nonzero_condition_number=float(s[0]/s[rank-1]))


def fit_readout(spec, ze, y, seed=0, anchor=0., max_nfev=2000):
    """Full-data point/root loss, optionally with a declared source-W anchor.

    The signed root term chooses the positive latent-amplitude branch, as in
    stage one. It does not introduce any energy/parity/normalization targets.
    Residual scaling makes the objective MSE(Y/20) + MSE(S/sqrt(20)).
    `anchor` adds lambda*mean((W-I)**2), with no generated yield labels.
    """
    y = np.asarray(y, float)
    if not np.isfinite(y).all() or np.min(y) < 0:
        raise ValueError("Finite nonnegative labels required")
    design = design_numpy(spec, ze)
    u, s, basis, info = observable_space(design)
    source_weights = np.eye(spec["rank"]).ravel()
    source_latent = design @ source_weights
    root_y = np.sqrt(y)
    n, scale = len(y), 20.
    # eta are orthogonal observable latent coordinates, not changed edge inputs.
    if seed == 0:
        initial = np.zeros(len(s))
        start = "exact source W=I"
    else:
        rng = np.random.default_rng(seed)
        initial = u.T @ (root_y-source_latent)
        initial += rng.normal(0., .03*np.sqrt(scale), len(s))
        start = "root least-squares projection plus small seeded perturbation"
    history = []
    penalty = np.sqrt(anchor/design.shape[1])/s

    def residual(eta):
        latent = source_latent + u @ eta
        parts = [(latent**2-y)/(scale*np.sqrt(n)),
                 (latent-root_y)/np.sqrt(scale*n)]
        if anchor:
            parts.append(penalty*eta)
        result = np.concatenate(parts)
        history.append(dict(evaluation=len(history)+1,
                            objective=float(result @ result)))
        return result

    def jacobian(eta):
        latent = source_latent + u @ eta
        parts = [2*latent[:, None]*u/(scale*np.sqrt(n)),
                 u/np.sqrt(scale*n)]
        if anchor:
            parts.append(np.diag(penalty))
        return np.vstack(parts)

    fit = least_squares(residual, initial, jac=jacobian, method="trf",
                        max_nfev=max_nfev, ftol=1e-12, xtol=1e-12,
                        gtol=1e-12, x_scale="jac")
    delta = basis @ (fit.x/s)
    weights = (source_weights+delta).reshape(spec["rank"], spec["rank"])
    pred = predict_numpy(spec, weights, ze)
    info.update(seed=seed, anchor=float(anchor), scale=scale, start=start,
                status=int(fit.status), success=bool(fit.success),
                message=fit.message, nfev=fit.nfev, njev=fit.njev,
                optimality=float(fit.optimality), objective=float(2*fit.cost),
                fit_rmse=float(np.sqrt(np.mean((pred-y)**2))),
                max_abs_weight=float(abs(weights).max()),
                weight_change_norm=float(np.linalg.norm(delta)),
                null_update_norm=float(np.linalg.norm(delta-basis@(basis.T@delta))),
                latent_min=float((design@weights.ravel()).min()),
                target_rows=n, target_holdout_rows=0)
    return weights, info, history


class FrozenProductReadout(nn.Module):
    def __init__(self, source_spec, weights=None):
        super().__init__()
        self.bank = SymbolicProduct.frozen_bank(copy.deepcopy(source_spec))
        if weights is None:
            weights = np.eye(self.bank.rank)
        self.weights = nn.Parameter(tensor(weights).clone().contiguous())

    def latent(self, ze):
        f, g = self.bank.factors(ze)
        return ((f @ self.weights)*g).sum(-1)

    def forward(self, ze):
        return self.latent(ze).square()

    def export(self):
        bank = self.bank.export()
        return dict(format="frozen_analytic_product_readout_v1",
                    source_formula=bank, source_digest=digest(bank),
                    external_weights=self.weights.detach().tolist(),
                    expression="Y=(f(Z)^T W g(E))^2",
                    internal_functions_frozen=True)

    @classmethod
    def from_export(cls, obj):
        if digest(obj["source_formula"]) != obj["source_digest"]:
            raise ValueError("Frozen source bank digest mismatch")
        return cls(obj["source_formula"], obj["external_weights"])
