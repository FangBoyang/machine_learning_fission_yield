"""Regroup immutable source atoms before their Z/E readout.

The exploratory near-period-two group contains complete atom pairs, not a
new parity input. At equal readouts this is exactly the original formula.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .product_symbolic import matrix
from .frozen_product_transfer import digest


def column_groups(spec, oscillatory_terms):
    terms = tuple(oscillatory_terms)
    if len(set(terms)) != len(terms) or any(i < 0 or i >= len(spec["z"]) for i in terms):
        raise ValueError("Invalid source atom indices")
    selected, offset = [], 0
    for i, atom in enumerate(spec["z"]):
        width = len(atom["trees"])
        if i in terms:
            selected.extend(range(offset, offset + width))
        offset += width
    if not selected or len(selected) == offset:
        raise ValueError("Both atom groups must be nonempty")
    return np.array([i for i in range(offset) if i not in selected]), np.array(selected)


def factors(spec, ze, oscillatory_terms=(4, 6, 12), mode="grouped"):
    ze = np.asarray(ze, float)
    phi = matrix(spec["z"], (ze[:, 0] - 47) / 24)
    a = np.asarray(spec["z_coeff"])
    g = matrix(spec["e"], (ze[:, 1] - 7) / 7) @ np.asarray(spec["e_coeff"])
    if mode == "shared":
        return phi @ a, g
    if mode != "grouped":
        raise ValueError(mode)
    rest, oscillatory = column_groups(spec, oscillatory_terms)
    return np.column_stack([phi[:, rest] @ a[rest], phi[:, oscillatory] @ a[oscillatory]]), g


def design(spec, ze, oscillatory_terms=(4, 6, 12), mode="grouped"):
    f, g = factors(spec, ze, oscillatory_terms, mode)
    return np.einsum("ni,nj->nij", f, g).reshape(len(f), -1)


def initial_weights(rank, mode):
    return np.eye(rank) if mode == "shared" else np.vstack([np.eye(rank), np.eye(rank)])


def grid(energies, charges=np.arange(23, 72)):
    ee, zz = np.meshgrid(energies, charges, indexing="ij")
    return np.column_stack([zz.ravel(), ee.ravel()])


class GroupedReadout:
    def __init__(self, spec, weights=None, terms=(4, 6, 12), mode="grouped"):
        self.spec = copy.deepcopy(spec)
        self.terms, self.mode = tuple(terms), mode
        column_groups(self.spec, self.terms)
        self.weights = np.array(initial_weights(spec["rank"], mode) if weights is None else weights,
                                dtype=float, copy=True)
        expected = (spec["rank"] * (2 if mode == "grouped" else 1), spec["rank"])
        if self.weights.shape != expected:
            raise ValueError(f"Expected readout {expected}, got {self.weights.shape}")

    def latent(self, ze):
        return design(self.spec, ze, self.terms, self.mode) @ self.weights.ravel()

    def __call__(self, ze):
        return self.latent(ze) ** 2

    def export(self):
        return dict(format="grouped_immutable_product_v1", source_formula=copy.deepcopy(self.spec),
                    source_digest=digest(self.spec), oscillatory_term_indices=list(self.terms),
                    mode=self.mode, external_weights=self.weights.tolist(),
                    grouping_meaning="Exploratory near-period-two atom group, not a unique physical decomposition")

    @classmethod
    def from_export(cls, obj):
        if digest(obj["source_formula"]) != obj["source_digest"]:
            raise ValueError("Source formula digest mismatch")
        return cls(obj["source_formula"], obj["external_weights"],
                   obj["oscillatory_term_indices"], obj["mode"])


class Objective:
    """Exact residual/Jacobian in physical readout coordinates."""
    def __init__(self, spec, ze, y, terms=(4, 6, 12), mode="grouped", smooth=0., n_energy=29):
        self.y = np.asarray(y, float)
        if not np.isfinite(self.y).all() or np.any(self.y < 0) or smooth < 0:
            raise ValueError("Nonnegative finite labels and smoothing required")
        self.d = design(spec, ze, terms, mode)
        charges = np.unique(np.asarray(ze)[:, 0])
        self.dense_coordinates = grid(np.linspace(0., 14., n_energy), charges)
        self.dc = design(spec, self.dense_coordinates, terms, mode)
        self.ne, self.nz, self.smooth = n_energy, len(charges), float(smooth)
        self.history = []

    def evaluate(self, weights):
        s = self.d @ weights
        n = len(s)
        residual = [(s*s-self.y)/(20*np.sqrt(n)), (s-np.sqrt(self.y))/np.sqrt(20*n)]
        jac = [2*s[:, None]*self.d/(20*np.sqrt(n)), self.d/np.sqrt(20*n)]
        if self.smooth:
            sc = self.dc @ weights
            yc = sc.reshape(self.ne, self.nz)**2
            yj = (2*sc[:, None]*self.dc).reshape(self.ne, self.nz, -1)
            factor = np.sqrt(self.smooth/((self.ne-2)*self.nz))*(self.ne-1)**2/20
            residual.append((factor*np.diff(yc, n=2, axis=0)).ravel())
            jac.append((factor*np.diff(yj, n=2, axis=0)).reshape(-1, self.d.shape[1]))
        return np.concatenate(residual), np.vstack(jac)


def coordinate_transform(dense_design, rtol=1e-12):
    """Invertible full-domain conditioning; no labeled null directions discarded."""
    norms = np.linalg.norm(dense_design, axis=0)
    if np.any(norms == 0):
        raise ValueError("A source group is exactly zero")
    scaled = dense_design/norms
    _, singular, vt = np.linalg.svd(scaled, full_matrices=False)
    rank = int(np.sum(singular > singular[0]*rtol))
    if rank != dense_design.shape[1]:
        raise ValueError("Dense-domain readout is rank deficient; investigate before fitting")
    transform = (vt.T/singular)/norms[:, None]*np.sqrt(len(dense_design))
    return transform, dict(dense_rank=rank, scaled_condition=float(singular[0]/singular[-1]),
                           dense_singular_values=singular.tolist())


def fit(spec, ze, y, mode="grouped", terms=(4, 6, 12), smooth=0., seed=0,
        max_nfev=2000, progress=None):
    source_digest = digest(spec)
    objective = Objective(spec, ze, y, terms, mode, smooth)
    transform, conditioning = coordinate_transform(objective.dc)
    w0 = initial_weights(spec["rank"], mode).ravel()
    target_map = objective.d @ transform
    _, singular, vt = np.linalg.svd(target_map, full_matrices=True)
    visible = int(np.sum(singular > singular[0]*1e-11))
    observable, invisible = vt[:visible].T, vt[visible:].T
    if seed == 0:
        initial = np.zeros(len(w0))
    else:
        initial = np.linalg.lstsq(target_map, np.sqrt(y)-objective.d@w0, rcond=1e-11)[0]
        rng = np.random.default_rng(seed)
        initial += rng.normal(0, .02*np.sqrt(20), len(w0))
    # Point-only labels cannot choose the target-invisible component. Preserve
    # each explicitly saved start's value; the nonzero starts perturb it.
    # Smoothing runs optimize ALL dense-domain directions, including these.
    active = np.eye(len(w0)) if smooth else observable
    offset = np.zeros(len(w0)) if smooth else invisible @ (invisible.T @ initial)
    x0 = active.T @ initial
    physical_map = transform @ active
    physical_offset = w0 + transform @ offset
    cached = [None, None, None]
    history = []

    def evaluate(x):
        if cached[0] is None or not np.array_equal(x, cached[0]):
            residual, jac = objective.evaluate(physical_offset+physical_map@x)
            cached[:] = [x.copy(), residual, jac @ physical_map]
            history.append(dict(evaluation=len(history)+1, objective=float(residual@residual)))
            if progress and len(history) % 100 == 0:
                progress(history[-1])
        return cached[1], cached[2]

    result = least_squares(lambda x: evaluate(x)[0], x0,
                           jac=lambda x: evaluate(x)[1], method="trf", x_scale=1.,
                           max_nfev=max_nfev, ftol=1e-11, xtol=1e-11, gtol=1e-10)
    weights = physical_offset + physical_map @ result.x
    eta = offset + active @ result.x
    pred = (objective.d @ weights)**2
    residual, _ = objective.evaluate(weights)
    point_loss = float(residual[:2*len(y)] @ residual[:2*len(y)])
    assert digest(spec) == source_digest
    info = dict(mode=mode, smooth=smooth, seed=seed, parameters=len(w0),
                optimized_directions=active.shape[1], target_design_rank=visible,
                target_invisible_directions=len(w0)-visible,
                point_only_null_rule="retain each explicitly saved starting value; randomized for seeds 1/2",
                all_directions_optimized_with_smoothing=bool(smooth),
                initial_null_norm=float(np.linalg.norm(invisible.T@initial)),
                final_null_norm=float(np.linalg.norm(invisible.T@eta)),
                null_change_norm=float(np.linalg.norm(invisible.T@(eta-initial))),
                success=bool(result.success), status=int(result.status), message=str(result.message),
                nfev=int(result.nfev), njev=int(result.njev), optimality=float(result.optimality),
                objective=float(residual@residual), point_objective=point_loss,
                smooth_penalty=float(residual@residual-point_loss),
                rmse=float(np.sqrt(np.mean((pred-y)**2))),
                latent_min=float((objective.d@weights).min()),
                max_abs_weight=float(np.max(np.abs(weights))), conditioning=conditioning)
    initial_record = dict(conditioned_coordinates=initial.tolist(),
                          physical_weights=(w0+transform@initial).reshape(-1, spec["rank"]).tolist(),
                          source_digest=source_digest)
    return weights.reshape(-1, spec["rank"]), info, history, initial_record


def write_numpy_export(folder, model_spec, source_numpy):
    folder = Path(folder)
    (folder/"formula.json").write_text(json.dumps(model_spec["source_formula"], indent=2), encoding="utf-8")
    text = Path(source_numpy).read_text(encoding="utf-8")
    rest, oscillatory = column_groups(model_spec["source_formula"], model_spec["oscillatory_term_indices"])
    text += "\nREST_COLUMNS = " + repr(rest.tolist())
    text += "\nOSC_COLUMNS = " + repr(oscillatory.tolist())
    text += "\nREADOUT_MODE = " + repr(model_spec["mode"])
    text += "\nREADOUT = np.array(" + repr(model_spec["external_weights"]) + ")\n"
    text += '''
def grouped_latent_ze(z, e):
    z, e = np.broadcast_arrays(z, e)
    phi = matrix(SPEC["z"], (z.ravel()-47)/24)
    coeff = np.asarray(SPEC["z_coeff"])
    g = matrix(SPEC["e"], (e.ravel()-7)/7) @ np.asarray(SPEC["e_coeff"])
    if READOUT_MODE == "shared":
        f = phi @ coeff
    else:
        f = np.column_stack([phi[:, REST_COLUMNS] @ coeff[REST_COLUMNS],
                             phi[:, OSC_COLUMNS] @ coeff[OSC_COLUMNS]])
    return np.sum((f @ READOUT)*g, axis=1).reshape(z.shape)

def grouped_yield_ze(z, e):
    return grouped_latent_ze(z, e)**2
'''
    (folder/"formula_numpy.py").write_text(text, encoding="utf-8")
