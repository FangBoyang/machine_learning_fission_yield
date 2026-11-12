"""Direct-yield readout on the original frozen grouped GEF dictionary."""
from __future__ import annotations
import copy
import numpy as np
from .grouped_product_transfer import design, factors, grid, coordinate_transform, column_groups
from .frozen_product_transfer import digest
from .product_symbolic import matrix


class LinearGroupedReadout:
    def __init__(self, spec, weights, terms=(4, 6, 12), mode="grouped"):
        self.spec = copy.deepcopy(spec)
        self.terms, self.mode = tuple(terms), mode
        column_groups(spec, terms)
        self.weights = np.asarray(weights, dtype=float).copy()
        shape = (spec["rank"]*(2 if mode == "grouped" else 1), spec["rank"])
        if self.weights.shape != shape:
            raise ValueError(f"Expected weights of shape {shape}")

    def __call__(self, ze):
        return design(self.spec, ze, self.terms, self.mode)@self.weights.ravel()

    def components(self, ze):
        # Components refer to the same fixed atom partition even for shared weights.
        f, g = factors(self.spec, ze, self.terms, "grouped")
        r = self.spec["rank"]
        first = self.weights[:r]
        second = first if self.mode == "shared" else self.weights[r:]
        rest = np.einsum("ni,nj->nij", f[:, :r], g).reshape(len(ze), -1)@first.ravel()
        osc = np.einsum("ni,nj->nij", f[:, r:], g).reshape(len(ze), -1)@second.ravel()
        return rest, osc

    def export(self):
        return dict(format="linear_grouped_immutable_product_v1", output="identity",
            source_formula=copy.deepcopy(self.spec), source_digest=digest(self.spec),
            oscillatory_term_indices=list(self.terms), mode=self.mode,
            external_weights=self.weights.tolist(),
            source_output_note=("Original atom shapes retained; source mixing was recalibrated for direct yield"
                if self.spec.get("output") == "identity" else
                "Source was learned with a squared output; only its fixed factors are reused here"),
            grouping_meaning="Same near-period-two atom group as the original grouped version; signed additive components, not unique physical effects")

    @classmethod
    def from_export(cls, obj):
        if obj["format"] != "linear_grouped_immutable_product_v1" or obj["output"] != "identity":
            raise ValueError("Expected direct-yield grouped model")
        if digest(obj["source_formula"]) != obj["source_digest"]:
            raise ValueError("Source digest mismatch")
        return cls(obj["source_formula"], obj["external_weights"], obj["oscillatory_term_indices"], obj["mode"])


def fit(spec, ze, y, mode="grouped", terms=(4, 6, 12), smooth=0.):
    """Convex least squares; target-invisible directions are explicit at lambda=0.

    The unregularized result minimizes dense-domain RMS among point-loss minima.
    This is a declared numerical convention, not a data-identified interpolation.
    """
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).all() or smooth < 0:
        raise ValueError("Finite labels and nonnegative smoothing required")
    d = design(spec, ze, terms, mode)
    charges = np.unique(ze[:, 0])
    coords = grid(np.linspace(0, 14, 29), charges)
    dense = design(spec, coords, terms, mode)
    transform, geometry = coordinate_transform(dense)
    point = d@transform
    _, singular, vt = np.linalg.svd(point, full_matrices=True)
    target_rank = int(np.sum(singular > singular[0]*1e-11))
    null_basis = vt[target_rank:].T
    left, right = [point/(20*np.sqrt(len(y)))], [y/(20*np.sqrt(len(y)))]
    if smooth:
        curvature = np.diff((dense@transform).reshape(29, len(charges), -1), n=2, axis=0)
        factor = np.sqrt(smooth/(27*len(charges)))*28**2/20
        left.append(factor*curvature.reshape(-1, point.shape[1]))
        right.append(np.zeros(27*len(charges)))
    a, b = np.vstack(left), np.concatenate(right)
    v, _, augmented_rank, augmented_singular = np.linalg.lstsq(a, b, rcond=1e-12)
    w = transform@v
    residual = a@v-b
    prediction = d@w
    info = dict(mode=mode, smooth=smooth, parameters=d.shape[1],
        target_design_rank=target_rank, target_invisible_directions=d.shape[1]-target_rank,
        augmented_rank=int(augmented_rank), dense_rank=geometry["dense_rank"],
        objective=float(residual@residual), point_objective=float(np.mean(((prediction-y)/20)**2)),
        rmse=float(np.sqrt(np.mean((prediction-y)**2))),
        normal_equation_max_abs=float(np.abs(a.T@residual).max()),
        max_abs_weight=float(np.abs(w).max()),
        minimum_norm_rule="Minimum RMS of direct yield on the 29-energy domain grid when smooth=0",
        solver="Linear least squares via SVD; no nonlinear starts",
        finite=bool(np.isfinite(w).all()), conditioning=geometry,
        augmented_singular_values=augmented_singular.tolist())
    if null_basis.size:
        curve = dense@transform@null_basis[:, 0]
        rms = np.sqrt(np.mean(curve**2))
        null_weights = transform@null_basis[:, 0]/rms
        info["null_probe_anchor_max_abs"] = float(np.abs(d@null_weights).max())
        info["null_probe_domain_rms"] = float(np.sqrt(np.mean((dense@null_weights)**2)))
    else:
        null_weights = np.empty(0)
    return LinearGroupedReadout(spec, w.reshape(-1, spec["rank"]), terms, mode), info, null_weights


def recalibrate_source_mixing(spec, charges, energies, yields):
    """Exact least-squares rank-r source fit; keep every atom shape unchanged.

    Energy coordinates not seen by GEF are set to the minimum dense-grid RMS
    representative. This is a numerical convention, not an observed law.
    """
    charges, energies, yields = np.asarray(charges), np.asarray(energies), np.asarray(yields)
    phi = matrix(spec["z"], (charges-47)/24)
    psi = matrix(spec["e"], (energies-7)/7)
    dense = matrix(spec["e"], np.linspace(-1, 1, 281))
    # Match domain RMS before choosing an underdetermined energy representative.
    norms = np.linalg.norm(dense, axis=0)
    _, sd, vd = np.linalg.svd(dense/norms, full_matrices=False)
    keepd = sd > sd[0]*1e-11
    te = (vd[keepd].T/sd[keepd])/norms[:, None]*np.sqrt(len(dense))
    ue, se, ve = np.linalg.svd(psi@te, full_matrices=False)
    keepe = se > se[0]*1e-11
    ue = ue[:, keepe]
    e_lift = te@(ve[keepe].T/se[keepe])
    nz = np.linalg.norm(phi, axis=0)
    uz, sz, vz = np.linalg.svd(phi/nz, full_matrices=False)
    keepz = sz > sz[0]*1e-11
    uz = uz[:, keepz]
    z_lift = (vz[keepz].T/sz[keepz])/nz[:, None]
    coefficient = uz.T@yields.T@ue
    uc, sc, vc = np.linalg.svd(coefficient, full_matrices=False)
    rank = spec["rank"]
    if rank > min(coefficient.shape):
        raise ValueError("Too few independent source directions for requested rank")
    a = z_lift@(uc[:, :rank]*np.sqrt(sc[:rank]))
    b = e_lift@(vc[:rank].T*np.sqrt(sc[:rank]))
    calibrated = copy.deepcopy(spec)
    calibrated.update(output="identity", z_coeff=a.tolist(), e_coeff=b.tolist())
    reconstructed = (phi@a)@(psi@b).T
    info = dict(method="Projected rank-r SVD in direct-yield space", rank=rank,
        source_rmse=float(np.sqrt(np.mean((reconstructed.T-yields)**2))),
        z_atom_shapes_unchanged=calibrated["z"] == spec["z"],
        e_atom_shapes_unchanged=calibrated["e"] == spec["e"],
        refit_mixing_constants=a.size+b.size,
        fixed_shape_constants=sum(len(x["parameters"]) for axis in ["z", "e"] for x in spec[axis]),
        source_energy_observed_rank=int(keepe.sum()), source_energy_domain_rank=int(keepd.sum()),
        source_energy_unobserved_raw_directions=int(keepd.sum()-keepe.sum()),
        energy_null_rule="Minimum 281-energy-grid RMS for source-unobserved directions",
        projected_yield_singular_values=sc.tolist(),
        source_minimum_yield=float(reconstructed.min()))
    return calibrated, info
