"""Source-expression size and sampling geometry, without target yield labels.

Count representation size separately from the function space that a later
linear readout can vary. Conditioning is measured after whitening on the
declared energy grid, so rescaling/recombining basis functions does not help.
"""
from __future__ import annotations

import numpy as np

from .product_symbolic import matrix, n_nodes


def expression_size(spec):
    result = {"product_rank": int(spec["rank"])}
    for axis in ("z", "e"):
        atoms = spec[axis]
        result[axis] = dict(
            atom_blocks=len(atoms),
            scalar_basis_functions=sum(len(a["trees"]) for a in atoms),
            shape_constants=sum(len(a["parameters"]) for a in atoms),
            mixing_constants=int(np.asarray(spec[axis+"_coeff"]).size),
            expanded_atom_tree_nodes=sum(n_nodes(t) for a in atoms for t in a["trees"]),
        )
    result["stored_constants"] = sum(
        result[a]["shape_constants"]+result[a]["mixing_constants"] for a in ("z", "e"))
    result["expanded_atom_tree_nodes"] = sum(
        result[a]["expanded_atom_tree_nodes"] for a in ("z", "e"))
    result["count_note"] = (
        "Stored fitted constants, not statistically identifiable parameters; "
        "atom tree nodes count repeated subexpressions and exclude outer matrix arithmetic")
    return result


def energy_geometry(dense_basis, anchor_basis, rtol=1e-10):
    """Return function-space rank, invisible modes, and identifiable-part gain.

    The dense grid defines the RMS norm. A nonzero nullity means the unrestricted
    interpolation problem has no finite amplification bound. The reported gain
    applies only to the explicitly stated minimum-domain-RMS representative.
    """
    dense = np.asarray(dense_basis, dtype=float)
    anchor = np.asarray(anchor_basis, dtype=float)
    if dense.ndim != 2 or anchor.ndim != 2 or dense.shape[1] != anchor.shape[1]:
        raise ValueError("Expected two matrices with the same basis columns")
    if not np.isfinite(dense).all() or not np.isfinite(anchor).all():
        raise ValueError("Finite basis values required")
    norms = np.linalg.norm(dense, axis=0)
    nonzero = norms > 0
    if not nonzero.any():
        raise ValueError("Energy basis is identically zero")
    scaled = dense[:, nonzero]/norms[nonzero]
    _, singular, vt = np.linalg.svd(scaled, full_matrices=False)
    rank = int(np.sum(singular > rtol*singular[0]))
    transform = np.zeros((dense.shape[1], rank))
    transform[nonzero] = (vt[:rank].T/singular[:rank])/norms[nonzero, None]*np.sqrt(len(dense))
    q = dense@transform
    anchors = anchor@transform
    _, observed_singular, observed_vt = np.linalg.svd(anchors, full_matrices=True)
    observed_rank = int(np.sum(observed_singular > rtol*observed_singular[0]))
    invisible = observed_vt[observed_rank:].T
    null_curves = q@invisible
    null_coefficients = transform@invisible
    if null_curves.shape[1]:
        scale = np.max(abs(null_curves), axis=0)
        null_curves /= scale
        null_coefficients /= scale
    interpolation = q@np.linalg.pinv(anchors, rcond=rtol)
    return dict(
        dense_rank=rank, anchor_rank=observed_rank, invisible_directions=rank-observed_rank,
        anchor_singular_values=observed_singular.tolist(),
        observable_condition=float(observed_singular[0]/observed_singular[observed_rank-1])
            if observed_rank else None,
        max_identifiable_l2_gain=float(np.linalg.norm(interpolation, axis=1).max()),
        unrestricted_gain_unbounded=bool(rank>observed_rank),
        normalized_null_anchor_max_abs=float(np.max(abs(anchor@null_coefficients)))
            if null_coefficients.size else 0.,
        normalized_null_coefficients=null_coefficients.tolist(),
        normalized_null_curves=null_curves.tolist(),
        identifiable_l2_gain=np.linalg.norm(interpolation, axis=1).tolist(),
        gain_definition="Pointwise latent error per unit anchor latent L2 error, minimum dense-grid RMS representative only",
    )


def formula_energy_geometry(spec, energies, anchor_energies):
    def evaluate(e):
        return matrix(spec["e"], (np.asarray(e)-7)/7)@np.asarray(spec["e_coeff"])
    return energy_geometry(evaluate(energies), evaluate(anchor_energies))


def pareto_flags(rows, objectives):
    """Minimize all declared objectives; do not silently scalarize complexity."""
    values = np.array([[row[key] for key in objectives] for row in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Pareto objectives must be finite")
    return [not any(np.all(other <= value) and np.any(other < value) for other in values)
            for value in values]
