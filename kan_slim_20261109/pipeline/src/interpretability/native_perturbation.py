"""Add symbolic perturbations to native KAN edges without replacing residuals."""
from contextlib import contextmanager
import copy

from .symbolic import evaluate_torch


@contextmanager
def add_edge_terms(model, additions):
    """Apply phi_native(x) + delta_symbolic(x); retain all native branches.

    A numerical-layer forward hook adds the edge term to both its output sum
    and cached postactivation. Existing symbolic branches, node affines and
    native spline/base functions are untouched. No parameters are mutated.
    """
    groups = {}
    for (layer, input_, output), spec in additions.items():
        if min(layer, input_, output) < 0:
            raise ValueError('Negative edge coordinate')
        model.act_fun[layer].mask[input_, output]
        groups.setdefault(layer, []).append((input_, output, copy.deepcopy(spec)))
    handles = []
    try:
        for layer, terms in groups.items():
            def hook(module, inputs, result, terms=terms):
                summed, preacts, postacts, postspline = result
                summed, postacts = summed.clone(), postacts.clone()
                for i, j, spec in terms:
                    delta = evaluate_torch(spec, inputs[0][:, i])
                    summed[:, j] += delta
                    postacts[:, j, i] += delta
                return summed, preacts, postacts, postspline
            handles.append(model.act_fun[layer].register_forward_hook(hook))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()
