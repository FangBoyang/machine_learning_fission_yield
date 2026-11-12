from pathlib import Path
import json
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability.product_symbolic import SymbolicProduct, atom, tensor
from interpretability.frozen_product_transfer import (
    FrozenProductReadout, design_numpy, fit_readout, predict_numpy,
    digest, observable_space)


def example():
    z = dict(specs=[atom("constant"), atom("gaussian_harmonic", [.1, -.7, 6.1])],
             coefficients=[[1.3, .4], [.2, -.1], [.1, .2]])
    e = dict(specs=[atom("constant"), atom("rational", [.2, -.6])],
             coefficients=[[1., .1], [.1, .3]])
    return SymbolicProduct(z, e, 2).export()


class FrozenProductTransferTests(unittest.TestCase):
    def test_identity_freeze_reload_and_independent_evaluation(self):
        spec = example()
        model = FrozenProductReadout(spec)
        source = SymbolicProduct.from_export(spec)
        x = tensor([[24., .1], [38., 6.3], [51., 12.7]])
        np.testing.assert_allclose(model(x).detach(), source(x).detach(), atol=1e-13)
        initial = digest(model.bank.export())
        opt = torch.optim.Adam([model.weights], lr=.03)
        opt.zero_grad()
        (model(x)-tensor([1., 3., 2.])).square().mean().backward()
        opt.step()
        self.assertEqual(initial, digest(model.bank.export()))
        self.assertTrue(all(not p.requires_grad for p in model.bank.parameters()))
        self.assertIsNone(model.bank.z_coeff.grad)
        exported = json.loads(json.dumps(model.export()))
        reloaded = FrozenProductReadout.from_export(exported)
        np.testing.assert_array_equal(model(x).detach(), reloaded(x).detach())
        np.testing.assert_allclose(model(x).detach(),
            predict_numpy(spec, model.weights.detach().numpy(), x.numpy()), atol=1e-13)
        exported["source_formula"]["z_coeff"][0][0] += .01
        with self.assertRaises(ValueError):
            FrozenProductReadout.from_export(exported)

    def test_input_derivatives_through_frozen_edges_remain_correct(self):
        spec = example()
        weights = np.array([[.8, -.2], [.3, 1.1]])
        model = FrozenProductReadout(spec, weights)
        x = tensor([[38., 2.3], [54., 10.1]]).requires_grad_()
        grad = torch.autograd.grad(model(x).sum(), x)[0].detach().numpy()
        for col in (0, 1):
            step = np.zeros((2, 2)); step[:, col] = 1e-5
            fd = (predict_numpy(spec, weights, x.detach().numpy()+step) -
                  predict_numpy(spec, weights, x.detach().numpy()-step))/(2e-5)
            np.testing.assert_allclose(grad[:, col], fd, atol=1e-9, rtol=1e-6)

    def test_nullspace_cannot_change_and_visible_function_can_be_fit(self):
        spec = example()
        ze = np.column_stack([np.arange(23, 72), np.full(49, 2.)])
        design = design_numpy(spec, ze)
        _, _, basis, info = observable_space(design)
        self.assertEqual(info["identifiable_rank"], 2)
        self.assertEqual(info["frozen_null_directions"], 2)
        truth = np.eye(2).ravel() + basis @ np.array([.12, -.08])
        y = (design @ truth)**2
        weights, result, _ = fit_readout(spec, ze, y, seed=0)
        self.assertTrue(result["success"])
        self.assertLess(result["fit_rmse"], 1e-7)
        self.assertLess(result["null_update_norm"], 1e-13)
        np.testing.assert_allclose(weights.ravel(), truth, atol=1e-7)

    def test_anchor_is_explicit_and_stronger_anchor_limits_weight_change(self):
        spec = example()
        ee, zz = np.meshgrid([.0, .5, 14.], np.arange(23, 72), indexing="ij")
        ze = np.column_stack([zz.ravel(), ee.ravel()])
        truth = np.array([[1.2, -.1], [.2, .9]])
        y = predict_numpy(spec, truth, ze)
        _, free, _ = fit_readout(spec, ze, y, anchor=0.)
        _, held, _ = fit_readout(spec, ze, y, anchor=10.)
        self.assertLess(held["weight_change_norm"], free["weight_change_norm"])
        self.assertGreater(held["fit_rmse"], free["fit_rmse"])
        self.assertEqual(held["target_rows"], 147)
        self.assertEqual(held["target_holdout_rows"], 0)


if __name__ == "__main__":
    unittest.main()
