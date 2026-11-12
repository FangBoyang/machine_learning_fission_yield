from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability.product_symbolic import SymbolicProduct, atom, tensor, write_formula
from interpretability.frozen_product_transfer import factors_numpy, digest
from interpretability.mixed_product_transfer import (
    MixedProduct, MixedObjective, initialize, unpack, latent_jacobian,
    numpy_predict, write_numpy_export, to_gauge, from_gauge, gauge_jacobian)


def source():
    z = dict(specs=[atom("constant"), atom("gaussian_harmonic", [.1, -.7, 6.1])],
             coefficients=[[1.3, .4, .2, -.1], [.2, -.1, .3, .2], [.1, .2, -.1, .4]])
    e = dict(specs=[atom("constant"), atom("rational", [.2, -.6])],
             coefficients=[[1., .1, .3, .2], [.1, .3, .2, -.1]])
    return SymbolicProduct(z, e, 4).export()


class MixedProductTests(unittest.TestCase):
    def test_scale_gauge_is_exact_and_its_jacobian_matches_finite_difference(self):
        spec = source()
        p = initialize(1, .5)
        ze = np.array([[24., .1], [38., 6.3], [51., 12.7]])
        q = to_gauge(p)
        np.testing.assert_allclose(numpy_predict(spec, p, ze),
                                   numpy_predict(spec, from_gauge(q), ze), atol=1e-13)
        objective = MixedObjective(spec, ze, np.array([1., 3., 2.]), smooth=1e-5, n_energy=9)
        jq = gauge_jacobian(objective.jac(from_gauge(q)), q)
        for column in [0, 7, 16, 19, 24, 28, 33, 39]:
            delta = np.zeros_like(q); delta[column] = 1e-5
            finite = (objective.fun(from_gauge(q+delta))-objective.fun(from_gauge(q-delta)))/(2e-5)
            np.testing.assert_allclose(jq[:, column], finite, atol=2e-8, rtol=1e-5)
        self.assertEqual(len(q), 40)

    def test_source_exact_limit_and_true_ability_to_drop_source_functions(self):
        spec = source()
        ze = np.array([[24., .1], [38., 6.3], [51., 12.7]])
        p = initialize(0)
        v = unpack(p)
        v["bz"][:] = v["be"][:] = 0.
        model = MixedProduct(spec, p)
        np.testing.assert_allclose(model(tensor(ze)).detach(),
                                   SymbolicProduct.from_export(spec)(tensor(ze)).detach(), atol=1e-13)
        p = initialize(2, source_weight=0.)
        altered = json.loads(json.dumps(spec))
        altered["z_coeff"][0][0] += 30.
        altered["e_coeff"][0][1] -= 15.
        np.testing.assert_array_equal(numpy_predict(spec, p, ze), numpy_predict(altered, p, ze))
        self.assertEqual(len(p), 48)

    def test_all_parameter_jacobian_and_energy_curvature_jacobian(self):
        spec = source()
        ze = np.array([[24., .1], [38., 6.3], [51., 12.7]])
        p = initialize(1, .5)
        s, jac = latent_jacobian(p, ze, factors_numpy(spec, ze))
        model = MixedProduct(spec, p)
        jt = []
        for output in model.latent(tensor(ze)):
            jt.append(torch.autograd.grad(output, model.parameters_flat, retain_graph=True)[0].detach().numpy())
        np.testing.assert_allclose(jac, jt, atol=1e-12)
        np.testing.assert_allclose(s, model.latent(tensor(ze)).detach(), atol=1e-13)
        for smooth in [0., 1e-5]:
            objective = MixedObjective(spec, ze, np.array([1., 3., 2.]), smooth=smooth, n_energy=9)
            j = objective.jac(p)
            for column in [0, 5, 16, 21, 25, 31, 34, 39, 43, 47]:
                delta = np.zeros(48); delta[column] = 1e-5
                finite = (objective.fun(p+delta)-objective.fun(p-delta))/(2e-5)
                np.testing.assert_allclose(j[:, column], finite, atol=2e-8, rtol=1e-5)
            if smooth == 0:
                self.assertEqual(len(objective.fun(p)), 2*len(ze))

    def test_optimizer_cannot_change_bank_and_reload_is_exact(self):
        spec = source()
        model = MixedProduct(spec, initialize(0))
        before = digest(model.bank.export())
        x = tensor([[24., .1], [38., 6.3], [51., 12.7]])
        opt = torch.optim.Adam([model.parameters_flat], lr=.02)
        opt.zero_grad()
        (model(x)-tensor([1., 3., 2.])).square().mean().backward()
        opt.step()
        self.assertEqual(before, digest(model.bank.export()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.bank.parameters()))
        restored = MixedProduct.from_export(json.loads(json.dumps(model.export())))
        np.testing.assert_array_equal(model(x).detach(), restored(x).detach())

    def test_standalone_numpy_export_and_energy_input_derivative(self):
        spec = source()
        p = initialize(2, .5)
        model = MixedProduct(spec, p)
        ze = np.array([[38., 2.3], [54., 10.1]])
        x = tensor(ze).requires_grad_()
        deriv = torch.autograd.grad(model(x).sum(), x)[0].detach().numpy()
        for col in [0, 1]:
            step = np.zeros_like(ze); step[:, col] = 1e-5
            finite = (numpy_predict(spec, p, ze+step)-numpy_predict(spec, p, ze-step))/(2e-5)
            np.testing.assert_allclose(deriv[:, col], finite, rtol=1e-5, atol=1e-9)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            bank = folder/"bank"; bank.mkdir()
            write_formula(bank, spec)
            write_numpy_export(folder, model.export(), bank/"formula_numpy.py")
            exported = importlib.util.spec_from_file_location("mixed_numpy_test", folder/"formula_numpy.py")
            module = importlib.util.module_from_spec(exported); exported.loader.exec_module(module)
            np.testing.assert_allclose(module.mixed_yield_ze(ze[:, 0], ze[:, 1]),
                                       model(tensor(ze)).detach(), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
