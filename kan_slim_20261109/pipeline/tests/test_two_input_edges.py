from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.two_input_edges import (PriorSource, FixedModel, shape_digest,
    numpy_predict, save_model, load_model, tensor, features)
from interpretability.charge_depth import native_samples


class TwoInputShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_inputs_are_only_affine_z_and_energy(self):
        ze = tensor([[38., 0.], [39., 0.], [40., 14.]])
        x = features(ze)
        self.assertEqual(tuple(x.shape), (3, 2))
        torch.testing.assert_close(x, (ze-tensor([47., 7.]))/tensor([24., 7.]))
        self.assertEqual(PriorSource().core.width_in, [2, 4, 2, 1])

    def test_exact_source_conversion_values_and_input_derivatives(self):
        source = PriorSource(seed=2)
        exact = FixedModel('modified', 'modified', formula=source.export_edges())
        x = tensor(np.random.default_rng(5).uniform([20., 0.], [73., 14.], size=(91, 2))).requires_grad_()
        a, b = source(x), exact(x)
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
        ga = torch.autograd.grad(a.sum(), x, retain_graph=True)[0]
        gb = torch.autograd.grad(b.sum(), x)[0]
        torch.testing.assert_close(ga, gb, atol=1e-9, rtol=1e-9)
        samples, ranges = native_samples(source.core, features(x.detach()), n=9)
        self.assertEqual(len(samples),18)

    def test_optimizer_can_change_predictions_but_never_fixed_shape(self):
        formula = PriorSource().export_edges()
        model = FixedModel('modified', 'modified', formula=formula)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 50)
        self.assertTrue(all(n.endswith(('.a', '.bias')) for n, p in model.named_parameters()))
        before = shape_digest(model)
        x = tensor([[35., 0.], [46., 5.], [55., 14.]])
        pred = model(x).detach().clone()
        opt = torch.optim.Adam(model.parameters(), lr=.01)
        for _ in range(3):
            opt.zero_grad(); (model(x)-10).square().mean().backward(); opt.step()
        self.assertEqual(before, shape_digest(model))
        self.assertGreater(float((model(x)-pred).abs().max()), 1e-8)

    def test_all_arms_same_parameters_anchor_cancellation_and_numpy_reload(self):
        f = PriorSource().export_edges()
        for b, e in [('tanh', 'tanh'), ('modified', 'tanh'), ('tanh', 'modified'), ('modified', 'modified'), ('relu', 'relu')]:
            m = FixedModel(b, e, formula=f)
            self.assertEqual(sum(p.numel() for p in m.parameters()), 50)
            anchor = tensor([[38., 14.], [55., 14.]])
            before = m(anchor).detach()
            with torch.no_grad():
                for p in m.energy.parameters():
                    p.add_(.07)
            torch.testing.assert_close(m(anchor), before, atol=1e-12, rtol=1e-12)
            x = tensor([[38., 1.2], [46., 4.], [55., 9.1]])
            np.testing.assert_allclose(numpy_predict(m.export(), x[:, 0], x[:, 1]), m(x).detach(), atol=1e-10, rtol=1e-10)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)/'model.pth'; save_model(p, m, {}); loaded, _ = load_model(p)
                torch.testing.assert_close(loaded(x), m(x), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
