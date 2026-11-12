from pathlib import Path
import sys
import tempfile
import unittest
import importlib.util
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.charge_depth import (make_model, structure, save_checkpoint, load_checkpoint,
    native_graph, native_samples, AnalyticDepthKAN, evaluate_formula, export_standalone)


class ChargeDepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_all_layer_affines_masks_and_reload(self):
        m = make_model([2, 4, 2, 1], 5, 7)
        with torch.no_grad():
            for l in range(m.depth):
                m.node_bias[l].uniform_(-.3, .3)
                m.subnode_bias[l].uniform_(-.2, .2)
                m.node_scale[l].uniform_(.6, 1.5)
                m.subnode_scale[l].uniform_(.6, 1.5)
            m.act_fun[1].mask[1, 0] = 0
        x = torch.rand(23, 2, dtype=torch.float64)*2-1
        torch.testing.assert_close(native_graph(m, x), m(x)[:, 0], atol=1e-12, rtol=1e-12)
        records, _ = native_samples(m, x, 31)
        self.assertEqual(len(records), 17)
        self.assertEqual(set(r['layer'] for r in records), {0, 1, 2})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.pth'
            save_checkpoint(path, m, {}, {})
            restored, _ = load_checkpoint(path)
            torch.testing.assert_close(m(x), restored(x), atol=0, rtol=0)

    def test_parameter_budget(self):
        for width in ([2, 6, 1], [2, 4, 2, 1]):
            info = structure(make_model(width, 5))
            self.assertEqual(info['edges'], 18)
            self.assertEqual(info['numeric_trainable_parameters'], 208)

    def test_nested_analytic_graph_and_physical_transform(self):
        def poly(c):
            return dict(kind='polynomial', degree=len(c)-1, parameters=[], coefficients=c, center=0., scale=1.)
        # u=x^2+y, v=u^2, f=2v+0.25, with a deliberately absent edge.
        specs = {'L0_I0_O0': poly([0., 0., 1.]), 'L0_I1_O0': poly([0., 1.]),
                 'L1_I0_O0': poly([0., 0., 1.]), 'L2_I0_O0': poly([0., 2.])}
        affines = [dict(scale=[1.], bias=[0.]), dict(scale=[1.], bias=[0.]), dict(scale=[1.], bias=[.25])]
        model = AnalyticDepthKAN([2, 1, 1, 1], specs, affines)
        transform = dict(lower=[23., 0.], upper=[71., 14.], power=.5, yield_scale=3.)
        z, e = np.meshgrid([23., 38., 71.], [0., 7., 14.])
        x = np.column_stack([((z-47)/24).ravel(), ((e-7)/7).ravel()])
        expected = 2*(x[:, 0]**2+x[:, 1])**2+.25
        np.testing.assert_allclose(model(torch.tensor(x)).detach().numpy(), expected)
        formula = model.export(transform)
        np.testing.assert_allclose(evaluate_formula(formula, z, e), (3*expected**2).reshape(z.shape))
        self.assertEqual(evaluate_formula(formula, 23., 0.).shape, ())
        with tempfile.TemporaryDirectory() as directory:
            export_standalone(directory, formula)
            spec = importlib.util.spec_from_file_location('depth_export', Path(directory)/'formula_numpy.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            np.testing.assert_allclose(module.yield_ze(z, e), (3*expected**2).reshape(z.shape))
            self.assertEqual(module.yield_ze(23., 0.).shape, ())


if __name__ == '__main__':
    unittest.main()
