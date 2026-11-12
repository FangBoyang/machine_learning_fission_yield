from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability.product_symbolic import SymbolicProduct, atom, write_formula
from interpretability.frozen_product_transfer import predict_numpy, digest
from interpretability.grouped_product_transfer import (
    GroupedReadout, Objective, column_groups, coordinate_transform, design, fit, grid,
    write_numpy_export)


def example():
    z = dict(specs=[atom("constant"), atom("gaussian", [-.3, -.7]),
                   atom("gaussian_harmonic", [.3, -.7, 70.])],
             coefficients=[[1., .2], [.3, .9], [.1, .3], [.2, -.1]])
    e = dict(specs=[atom("constant"), atom("power2")],
             coefficients=[[1., .1], [.2, 1.]])
    return SymbolicProduct(z, e, 2).export()


class GroupedTransferTests(unittest.TestCase):
    def test_group_identity_complete_pairs_and_immutable_serialization(self):
        spec = example()
        rest, oscillatory = column_groups(spec, (2,))
        np.testing.assert_array_equal(rest, [0, 1])
        np.testing.assert_array_equal(oscillatory, [2, 3])
        x = grid([.13, .5, 7.9, 14.])
        weights = np.array([[1., .2], [-.3, .9]])
        grouped = GroupedReadout(spec, np.vstack([weights, weights]), (2,))
        np.testing.assert_allclose(grouped(x), predict_numpy(spec, weights, x), atol=1e-13)
        before = digest(spec)
        grouped.weights[0, 0] += .5
        self.assertEqual(digest(grouped.spec), before)
        restored = GroupedReadout.from_export(json.loads(json.dumps(grouped.export())))
        np.testing.assert_array_equal(grouped(x), restored(x))
        corrupt = grouped.export()
        corrupt["source_formula"]["z_coeff"][0][0] += .1
        with self.assertRaises(ValueError):
            GroupedReadout.from_export(corrupt)

    def test_point_and_energy_curvature_jacobian(self):
        spec = example()
        x = grid([0., .5, 14.])
        weights = np.array([[.9, .1], [.1, .8], [.7, -.2], [.2, .5]]).ravel()
        y = GroupedReadout(spec, terms=(2,))(x)
        obj = Objective(spec, x, y, (2,), smooth=1e-5)
        _, jac = obj.evaluate(weights)
        for j in range(len(weights)):
            step = np.zeros_like(weights); step[j] = 1e-5
            fd = (obj.evaluate(weights+step)[0]-obj.evaluate(weights-step)[0])/(2e-5)
            np.testing.assert_allclose(jac[:, j], fd, atol=2e-10, rtol=2e-6)

    def test_full_domain_conditioning_preserves_all_directions(self):
        spec = example()
        d = design(spec, grid(np.linspace(0, 14, 29)), (2,))
        transform, info = coordinate_transform(d)
        self.assertEqual(info["dense_rank"], 8)
        np.testing.assert_allclose((d@transform).T@(d@transform)/len(d), np.eye(8), atol=1e-10)

    def test_synthetic_distinct_group_readouts_recovered_on_labels(self):
        spec = example()
        x = grid([0., .5, 14.])
        truth = np.array([[1.1, .2], [.1, .9], [.4, -.1], [.3, .6]])
        y = GroupedReadout(spec, truth, (2,))(x)
        before = digest(spec)
        w, info, _, _ = fit(spec, x, y, terms=(2,), seed=1, max_nfev=500)
        self.assertTrue(info["success"])
        self.assertLess(info["rmse"], 1e-7)
        self.assertEqual(before, digest(spec))
        np.testing.assert_allclose(GroupedReadout(spec, w, (2,))(x), y, atol=1e-7)

    def test_smoothing_can_move_label_invisible_directions(self):
        spec = example()
        # One labeled energy cannot identify either energy function separately.
        x = grid([.5])
        y = GroupedReadout(spec, terms=(2,))(x)
        _, info, _, _ = fit(spec, x, y, terms=(2,), smooth=1e-5, seed=1, max_nfev=500)
        self.assertEqual(info["optimized_directions"], 8)
        self.assertGreater(info["target_invisible_directions"], 0)
        self.assertGreater(info["null_change_norm"], 1e-5)

    def test_standalone_export_for_both_readout_modes(self):
        spec = example()
        x = np.array([[31.25, .012], [38., 3.17], [54.7, 13.93]])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/"source"
            write_formula(source, spec)
            for mode in ("shared", "grouped"):
                model = GroupedReadout(spec, terms=(2,), mode=mode)
                model.weights += np.arange(model.weights.size).reshape(model.weights.shape)*.02
                folder = root/mode; folder.mkdir()
                write_numpy_export(folder, model.export(), source/"formula_numpy.py")
                loader = importlib.util.spec_from_file_location("standalone_grouped", folder/"formula_numpy.py")
                module = importlib.util.module_from_spec(loader); loader.loader.exec_module(module)
                np.testing.assert_allclose(module.grouped_yield_ze(x[:,0], x[:,1]), model(x), atol=1e-13)


if __name__ == "__main__":
    unittest.main()
