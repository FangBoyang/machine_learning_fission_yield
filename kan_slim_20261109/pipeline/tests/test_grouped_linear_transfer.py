from pathlib import Path
import json
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability.product_symbolic import atom
from interpretability.grouped_product_transfer import GroupedReadout, grid
from interpretability.grouped_linear_transfer import LinearGroupedReadout, fit, recalibrate_source_mixing


def fixture():
    return dict(rank=2, z=[atom("constant"), atom("power1"), atom("power2"), atom("power3")],
        e=[atom("constant"), atom("power1")],
        z_coeff=[[1., 0.], [0., 1.], [1., 0.], [0., 1.]], e_coeff=[[1., 0.], [0., 1.]])


class GroupedLinearTests(unittest.TestCase):
    def test_direct_source_recalibration_preserves_atom_shapes(self):
        s = fixture()
        z = np.arange(23, 72)
        e = np.linspace(0, 14, 7)
        ze = grid(e, z)
        w = np.vstack([np.eye(2), np.eye(2)])
        original = LinearGroupedReadout(s, w, terms=(2, 3))
        fitted, info = recalibrate_source_mixing(s, z, e, original(ze).reshape(7, 49))
        updated = LinearGroupedReadout(fitted, w, terms=(2, 3))
        np.testing.assert_allclose(updated(ze), original(ze), atol=1e-12)
        self.assertEqual(fitted["z"], s["z"])
        self.assertEqual(fitted["e"], s["e"])
        self.assertEqual(fitted["output"], "identity")
        self.assertLess(info["source_rmse"], 1e-12)

    def test_identity_output_and_signed_decomposition(self):
        s = fixture()
        w = np.array([[1., .2], [.3, -.1], [-.4, .1], [.2, .1]])
        z = grid([0., .5, 14.])
        direct = LinearGroupedReadout(s, w, terms=(2, 3))
        squared = GroupedReadout(s, w, terms=(2, 3))
        np.testing.assert_allclose(direct(z)**2, squared(z), atol=1e-13)
        rest, osc = direct.components(z)
        np.testing.assert_allclose(rest+osc, direct(z), atol=1e-13)
        self.assertTrue(np.any(osc < 0))
        restored = LinearGroupedReadout.from_export(json.loads(json.dumps(direct.export())))
        np.testing.assert_array_equal(direct(z), restored(z))

    def test_identifiable_synthetic_recovery(self):
        s = fixture()
        w = np.array([[2., .1], [.1, .2], [.3, -.2], [.1, .1]])
        ze = grid([0., .5, 14.])
        expected = LinearGroupedReadout(s, w, terms=(2, 3))
        fitted, info, null = fit(s, ze, expected(ze), terms=(2, 3))
        dense = grid(np.linspace(0, 14, 67))
        np.testing.assert_allclose(fitted(dense), expected(dense), atol=2e-12)
        self.assertEqual(info["target_invisible_directions"], 0)
        self.assertEqual(null.size, 0)

    def test_smoothing_null_visibility_and_optimality(self):
        s = fixture()
        s["rank"] = 4
        s["z_coeff"] = np.eye(4).tolist()
        # Eight linearly independent Z features, four per group.
        s["z"] = [atom("power"+str(k)) if k else atom("constant") for k in range(8)]
        s["z_coeff"] = np.vstack([np.eye(4), np.eye(4)]).tolist()
        s["e"] = [atom("constant"), atom("power1"), atom("power2"), atom("power3")]
        s["e_coeff"] = np.eye(4).tolist()
        ze = grid([0., .5, 14.])
        y = 2+np.sin(ze[:, 0]/10)+.02*ze[:, 1]
        fitted, info, null = fit(s, ze, y, terms=(4, 5, 6, 7), smooth=1e-6)
        self.assertEqual(info["target_invisible_directions"], 8)
        self.assertEqual(info["augmented_rank"], 32)
        self.assertLess(info["normal_equation_max_abs"], 1e-9)
        self.assertLess(info["null_probe_anchor_max_abs"], 1e-9)
        self.assertAlmostEqual(info["null_probe_domain_rms"], 1.)


if __name__ == "__main__":
    unittest.main()
