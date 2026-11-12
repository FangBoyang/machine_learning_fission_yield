from pathlib import Path
import json
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability import local_energy as m
from interpretability.product_symbolic import atom


class LocalEnergyTests(unittest.TestCase):
    def test_sparse_task_and_sampling_jacobian(self):
        z = np.linspace(-1, 1, 7)
        phi = np.column_stack([np.ones(7), z, z*z])
        e = np.array([0., .6, 2., 4.])
        y = 3 + np.outer(1+e/4, 1+z*z)
        for family in ["linear", "exponential", "rational", "tanh", "free4"]:
            p = m.layout(family)[2][0]
            obj = m.Objective(phi, e, y, family, [0., .5], 1e-5, 1.)
            v = np.r_[np.array([[2., .2], [.1, .05], [.2, .03]]).ravel(), p]
            r, j = obj.evaluate(v)
            for k in range(len(v)):
                d = np.zeros_like(v)
                d[k] = 1e-6
                numerical = (obj.evaluate(v+d)[0]-obj.evaluate(v-d)[0])/(2e-6)
                np.testing.assert_allclose(j[:, k], numerical, atol=2e-7, rtol=5e-5,
                                           err_msg=f"{family}, parameter {k}")

    def test_anchor_identity_and_recovery(self):
        z = np.arange(23, 72)
        a = np.array([0., .5])
        atoms = [atom("constant"), atom("power1"), atom("power2")]
        spec = dict(z=atoms, energy_family="tanh", energy_parameters=[.2, -.8],
                    z_coeff=[[2., .2], [.1, .05], [.2, .03]])
        np.testing.assert_allclose(m.mapping("tanh", a, a, np.array(spec["energy_parameters"])), np.eye(2), atol=1e-14)
        ez, zz = np.meshgrid(a, z, indexing="ij")
        ze = np.column_stack([zz.ravel(), ez.ravel()])
        y = m.source_predict(spec, ze)
        fitted, info = m.fit_target(spec, z, ze, y)
        ez, zz = np.meshgrid(np.linspace(0, 4, 81), z, indexing="ij")
        dense = np.column_stack([zz.ravel(), ez.ravel()])
        np.testing.assert_allclose(m.target_predict(fitted, dense), m.source_predict(spec, dense), atol=1e-8)
        self.assertEqual(info["invisible"], 0)
        self.assertEqual(fitted["source"], spec)
        self.assertEqual(json.loads(json.dumps(fitted)), fitted)

    def test_domain_guard_and_exact_linear_gain(self):
        with self.assertRaises(ValueError):
            m.energy("linear", np.array([14.]), np.empty(0))
        np.testing.assert_allclose(m.mapping("linear", [4.], [0., .5], np.empty(0)), [[-7., 8.]])


if __name__ == "__main__":
    unittest.main()
