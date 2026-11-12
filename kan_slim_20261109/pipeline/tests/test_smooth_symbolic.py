from pathlib import Path
import sys
import unittest
import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.smooth_symbolic import fit_curve, evaluate, expression, refit
from interpretability.observable_symbolic import coordinate_partition


class SmoothSymbolicTests(unittest.TestCase):
    options = dict(knot_spacings=[8, 12], penalties=[0., .1])

    def test_recovers_exact_parity_over_curved_background(self):
        x = np.arange(23, 72)
        y = np.exp(-4+.01*(x-48)-.006*(x-48)**2+.4*(-1.)**x)
        record, detail, _ = fit_curve(x, y, 'Z', self.options)
        self.assertTrue(record['parity_candidate'])
        self.assertAlmostEqual(record['period'], 2.)
        self.assertAlmostEqual(record['parity_projection'], .4, places=5)
        formula = sp.lambdify(sp.Symbol('Z'), expression(detail['selected'], sp.Symbol('Z')), 'numpy')
        np.testing.assert_allclose(formula(x), evaluate(detail['selected'], x), atol=1e-10)

    def test_smooth_negative_control_and_assessment_is_not_used(self):
        x = np.arange(23, 72)
        y = np.exp(-4-.006*(x-48)**2)
        record, detail, _ = fit_curve(x, y, 'Z', self.options)
        self.assertFalse(record['parity_candidate'])
        changed = y.copy()
        changed[coordinate_partition(x) == 'assessment'] *= 2
        other, again, _ = fit_curve(x, changed, 'Z', self.options)
        self.assertEqual(detail['selected'], again['selected'])
        self.assertGreater(other['assessment_log_rmse'], .5)

    def test_empty_intervention_fit_support_is_reported(self):
        with self.assertRaisesRegex(ValueError, 'support'):
            refit({}, np.array([]), np.array([]))


if __name__ == '__main__':
    unittest.main()
