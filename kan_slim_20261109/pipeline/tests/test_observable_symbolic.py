"""Proxy holdout, identifiable components and synthetic negative controls."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.observable_symbolic import coordinate_partition, fit_curve, components, _fixed_basis_fit
from interpretability.symbolic import evaluate, basis_diagnostics


class ObservableSymbolicTests(unittest.TestCase):
    def test_coordinate_split_is_order_invariant_and_balanced(self):
        x = np.arange(24, 84)
        labels = coordinate_partition(x)
        np.testing.assert_array_equal(coordinate_partition(x[::-1]), labels[::-1])
        for part, count in [('fit', 36), ('selection', 12), ('assessment', 12)]:
            self.assertEqual(sum(labels == part), count)
            self.assertEqual(sum((labels == part) & (x % 2 == 0)), count//2)

    def test_smooth_negative_control_and_assessment_does_not_select(self):
        x = np.arange(24, 84)
        y = np.exp(-4+.02*(x-50)-.001*(x-50)**2)
        options = dict(regression=dict(background_degree=2, max_degree=3))
        record, details, points = fit_curve(x, y, 'Z', options)
        self.assertEqual(record['kind'], 'polynomial')
        self.assertFalse(record['parity_candidate'])
        self.assertFalse(record['shell_candidate'])
        modified = y.copy()
        modified[coordinate_partition(x) == 'assessment'] *= 2
        changed, alternate, _ = fit_curve(x, modified, 'Z', options)
        self.assertEqual(details['selected'], alternate['selected'])
        self.assertEqual(details['residual_search']['residual'], alternate['residual_search']['residual'])
        self.assertGreater(changed['assessment_log_rmse'], .5)

    def test_recovers_near_alternating_component_without_fixed_period(self):
        x = np.arange(24, 84)
        y = np.exp(-4+.02*(x-50)+.35*np.cos(2*np.pi*x/2.08+.2))
        record, details, _ = fit_curve(x, y, 'Z', dict(regression=dict(background_degree=1, max_degree=3)))
        self.assertTrue(record['parity_candidate'])
        self.assertAlmostEqual(record['period'], 2.08, places=4)
        self.assertLess(record['assessment_nrmse'], 1e-5)
        parts = components(details['selected'], x)
        np.testing.assert_allclose(sum(parts.values()), evaluate(details['selected'], x), atol=1e-12)

    def test_exact_alternation_at_integer_sampling_boundary_is_identifiable(self):
        x = np.arange(24, 84)
        y = np.exp(-4+.02*(x-50)-.001*(x-50)**2+.3*(-1.)**x)
        record, details, _ = fit_curve(x, y, 'Z', dict(regression=dict(background_degree=2,
            max_degree=4, max_condition_number=1e5, max_component_ratio=10)))
        self.assertTrue(record['parity_candidate'])
        self.assertAlmostEqual(record['period'], 2., places=10)
        self.assertLess(record['assessment_nrmse'], 1e-8)
        self.assertTrue(details['selected']['discrete_nyquist_alias'])
        refit = _fixed_basis_fit(details['selected'], x, np.log(y))
        np.testing.assert_allclose(evaluate(refit, x), np.log(y), atol=1e-10)

    def test_nonpositive_values_are_excluded_not_filled(self):
        x = np.arange(24, 84)
        y = np.exp(-4+.02*x)
        y[0], y[1], y[2] = 0., -1., np.nan
        record, _, points = fit_curve(x, y, 'Z', dict(regression=dict(nonlinear=False)))
        self.assertEqual(record['n_positive'], 57)
        self.assertEqual(sum(~points.positive), 3)
        self.assertTrue(np.isnan(points.yield_observed.iloc[2]))

    def test_fixed_basis_changes_coefficients_only(self):
        spec = dict(kind='gaussian', degree=1, parameters=[.3, .2], center=0., scale=1., coefficients=[1, 2, .4])
        x = np.linspace(-1, 1, 60)
        changed = _fixed_basis_fit(spec, x, 2*evaluate(spec, x))
        self.assertEqual(changed['parameters'], spec['parameters'])
        np.testing.assert_allclose(changed['coefficients'], np.array(spec['coefficients'])*2, atol=1e-10)

    def test_cancelling_duplicate_peaks_are_not_identifiable_components(self):
        x = np.linspace(-1, 1, 60)
        spec = dict(kind='gaussian_sum', degree=1, parameters=[.3, .2, .3, .2],
                    center=0., scale=1., coefficients=[1., .1, 1e6, -1e6+1])
        y = evaluate(spec, x)
        diagnostic = basis_diagnostics(spec, x, y)
        self.assertGreater(diagnostic['condition_number'], 1e12)
        self.assertGreater(diagnostic['component_ratio'], 1e5)
        with self.assertRaisesRegex(ValueError, 'identifiable'):
            _fixed_basis_fit(spec, x, y)


if __name__ == '__main__':
    unittest.main()
