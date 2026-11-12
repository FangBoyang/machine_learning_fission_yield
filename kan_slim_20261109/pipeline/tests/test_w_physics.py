from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.w_physics import (fixed_support, design, linear_fit, holdout_by_mass,
                                       descriptors, parity_support)


class WPhysicsTests(unittest.TestCase):
    def test_changing_support_is_rejected(self):
        f = pd.DataFrame(dict(E=[0., 0., 1.], A=[94, 95, 94], Z=[37, 38, 37], N=[57, 57, 57]))
        with self.assertRaisesRegex(ValueError, 'identical'):
            fixed_support(f)

    def test_recovers_separate_proton_neutron_coefficients(self):
        a = np.repeat(np.arange(85, 106), 6)
        z = np.concatenate([np.arange(round(.39*v)-2, round(.39*v)+4) for v in np.arange(85, 106)])
        x, _ = design(a, z, 'light', 'parity')
        beta = np.linspace(-2, -.3, x.shape[1]); beta[-2:] = [.23, .08]
        y = x @ beta
        holdout = holdout_by_mass(a, 135)
        recovered = linear_fit(x[~holdout], y[~holdout])
        np.testing.assert_allclose(recovered[-2:], [.23, .08], atol=1e-10)
        np.testing.assert_allclose(x[holdout] @ recovered, y[holdout], atol=1e-10)

    def test_one_mass_cannot_identify_two_parities(self):
        a = np.repeat(94, 8); z = np.arange(33, 41)
        x, _ = design(a, z, 'light', 'parity')
        with self.assertRaisesRegex(ValueError, 'identifiable'):
            linear_fit(x, np.ones(len(a)))

    def test_assessment_labels_do_not_change_fit(self):
        a = np.repeat(np.arange(85, 106), 6)
        z = np.concatenate([np.arange(round(.39*v)-2, round(.39*v)+4) for v in np.arange(85, 106)])
        x, _ = design(a, z, 'light', 'parity')
        y = np.sin(np.arange(len(a)))
        holdout = holdout_by_mass(a, 141)
        fit = linear_fit(x[~holdout], y[~holdout])
        y[holdout] += 10000
        np.testing.assert_array_equal(fit, linear_fit(x[~holdout], y[~holdout]))

    def test_normalized_shape_does_not_depend_on_scale(self):
        f = pd.DataFrame(dict(E=[0., 0., 0., 1., 1., 1.], A=[94, 116, 134]*2, Z=[38, 46, 54]*2))
        f['N'] = f.A-f.Z
        y = np.array([1., .1, 1., 1., 1., 1.])
        d, _, _ = descriptors(f, y)
        d2, _, _ = descriptors(f, 123*y)
        np.testing.assert_allclose(d.central_110_124, [.1/2.1, 1/3])
        np.testing.assert_allclose(d.central_110_124, d2.central_110_124)
        np.testing.assert_allclose(d.S_Z, d2.S_Z)

    def test_support_intersects_models_and_energies(self):
        f = pd.DataFrame(dict(E=[0.]*4+[1.]*4, A=[94]*8, Z=[35, 36, 37, 38]*2, Yield_ref=[1.]*8))
        f['N'] = f.A-f.Z
        y = np.ones(8); other = y.copy(); other[4] = 0
        s = parity_support(f, {'a': y, 'b': other})
        self.assertEqual(s.shared_selected.tolist(), [False, True, True, True]*2)


if __name__ == '__main__':
    unittest.main()
