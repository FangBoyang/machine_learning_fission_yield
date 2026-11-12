"""Recover known formulas and verify full-edge substitution/restoration."""
from pathlib import Path
import sys
import unittest

import numpy as np
import sympy as sp
import torch
from kan import KAN

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from interpretability.symbolic import fit_univariate, evaluate, evaluate_torch, expression, replace_edges


class SymbolicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_recovers_free_harmonic_frequency_on_unseen_points(self):
        x = np.linspace(-1, 1, 180)
        y = 2+.3*x+.8*np.sin(4.2*x+.3)
        selection = np.linspace(-.99, .99, 37)
        expected = 2+.3*selection+.8*np.sin(4.2*selection+.3)
        best, candidates = fit_univariate(x, y, selection, expected, max_frequency=12)
        self.assertEqual(best['kind'], 'harmonic')
        self.assertLess(np.max(abs(evaluate(best, selection)-expected)), 1e-6)
        self.assertAlmostEqual(best['parameters'][0]/best['scale'], 4.2, places=5)
        self.assertTrue(any(c['kind'] == 'polynomial' for c in candidates))

    def test_gaussian_center_is_fitted_not_injected(self):
        x = np.linspace(-1, 1, 180)
        f = lambda z: .1+.2*z+1.7*np.exp(-((z-.31)/.22)**2)
        selection = np.linspace(-.98, .98, 33)
        best, _ = fit_univariate(x, f(x), selection, f(selection), max_frequency=12)
        self.assertEqual(best['kind'], 'gaussian')
        self.assertAlmostEqual(best['center']+best['scale']*best['parameters'][0], .31, places=5)
        self.assertLess(np.max(abs(evaluate(best, selection)-f(selection))), 1e-6)

    def test_numpy_torch_and_symbolic_formula_agree(self):
        x = np.linspace(-2, 2, 17)
        for kind, parameters, coefficients in [('polynomial', [], [1., 2., -.3]),
                ('harmonic', [2.3], [1., 2., .5, -.1]), ('gaussian', [.3, .5], [1., 2., .8]),
                ('tanh', [.3, .5], [1., 2., .8]), ('lorentzian', [.3, .5], [1., 2., .8]),
                ('gaussian_sum', [-.3, .2, .5, .3], [1., 2., .8, .6]),
                ('harmonic_gaussian', [2.3, .5, .3], [1., 2., .8, .6, .3])]:
            spec = dict(kind=kind, parameters=parameters, degree=2 if kind=='polynomial' else 1,
                        coefficients=coefficients, center=.2, scale=1.7)
            numeric = evaluate(spec, x)
            np.testing.assert_allclose(evaluate_torch(spec, torch.tensor(x)).numpy(), numeric, atol=1e-12)
            fun = sp.lambdify(sp.Symbol('x'), expression(spec), 'numpy')
            np.testing.assert_allclose(fun(x), numeric, atol=1e-12)

    def test_replacement_changes_entire_edge_and_restores_on_exception(self):
        model = KAN(width=[1, 1], grid=3, k=2, seed=7, auto_save=False, save_act=False)
        model.fix_symbolic(0, 0, 0, 'x', fit_params_bool=False, verbose=False, log_history=False)
        model.set_mode(0, 0, 0, 'sn')
        x = torch.linspace(-.7, .7, 25).reshape(-1, 1)
        before = model(x).detach().clone()
        saved = {k:v.clone() for k,v in model.state_dict().items()}
        function = model.symbolic_fun[0].funs[0][0]
        spec = dict(kind='polynomial', parameters=[], degree=1, coefficients=[.25, 2.], center=0., scale=1.)
        with self.assertRaisesRegex(RuntimeError, 'synthetic failure'):
            with replace_edges(model, {(0, 0, 0):spec}):
                changed = model(x)
                # With the default node/subnode affines, the single edge is the network.
                torch.testing.assert_close(changed[:,0], .25+2*x[:,0])
                raise RuntimeError('synthetic failure')
        self.assertIs(model.symbolic_fun[0].funs[0][0], function)
        for key, value in saved.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]))
        torch.testing.assert_close(model(x), before, atol=0, rtol=0)

    def test_nonfinite_and_constant_input_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Constant'):
            fit_univariate(np.ones(8), np.arange(8), np.ones(3), np.arange(3))
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            fit_univariate(np.arange(8), [np.nan]*8, np.arange(3), np.arange(3))

    def test_additive_grammar_recovers_two_separated_peaks(self):
        x = np.linspace(-1, 1, 160)
        f = lambda z: .2+.1*z+1.2*np.exp(-((z+.45)/.15)**2)-.8*np.exp(-((z-.38)/.24)**2)
        selection = np.linspace(-.98, .98, 37)
        best, _ = fit_univariate(x, f(x), selection, f(selection), max_frequency=10,
                                 gaussian_terms=2, background_degree=1)
        self.assertEqual(best['kind'], 'gaussian_sum')
        self.assertLess(np.max(abs(evaluate(best, selection)-f(selection))), 1e-5)


if __name__ == '__main__':
    unittest.main()
