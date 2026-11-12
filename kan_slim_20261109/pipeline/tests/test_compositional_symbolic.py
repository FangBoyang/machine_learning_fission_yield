from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest
import numpy as np
import sympy as sp
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.compositional_symbolic import (
    fit_compositional, evaluate_any, evaluate_any_torch, expression_any)
from interpretability.two_input_edges import FixedModel, export_standalone, tensor, shape_digest


class CompositionTests(unittest.TestCase):
    def test_search_recovers_fitted_envelope_times_oscillation(self):
        x = np.linspace(-1, 1, 181)
        y = .2+.1*x+1.4*np.exp(-((x-.23)/.42)**2)*np.cos(17.3*x+.4)
        sel = np.arange(len(x))%3 == 1
        s, candidates = fit_compositional(x[~sel], y[~sel], x[sel], y[sel])
        self.assertEqual(s.get('family'), 'gaussian_times_harmonic')
        self.assertLess(s['selection']['normalized_rmse'], 1e-4)
        self.assertAlmostEqual(s['parameters'][0]/s['scale'], 17.3, places=3)
        self.assertTrue(any('divided_by' in c.get('family','') for c in candidates))

    def test_search_and_all_backends_recover_quotient_without_clamping(self):
        x = np.linspace(-1, 1, 181)
        y = (.8-.4*x+.3*x**3)/(1+(.4+2.1*x+.5*x*x)**2)
        sel = np.arange(len(x))%3 == 1
        # A recovery test uses a negligible complexity penalty; the production
        # selector may intentionally choose a simpler, slightly inexact ratio.
        s, _ = fit_compositional(x[~sel], y[~sel], x[sel], y[sel],
                                 max_frequency=25., complexity_weight=1e-8)
        self.assertIn('divided_by', s.get('family',''))
        self.assertLess(s['selection']['normalized_rmse'], 1e-4)
        a = evaluate_any(s, x)
        tx = tensor(x).requires_grad_()
        b = evaluate_any_torch(s, tx)
        np.testing.assert_allclose(a, b.detach(), rtol=1e-11, atol=1e-11)
        sym = expression_any(s)
        sx = sp.Symbol('x')
        np.testing.assert_allclose(sp.lambdify(sx, sym, 'numpy')(x), a, atol=1e-11)
        grad = torch.autograd.grad(b.sum(), tx)[0]
        np.testing.assert_allclose(grad, sp.lambdify(sx, sp.diff(sym,sx),'numpy')(x), atol=1e-9)
        self.assertTrue(np.isfinite(evaluate_any(s, np.linspace(-100,100,1001))).all())

    def test_compositional_fixed_graph_export_and_shape_invariance(self):
        s = dict(kind='algebra', family='test_product_quotient', center=0., scale=1.,
            parameters=[.6], coefficients=[.7],
            basis=[['divide', ['multiply',['x'],['sin',['x']]],
                    ['add',['constant',1.],['square',['parameter',0]]]]])
        f = dict(format='compact_fixed_edges_v1', width=[2,4,2,1], layers=[
            dict(specs=[[s for _ in range(ni)] for _ in range(no)], bias=[0.]*no)
            for ni,no in zip([2,4,2],[4,2,1])])
        model = FixedModel('modified','modified',formula=f)
        ze = tensor([[38.,0.],[39.,4.],[46.,8.],[54.,14.]])
        digest = shape_digest(model)
        opt = torch.optim.Adam(model.parameters(),lr=.01)
        opt.zero_grad(); model(ze).sum().backward(); opt.step()
        self.assertEqual(digest,shape_digest(model))
        with tempfile.TemporaryDirectory() as d:
            export_standalone(d,model.export())
            p = Path(d)/'formula_numpy.py'
            spec = importlib.util.spec_from_file_location('independent_composition',p)
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            np.testing.assert_allclose(module.yield_ze(ze[:,0],ze[:,1]),
                                       model(ze).detach(),rtol=1e-11,atol=1e-11)


if __name__ == '__main__':
    unittest.main()
