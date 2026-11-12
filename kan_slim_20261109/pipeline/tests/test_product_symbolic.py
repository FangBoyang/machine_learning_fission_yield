from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability.product_symbolic import (
    CardinalEdge, ProductSource, SymbolicProduct, atom, matrix, tensor,
    search_dictionary, numpy_predict, checks, write_formula, fit_source, linear_refit)


class ProductSymbolicTests(unittest.TestCase):
    def test_cardinal_interpolation_and_input_gradient(self):
        knots = np.array([-1., -.3, .2, 1.])
        values = np.column_stack([knots, np.sin(knots)])
        edge = CardinalEdge(knots, values)
        np.testing.assert_allclose(edge(tensor(knots)).detach(), values, atol=1e-14)
        x = tensor([-.7, .05, .6]).requires_grad_()
        deriv = torch.autograd.grad(edge(x)[:, 1].sum(), x)[0].detach().numpy()
        eps = 1e-6
        diff = (edge(x.detach()+eps)-edge(x.detach()-eps))[:, 1]/(2*eps)
        np.testing.assert_allclose(deriv, diff.detach(), atol=1e-9)

    def test_svd_gauge_preserves_dense_product_and_save_reload(self):
        z, e = np.arange(23, 72), np.array([0., .6, 2., 4., 6., 8., 10., 12., 14.])
        yy = (1+np.exp(-((z[None, :]-38-.1*e[:, None])/5)**2))**2
        model = ProductSource(z, e, yy, rank=4)
        ee, zz = np.meshgrid(e,z,indexing="ij")
        info=fit_source(model,np.column_stack([zz.ravel(),ee.ravel()]),yy.ravel(),iterations=5)
        self.assertTrue(np.isfinite(info["rmse"]))
        x = tensor(np.column_stack([np.linspace(23,71,217),np.linspace(0,14,217)]))
        before = model(x).detach().numpy()
        model.canonicalize()
        np.testing.assert_allclose(before, model(x).detach(), atol=2e-14)
        reloaded = ProductSource.from_export(json.loads(json.dumps(model.export())))
        np.testing.assert_allclose(before, reloaded(x).detach(), atol=3e-14)

    def test_variable_projection_discovers_free_frequency_product(self):
        x = np.linspace(-1, 1, 65)
        envelope = np.exp(-((x-.18)/.36)**2)
        y = np.column_stack([.2+envelope*np.cos(13.7*x),
                             -.1+.8*envelope*np.sin(13.7*x)])
        snapshots, candidates = search_dictionary(x, y, max_terms=1,
            max_frequency=22, axis="test")
        selected = snapshots[-1]
        self.assertLess(selected["fit_nrmse"], 1e-4)
        term = selected["specs"][-1]
        self.assertEqual(term["family"], "gaussian_harmonic")
        self.assertAlmostEqual(term["parameters"][2], 13.7, places=3)
        self.assertTrue(any(c["family"]=="rational_harmonic" for c in candidates))

    def test_whole_formula_independent_export_gradients_and_products(self):
        z = dict(specs=[atom("gaussian_harmonic",[.1,np.log(.5),17.3]),
                        atom("rational",[-.5,np.log(.4)])],
                 coefficients=[[.7,.4],[.2,.3],[.6,-.2]])
        e = dict(specs=[atom("constant"),atom("tanh",[.2,np.log(.7)])],
                 coefficients=[[1.,.6],[.3,-.8]])
        model = SymbolicProduct(z,e,2)
        x = tensor([[38.,.7],[38.,9.3],[54.,.7],[54.,9.3]]).requires_grad_()
        pred = model(x)
        # Mixed finite difference is nonzero: the graph is not f(Z)+g(E).
        self.assertGreater(abs(float((pred[3]-pred[2]-pred[1]+pred[0]).detach())), .001)
        grad = torch.autograd.grad(pred.sum(),x)[0].detach().numpy()
        spec=model.export()
        bank=SymbolicProduct.frozen_bank(spec)
        self.assertTrue(all(not q.requires_grad for q in bank.parameters()))
        before=json.dumps(bank.export(),sort_keys=True)
        # Only a downstream external coefficient changes; the source functions
        # and their input derivatives remain available and immutable.
        external=torch.nn.Parameter(tensor([1.,1.]))
        opt=torch.optim.SGD([external],lr=.01)
        f,g=bank.factors(x.detach())
        opt.zero_grad();((f*g*external).sum(-1).square().mean()).backward();opt.step()
        self.assertEqual(before,json.dumps(bank.export(),sort_keys=True))
        np.testing.assert_allclose(bank(x).detach(),pred.detach(),atol=1e-13)
        xx=x.detach().numpy()
        for col in [0,1]:
            step=np.zeros_like(xx);step[:,col]=1e-5
            fd=(numpy_predict(spec,xx+step)-numpy_predict(spec,xx-step))/(2e-5)
            np.testing.assert_allclose(grad[:,col],fd,rtol=2e-7,atol=1e-9)
        with tempfile.TemporaryDirectory() as temp:
            write_formula(temp,spec)
            path=Path(temp)/"formula_numpy.py"
            module_spec=importlib.util.spec_from_file_location("standalone_product",path)
            module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
            np.testing.assert_allclose(module.yield_ze(xx[:,0],xx[:,1]),
                                       pred.detach(),atol=1e-13)

    def test_gates_reject_damage_hidden_by_small_global_error(self):
        e=np.linspace(0,14,141)
        z=np.arange(23,72)
        a=np.tile(np.exp(-((z-38)/4)**2)*15,(141,1))
        a[:,46-23]=.5+.02*e
        b=a.copy();b[:,46-23]+=.1
        result=checks(a,b)
        self.assertLess(result["global_nrmse"],.05)
        self.assertGreater(result["energy_curves"]["46"],.05)
        self.assertFalse(result["accepted"])

    def test_whole_graph_linear_refit_recovers_coupled_surface(self):
        z,e=np.arange(23,72),np.linspace(0,14,9)
        x,t=(z-47)/24,(e-7)/7
        y=(1+.3*t[:,None]*x[None,:]+.2*x[None,:])**2
        teacher=ProductSource(z,e,y,rank=2)
        zz,ee=np.meshgrid(z,e)
        points=np.column_stack([zz.ravel(),ee.ravel()])
        zs=dict(specs=[atom("constant"),atom("power1")],
                coefficients=[[.7,.1],[.2,.4]])
        es=dict(specs=[atom("constant"),atom("power1")],
                coefficients=[[1.,.3],[.1,.7]])
        model=SymbolicProduct(zs,es,2)
        before=np.sqrt(np.mean((model(tensor(points)).detach().numpy()-y.ravel())**2))
        self.assertGreater(before,.1)
        linear_refit(model,teacher,points,cycles=3)
        np.testing.assert_allclose(model(tensor(points)).detach(),y.ravel(),atol=1e-12)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
