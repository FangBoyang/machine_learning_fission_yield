from pathlib import Path
import importlib.util
import json
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.charge_formula import AnalyticEdge, AnalyticKAN, evaluate_formula, export_standalone
from interpretability.symbolic import evaluate, evaluate_torch, expression
from interpretability.charge_contribution import smooth_charge,decompose,score_components


class ChargeFormulaTests(unittest.TestCase):
    def formula(self):
        def spec(kind,p,c):return dict(kind=kind,degree=1,parameters=p,coefficients=c,center=.1,scale=1.2)
        specs={'L0_I0_O0':spec('harmonic',[4.],[.3,.2,.1,-.15]),
               'L0_I1_O0':dict(kind='sum',terms=[spec('polynomial',[],[.1,.05]),spec('gaussian',[.2,.3],[.01,.02,.03])]),
               'L0_I0_O1':spec('gaussian_sum',[-.5,.3,.7,.4],[.2,.1,.3,.6]),
               'L0_I1_O1':spec('tanh',[.2,.6],[.2,.2,.1]),
               'L1_I0_O0':spec('harmonic_gaussian',[3.,.2,.5],[.2,.4,.1,.1,.3]),
               'L1_I1_O0':spec('lorentzian',[.3,.5],[.2,.3,.1])}
        a=dict(hidden_scale=[.8,1.2],hidden_bias=[.2,-.3],output_scale=[1.4],output_bias=[-.1])
        transform=dict(lower=[23.,0.],upper=[71.,14.],yield_scale=3.,power=.5)
        return AnalyticKAN(specs,a,2),transform

    def test_entire_formula_and_numpy_export_match_all_edges_and_affines(self):
        model,transform=self.formula();f=model.export(transform)
        z=np.linspace(24,70,31);e=np.linspace(.1,13.9,31)
        x=torch.tensor(np.column_stack([(z-47)/24,e/7-1]),dtype=torch.float64)
        with torch.no_grad():expected=3*model(x).clamp_min(0).numpy()**2
        np.testing.assert_allclose(evaluate_formula(f,z,e),expected,atol=1e-12)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'formula.json').write_text(json.dumps(f),encoding='utf-8')
            export_standalone(root,f)
            spec=importlib.util.spec_from_file_location('test_exported_formula',root/'formula_numpy.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            np.testing.assert_allclose(module.yield_ze(z,e),expected,atol=1e-12)
            self.assertTrue(np.isfinite(module.yield_ze(40,.5)))

    def test_free_frequency_and_constants_are_trainable(self):
        model,_=self.formula();x=torch.linspace(-.9,.9,41,dtype=torch.float64)
        loss=model(torch.column_stack([x,x*.3])).square().mean();loss.backward()
        self.assertGreater(abs(model.edges['L0_I0_O0'].parameters_.grad[0].item()),1e-8)

    def test_residual_sum_has_matching_evaluators_and_gradients(self):
        import sympy as sp
        model,transform=self.formula();spec=model.export(transform)['edges']['L0_I1_O0']
        x=np.linspace(-1,1,41);tx=torch.tensor(x,dtype=torch.float64)
        expected=evaluate(spec,x)
        np.testing.assert_allclose(evaluate_torch(spec,tx).numpy(),expected,atol=1e-12)
        np.testing.assert_allclose(sp.lambdify(sp.Symbol('x'),expression(spec),'numpy')(x),expected,atol=1e-12)
        edge=AnalyticEdge(spec);edge(tx).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in edge.parameters() if p.numel()))
        edge.project()
        np.testing.assert_allclose(evaluate(edge.export(),x),expected,atol=1e-12)

    def test_formula_change_and_mse_gain_decompose_exactly(self):
        z=np.arange(23,72);s=.1+np.exp(-((z-39)/5)**2)+np.exp(-((z-54)/5)**2)
        g=1.02*s+.08*np.cos(np.pi*z)*np.exp(-((z-39)/5)**2)
        frame=pd.DataFrame(dict(Z=z,E=np.zeros(len(z)),split=np.where(z%5==0,'validation','train'),Yield=s*.98))
        result=decompose(frame,s,g);scored=score_components(result)
        for _,part in scored.groupby(['E','split']):
            self.assertAlmostEqual(part.mse_gain.sum(),part.total_mse_gain.iloc[0],places=12)
        normalized=decompose(frame,s,1.7*s)
        np.testing.assert_allclose(normalized[['smooth_shape','local_fluctuation']],0,atol=1e-12)

    def test_smoother_preserves_total_and_removes_interior_alternation(self):
        x=np.arange(49,dtype=float)
        self.assertAlmostEqual(smooth_charge(x).sum(),x.sum())
        np.testing.assert_allclose(smooth_charge((-1.)**x)[1:-1],0,atol=1e-12)
        np.testing.assert_allclose(smooth_charge(2+3*x)[1:-1],(2+3*x)[1:-1],atol=1e-12)


if __name__=='__main__':unittest.main()
