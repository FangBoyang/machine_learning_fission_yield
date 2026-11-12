from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability import direct_grouped_refinement as m
from interpretability import direct_grouped_selection as old
from interpretability.product_symbolic import atom
from interpretability.grouped_product_transfer import grid


def fixture():
    atoms=[atom("constant"),atom("power1"),atom("harmonic",[70.])]
    return dict(z=atoms,z_coeff=[[2.,.2,.4],[.1,.2,.1],[.1,.02,.15],[.2,.01,.1]],
        oscillatory_terms=[2],energy_by_group=[dict(family="linear_exp",parameters=[1.]),
            dict(family="linear_exp",parameters=[2.5])],output="identity")


class RefinementTests(unittest.TestCase):
    def test_shared_linear_exp_minima_match_independent_bounded_search(self):
        from scipy.optimize import minimize_scalar
        s=fixture();s["energy_by_group"][1]=s["energy_by_group"][0].copy()
        banks=[np.eye(4)[:,[0,1]],np.eye(4)[:,[2,3]]]
        model=dict(source=s,z_banks=[b.tolist() for b in banks],
                   weights=np.random.default_rng(8).normal(size=12).tolist())
        z=np.arange(23,72)
        points,values=m.continuous_minima(model,z)
        np.testing.assert_allclose(m.target_predict(model,points),values,atol=1e-12)
        for i,charge in enumerate(z):
            def f(e):return float(m.target_predict(model,np.array([[charge,e]]))[0])
            solved=minimize_scalar(f,bounds=(0,14),method="bounded",options={"xatol":1e-12})
            self.assertAlmostEqual(values[i],min(f(0),f(14),solved.fun),places=9)

    def test_shared_model_is_unchanged_by_adapter(self):
        s=fixture();s["energy_family"]="linear_exp";s["energy_parameters"]=[1.]
        old_spec={k:v for k,v in s.items() if k!="energy_by_group"}
        ze=grid(np.linspace(0,14,31))
        np.testing.assert_allclose(old.source_predict(old_spec,ze),m.source_predict(m.adapt_source(old_spec),ze),atol=1e-12)

    def test_distinct_source_rates_recover_unseen_energies(self):
        s=fixture();z=np.arange(23,72);e=np.linspace(0,14,9)
        y=m.source_predict(s,grid(e,z)).reshape(len(e),len(z))
        fit,info=m.fit_source(s["z"],z,e,y,("linear_exp","linear_exp"),[0,.5,14],aware=False,budget=400)
        self.assertLess(info["source_rmse"],2e-6)
        probes=grid(np.linspace(.07,13.9,51),z)
        np.testing.assert_allclose(m.source_predict(fit,probes),m.source_predict(s,probes),atol=1e-5)

    def test_constrained_fit_preserves_signed_sum_and_frozen_source(self):
        s=fixture();before=repr(s);z=np.arange(23,72);ze=grid([0,.5,14],z)
        banks=[np.array([[1,0],[0,1],[0,0],[0,0.]]),np.array([[0,0],[0,0],[1,0],[0,1.]])]
        y=-.3+np.abs(np.sin(ze[:,0]))+.02*ze[:,1]
        fit,info=m.fit_target(s,banks,ze,y,grid(np.linspace(0,14,29),z),positive=True)
        self.assertTrue(info["success"])
        self.assertLess(info["kkt_stationarity_max"],2e-6)
        probes=grid(np.linspace(.003,13.997,1001),z)
        total=m.target_predict(fit,probes);a,b=m.target_components(fit,probes)
        self.assertGreater(total.min(),-1e-8)
        np.testing.assert_allclose(a+b,total,atol=1e-12)
        self.assertEqual(repr(s),before)

    def test_pod_uses_only_its_group_and_reconstructs_rank_two(self):
        s=fixture();z=np.arange(23,72);e=np.linspace(0,14,9)
        y=m.source_predict(s,grid(e,z)).reshape(len(e),len(z))
        banks=m.make_banks(s,z,e,y,(2,2),"pod")
        for bank,idx in zip(banks,old.groups(s)):
            outside=np.array([i for i in range(4) if i not in idx])
            np.testing.assert_array_equal(bank[outside],0.)
        fit,info=m.fit_target(s,banks,grid([0,.5,14],z),m.source_predict(s,grid([0,.5,14],z)),grid(e,z),smooth=0.)
        self.assertEqual(info["invisible"],0)
        np.testing.assert_allclose(m.target_predict(fit,grid(e,z)).reshape(y.shape),y,atol=1e-10)


if __name__=="__main__":unittest.main()
