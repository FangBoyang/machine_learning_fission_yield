from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability import direct_grouped_selection as m
from interpretability.product_symbolic import atom
from interpretability.grouped_product_transfer import grid


def fixture():
    atoms=[atom("constant"),atom("power1"),atom("power2"),atom("power3"),atom("harmonic",[70.])]
    c=np.random.default_rng(48).normal(0,.2,(6,3));c[0,0]=2.
    return dict(format="direct_grouped_source_v1",output="identity",z=atoms,z_coeff=c.tolist(),
                energy_family="linear_exp",energy_parameters=[.8],oscillatory_terms=[4])


class DirectGroupedTests(unittest.TestCase):
    def test_source_variable_projection_recovers_direct_function(self):
        s=fixture();z=np.arange(23,72);e=np.linspace(0,14,9);ze=grid(e,z)
        y=m.source_predict(s,ze).reshape(9,49)
        fit,info=m.fit_source(s["z"],z,e,y,"linear_exp",[0,.5,14],False,budget=300)
        self.assertLess(info["source_rmse"],1e-6)
        probes=grid(np.linspace(0,14,41),z)
        np.testing.assert_allclose(m.source_predict(fit,probes),m.source_predict(s,probes),atol=1e-5)
        self.assertEqual(fit["output"],"identity")

    def test_grouped_components_and_three_anchor_identification(self):
        spec=fixture();ze=grid([0,.5,14]);dense=grid(np.linspace(0,14,29))
        for mode in ["combined","atoms","retained4"]:
            z=np.arange(23,72);e=np.linspace(0,14,9);sy=m.source_predict(spec,grid(e,z)).reshape(9,49)
            bank=m.make_bank(spec,z,e,sy,mode)
            draft=dict(source=spec,z_bank=bank.tolist(),bank_mode=mode)
            d=m.design(draft,ze);w=np.random.default_rng(23).normal(0,.1,d.shape[1])
            draft["weights"]=w.tolist();y=d@w
            fitted,info=m.fit_target(spec,bank,mode,ze,y,dense)
            np.testing.assert_allclose(m.target_predict(fitted,dense),m.target_predict(draft,dense),atol=2e-8)
            rest,osc=m.target_components(fitted,dense)
            np.testing.assert_allclose(rest+osc,m.target_predict(fitted,dense),atol=1e-11)
            self.assertEqual(info["invisible"],0)

    def test_smoothing_convex_optimum_and_source_immutable(self):
        spec=fixture();old=repr(spec);ze=grid([0,.5,14]);dense=grid(np.linspace(0,14,29))
        y=2+np.sin(ze[:,0]/8)+.1*ze[:,1]
        fitted,info=m.fit_target(spec,np.eye(6),"atoms",ze,y,dense,1e-6)
        self.assertLess(info["normal_equation_max_abs"],1e-9)
        self.assertEqual(repr(spec),old)
        self.assertEqual(fitted["source"],spec)

    def test_refinement_uses_direct_signed_yield(self):
        z=np.arange(23,72);x=(z-47)/24
        y=np.vstack([2*np.exp(-((x-.15)/.3)**2)-.4,3*np.exp(-((x-.15)/.3)**2)-.8])
        atoms,info=m.refine_atoms([atom("constant"),atom("gaussian",[0.,np.log(.5)])],z,y,budget=150)
        self.assertLess(info["projection_rmse"],1e-6)
        self.assertAlmostEqual(atoms[1]["parameters"][0],.15,places=5)


if __name__=="__main__": unittest.main()
