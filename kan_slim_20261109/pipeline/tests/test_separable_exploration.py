from pathlib import Path
import sys
import unittest
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from interpretability import separable_exploration as m
from interpretability.product_symbolic import atom,matrix
from interpretability.grouped_product_transfer import grid


class ExplorationTests(unittest.TestCase):
    def test_all_energy_derivatives(self):
        e=np.array([0.,.5,3.,9.,14.])
        for family in ["linear_exp","biexp","birational","logquad","powerquad",
                       "linear_tanh","double_tanh","mlp4","mlp9","mlp4x4","free4","free8","free4x4"]:
            p=m.starts(family)[0];g,j=m.energy_jacobian(family,e,p)
            for k in range(len(p)):
                d=np.zeros(len(p));d[k]=1e-5
                numeric=(m.energy_values(family,e,p+d)-m.energy_values(family,e,p-d))/(2e-5)
                np.testing.assert_allclose(j[:,:,k],numeric,atol=3e-8,rtol=3e-5)
        self.assertEqual(len(m.starts("mlp9")[0]),len(m.starts("mlp4x4")[0]))
        self.assertEqual(len(m.starts("free8")[0]),len(m.starts("free4x4")[0]))

    def test_complete_objective_with_sampling_penalty(self):
        z=np.linspace(-1,1,9);phi=np.column_stack([np.ones(9),z,z*z])
        e=np.linspace(0,14,7);y=2+np.outer(e/14+1,z*z+1)
        obj=m.Objective(phi,e,y,"biexp",[0.,.5,14.],1e-5)
        v=np.r_[np.eye(3).ravel()+.1,m.starts("biexp")[0]]
        r,j=obj.evaluate(v)
        for k in range(len(v)):
            d=np.zeros(len(v));d[k]=1e-6
            numeric=(obj.evaluate(v+d)[0]-obj.evaluate(v-d)[0])/(2e-6)
            np.testing.assert_allclose(j[:,k],numeric,atol=2e-8,rtol=3e-5)

    def test_retained_charge_direction_and_frozen_target_fit(self):
        z=np.arange(23,72);e=np.array([0.,.5,14.])
        atoms=[atom("constant"),atom("power1"),atom("power2"),atom("power3")]
        c=np.array([[2.,.2,.3],[.1,.5,.2],[.2,.1,.7],[.1,.2,.3]])
        spec=dict(z=atoms,z_coeff=c.tolist(),energy_family="biexp",
                  energy_parameters=m.starts("biexp")[0].tolist())
        ze=grid(e,z);y=m.source_predict(spec,ze).reshape(3,49)
        bank=m.make_bank(spec,z,e,y,"retained4")
        np.testing.assert_allclose(bank[:,:3],c)
        # Extra direction retained independently of E rank; original output is embedded exactly.
        pred=(m.design(dict(source=spec,z_bank=bank.tolist(),grouped=False),ze)@
              np.vstack([np.eye(3),np.zeros((1,3))]).ravel())**2
        np.testing.assert_allclose(pred,y.ravel(),atol=1e-12)
        model,info=m.fit_target(spec,bank,False,ze,y.ravel(),grid(np.linspace(0,14,29),z))
        np.testing.assert_allclose(m.target_predict(model,ze),y.ravel(),atol=2e-8)
        self.assertEqual(model["source"],spec)
        self.assertEqual(info["target_invisible_directions"],0)
        self.assertEqual(info["nominal_weights"],12)
        self.assertEqual(json.loads(json.dumps(model)),model)
        self.assertEqual(json.loads(json.dumps(info)),info)

if __name__=="__main__":unittest.main()
