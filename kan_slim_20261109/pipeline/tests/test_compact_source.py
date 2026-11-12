from pathlib import Path
import copy
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from interpretability.product_symbolic import atom, matrix, numpy_predict
from interpretability.compact_source import (
    ENERGY_FAMILIES,energy_starts,energy_matrix,energy_atoms,
    DirectObjective,fit_direct,readout_design,fit_transfer)
from interpretability.grouped_product_transfer import grid


class CompactSourceTests(unittest.TestCase):
    def test_energy_values_and_exact_derivatives(self):
        t=np.linspace(-1,1,7)
        for family in ENERGY_FAMILIES:
            p=energy_starts(family)[0]
            g,j=energy_matrix(family,t,p,True)
            np.testing.assert_allclose(g,matrix(energy_atoms(family,p),t),atol=1e-14)
            for k in range(len(p)):
                h=np.zeros(len(p));h[k]=1e-6
                numeric=(energy_matrix(family,t,p+h)-energy_matrix(family,t,p-h))/(2e-6)
                np.testing.assert_allclose(j[:,:,k],numeric,atol=2e-9,rtol=2e-7)

    def test_direct_source_full_jacobian(self):
        phi=np.column_stack([np.ones(5),np.linspace(-1,1,5)])
        t=np.linspace(-1,1,4)
        obj=DirectObjective(phi,t,np.ones((4,5)),"linear_tanh")
        p=np.r_[np.array([[1.,.1,.2],[.3,.1,-.05]]).ravel(),[-.3,np.log(.6)]]
        _,jac=obj.evaluate(p)
        for k in range(len(p)):
            h=np.zeros(len(p));h[k]=1e-6
            numeric=(obj.evaluate(p+h)[0]-obj.evaluate(p-h)[0])/(2e-6)
            np.testing.assert_allclose(jac[:,k],numeric,atol=2e-9,rtol=2e-7)

    def test_direct_fit_recovers_representable_source_and_keeps_z_atoms(self):
        z=np.linspace(23,71,15);e=np.linspace(0,14,7)
        atoms=[atom("constant"),atom("power1")]
        original=copy.deepcopy(atoms)
        g=energy_matrix("tanh",(e-7)/7,np.array([-.3,np.log(.7)]))
        phi=matrix(atoms,(z-47)/24)
        c=np.array([[2.,.2],[.1,.3]])
        y=(g@c.T@phi.T)**2
        spec,info=fit_direct(atoms,z,e,y,"tanh")
        self.assertEqual(atoms,original)
        np.testing.assert_allclose(numpy_predict(spec,grid(e,z)).reshape(y.shape),y,atol=1e-5)
        self.assertLess(info["source_rmse"],1e-5)

    def test_readout_three_energy_fit_has_no_hidden_interval_directions(self):
        spec=dict(rank=2,z=[atom("constant"),atom("power1"),atom("harmonic",[74.])],
                  e=[atom("constant"),atom("power1")],e_coeff=np.eye(2).tolist(),
                  z_coeff=[[2.,.1],[.1,.4],[.2,.1],[.1,-.2]])
        ze=grid(np.array([0.,.5,14.]))
        dense=grid(np.linspace(0,14,29))
        weights=np.vstack([np.eye(2)*.9,np.eye(2)*.7])
        y=(readout_design(spec,ze,"grouped")@weights.ravel())**2
        frozen=copy.deepcopy(spec)
        fit,info=fit_transfer(spec,ze,y,dense,mode="grouped",seed=1)
        self.assertEqual(spec,frozen)
        self.assertEqual(info["target_invisible_directions"],0)
        np.testing.assert_allclose((readout_design(spec,dense,"grouped")@fit.ravel())**2,
                                   (readout_design(spec,dense,"grouped")@weights.ravel())**2,
                                   atol=1e-6)


if __name__=="__main__":
    unittest.main()
