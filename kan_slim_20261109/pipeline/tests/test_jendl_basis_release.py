"""Numerical checks for the basis-release experiment's new math."""
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pipeline/src"))
from optimize_jendl_basis_release import extrema
from optimize_jendl_coupling import split_bank, solve
from interpretability import direct_grouped_refinement as m
from interpretability.product_symbolic import atom, matrix
from interpretability.grouped_product_transfer import grid


def fixture():
    source = dict(z=[atom("constant"), atom("power1"), atom("harmonic", [70.])],
        oscillatory_terms=[2], z_coeff=np.ones((4,3)).tolist(), output="identity",
        energy_by_group=[dict(family="linear_exp", parameters=[1.])] * 2)
    eye = np.eye(4)
    return source, [eye[:,[0]],eye[:,[2]]], [eye[:,[0,1]],eye[:,[2,3]]]


class BasisReleaseTests(unittest.TestCase):
    def test_floor_constraint_preserves_existing_formula_and_observed_totals(self):
        from bounded_jendl_z_capacity import fit_floor
        source,_,banks=fixture();z=np.arange(23,72)
        ze=grid([0.,.5,14.],z);dense=grid(np.linspace(0,14,29),z)
        y=-.3+np.abs(np.sin(ze[:,0]))+.02*ze[:,1]
        before=repr(source);floor=-.15
        model,info=fit_floor(source,banks,ze,y,dense,z,floor)
        self.assertTrue(info["success"])
        self.assertEqual(repr(source),before)
        self.assertEqual(len(model["weights"]),12)
        points,minimum=m.continuous_minima(model,z)
        self.assertGreaterEqual(minimum.min(),floor-2e-9)
        pred=m.target_predict(model,ze).reshape(3,-1)
        np.testing.assert_allclose(pred.sum(1),y.reshape(3,-1).sum(1),atol=1e-8)
        a,b=m.target_components(model,points)
        np.testing.assert_allclose(a+b,m.target_predict(model,points),atol=1e-11)

    def test_exact_interior_and_boundary_extrema(self):
        coefficients = np.array([[0.,14.,2.], [1.,-2.,0.], [3.,0.,0.], [0.,-14.,-2.]])
        low, lo_e, high, hi_e = extrema(coefficients,1.)
        self.assertAlmostEqual(lo_e[0],np.log(2.),places=12)
        self.assertAlmostEqual(low[0],1+np.log(2.),places=12)
        self.assertAlmostEqual(high[0],14+2*np.exp(-14),places=12)
        self.assertEqual(lo_e[1],14.)
        self.assertEqual(low[2],3.)
        self.assertEqual(high[2],3.)
        self.assertAlmostEqual(hi_e[3],np.log(2.),places=12)

    def test_released_complement_preserves_both_spans(self):
        source, base, extended = fixture()
        z=np.arange(23,72);phi=matrix(source["z"],(z-47)/24)
        bank,retained=split_bank(source,base,extended,z)
        self.assertEqual(retained,[1,1])
        for before,after,old in zip(extended,bank,base):
            f=phi@after
            np.testing.assert_allclose(f@np.linalg.lstsq(f,phi@before,rcond=None)[0],phi@before,atol=1e-11)
            np.testing.assert_allclose((phi@after[:,:1])@np.linalg.lstsq(phi@after[:,:1],phi@old,rcond=None)[0],phi@old,atol=1e-11)

    def test_full_connections_match_existing_solver(self):
        source,base,extended=fixture();z=np.arange(23,72)
        bank,retained=split_bank(source,base,extended,z)
        ze=grid([0.,.5,14.],z);dense=grid(np.linspace(0,14,29),z)
        y=np.sin(ze[:,0]/5)+.03*ze[:,1]+2.
        original,_=m.fit_target(source,bank,ze,y,dense,smooth=1e-6)
        actual,info=solve(source,bank,retained,"full",ze,y,dense)
        np.testing.assert_allclose(m.target_predict(original,dense),m.target_predict(actual,dense),atol=1e-10)
        self.assertEqual(info["nominal_weights"],12)

    def test_missing_connections_recover_representable_data_between_anchors(self):
        source,base,extended=fixture();z=np.arange(23,72)
        bank,retained=split_bank(source,base,extended,z)
        ze=grid([0.,.5,14.],z);dense=grid(np.linspace(0,14,29),z)
        rng=np.random.default_rng(20261025);weights=rng.normal(size=12)
        weights[10]=0.  # Newly released oscillatory direction has no E-linear edge.
        truth=dict(source=source,z_banks=[b.tolist() for b in bank],weights=weights.tolist())
        actual,info=solve(source,bank,retained,"constant_exp",ze,m.target_predict(truth,ze),dense,smooth=0.)
        self.assertEqual(actual["weights"][10],0.)
        self.assertEqual(info["nominal_weights"],11)
        self.assertEqual(info["target_rank"],11)
        np.testing.assert_allclose(m.target_predict(actual,dense),m.target_predict(truth,dense),atol=1e-10)

    def test_soft_penalty_is_invariant_to_released_basis_rotation(self):
        source,_,_=fixture()
        source["z"].append(atom("harmonic",[57.]))
        source["oscillatory_terms"]=[2,3]
        source["z_coeff"]=np.ones((6,3)).tolist()
        eye=np.eye(6);z=np.arange(23,72)
        bank,retained=split_bank(source,[eye[:,[0]],eye[:,[2]]],
            [eye[:,[0,1]],eye[:,[2,3,4,5]]],z)
        rng=np.random.default_rng(4)
        rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
        rotated=[bank[0].copy(),np.column_stack([bank[1][:,:1],bank[1][:,1:]@rotation])]
        ze=grid([0.,.5,14.],z);dense=grid(np.linspace(0,14,29),z)
        y=np.sin(ze[:,0]/5)+.03*ze[:,1]+2.
        for scope in ["polynomial","all"]:
            first,_=solve(source,bank,retained,"full",ze,y,dense,penalty=.3,penalty_scope=scope)
            second,_=solve(source,rotated,retained,"full",ze,y,dense,penalty=.3,penalty_scope=scope)
            np.testing.assert_allclose(m.target_predict(first,dense),m.target_predict(second,dense),atol=1e-10)


if __name__=="__main__":unittest.main()
