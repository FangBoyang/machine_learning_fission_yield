from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from interpretability.product_symbolic import atom
from interpretability.source_complexity import expression_size, energy_geometry, pareto_flags


class SourceComplexityTests(unittest.TestCase):
    def test_size_counts_stored_coefficients_not_only_shape_constants(self):
        spec=dict(rank=2,z=[atom("constant"),atom("harmonic",[3.])],
                  e=[atom("constant"),atom("power2")],
                  z_coeff=np.ones((3,2)).tolist(),e_coeff=np.ones((2,2)).tolist())
        result=expression_size(spec)
        self.assertEqual(result["stored_constants"],11)
        self.assertEqual(result["z"]["scalar_basis_functions"],3)

    def test_cubic_has_an_exact_three_anchor_invisible_mode(self):
        x=np.linspace(0,1,101)
        anchors=np.array([0.,.5/14,1.])
        dense=np.polynomial.legendre.legvander(2*x-1,3)
        anchor=np.polynomial.legendre.legvander(2*anchors-1,3)
        result=energy_geometry(dense,anchor)
        self.assertEqual(result["invisible_directions"],1)
        self.assertLess(result["normalized_null_anchor_max_abs"],1e-12)
        self.assertAlmostEqual(np.max(np.abs(result["normalized_null_curves"])),1.)

    def test_quadratic_identifiable_but_close_anchors_amplify(self):
        x=np.linspace(0,1,101)
        dense=np.polynomial.legendre.legvander(2*x-1,2)
        anchor=np.polynomial.legendre.legvander(2*np.array([0.,.5/14,1.])-1,2)
        result=energy_geometry(dense,anchor)
        self.assertEqual(result["invisible_directions"],0)
        self.assertGreater(result["max_identifiable_l2_gain"],9.)

    def test_geometry_unchanged_by_invertible_basis_mix_and_scale(self):
        x=np.linspace(-1,1,101)
        dense=np.polynomial.legendre.legvander(x,2)
        anchor=np.polynomial.legendre.legvander(np.array([-1.,-.93,1.]),2)
        transform=np.array([[3.,.2,0.],[0.,.4,1.],[.1,0.,2.]])@np.diag([1e-3,1.,1e3])
        a,b=energy_geometry(dense,anchor),energy_geometry(dense@transform,anchor@transform)
        np.testing.assert_allclose(a["identifiable_l2_gain"],b["identifiable_l2_gain"],
                                   rtol=1e-9,atol=1e-10)

    def test_pareto_keeps_accuracy_complexity_tradeoff(self):
        rows=[dict(error=.06,size=187),dict(error=.08,size=154),
              dict(error=.10,size=170)]
        self.assertEqual(pareto_flags(rows,["error","size"]),[True,True,False])


if __name__=="__main__":
    unittest.main()
