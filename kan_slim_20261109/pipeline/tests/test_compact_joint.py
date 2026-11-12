from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from interpretability.product_symbolic import atom,numpy_predict
from interpretability.compact_joint import JointObjective
from interpretability.grouped_product_transfer import grid

class CompactJointTests(unittest.TestCase):
    def test_joint_shape_and_factor_jacobian_and_export(self):
        z=np.linspace(23,71,11);e=np.linspace(0,14,7)
        atoms=[atom("constant"),atom("gaussian",[-.3,-.7]),atom("harmonic",[10.])]
        y=np.outer(np.linspace(1,2,7),np.linspace(1,3,11))
        obj=JointObjective(atoms,z,e,y,rank=2,ntanh=2)
        v=obj.initialize(0);r,j=obj.evaluate(v)
        for k in range(len(v)):
            d=np.zeros(len(v));d[k]=1e-6
            num=(obj.evaluate(v+d)[0]-obj.evaluate(v-d)[0])/(2e-6)
            np.testing.assert_allclose(j[:,k],num,atol=2e-8,rtol=3e-6)
        expected=y.ravel()+r[:y.size]*20*np.sqrt(y.size)
        np.testing.assert_allclose(numpy_predict(obj.export(v),grid(e,z)),expected,atol=1e-12)

    def test_stability_penalty_jacobian_and_basis_invariance(self):
        z=np.linspace(23,71,9);e=np.linspace(0,14,7)
        atoms=[atom("constant"),atom("power1"),atom("power2")]
        y=2+np.outer(np.linspace(.2,1,7),np.linspace(.1,2,9))
        obj=JointObjective(atoms,z,e,y,rank=3,ntanh=3,stability=1e-5,anchors=[0.,.5,14.])
        v=obj.initialize(0)
        # A generic full-rank B avoids a nearly rank-deficient synthetic SVD start.
        rng=np.random.default_rng(4)
        v[obj.na:obj.na+obj.nb]=rng.normal(size=obj.nb)
        r,j=obj.evaluate(v)
        for k in list(range(obj.na,obj.na+obj.nb))+list(range(len(v)-6,len(v))):
            d=np.zeros(len(v));d[k]=1e-6
            num=(obj.evaluate(v+d)[0]-obj.evaluate(v-d)[0])/(2e-6)
            np.testing.assert_allclose(j[:,k],num,atol=2e-7,rtol=3e-5)
        transform=np.array([[2.,.2,.1],[0.,.7,.2],[.1,0.,1.]])
        vv=v.copy()
        vv[:obj.na]=(v[:obj.na].reshape(obj.mz,3)@np.linalg.inv(transform).T).ravel()
        vv[obj.na:obj.na+obj.nb]=(v[obj.na:obj.na+obj.nb].reshape(obj.me,3)@transform).ravel()
        np.testing.assert_allclose(obj.evaluate(vv)[0],r,atol=2e-12)

if __name__=="__main__":unittest.main()
