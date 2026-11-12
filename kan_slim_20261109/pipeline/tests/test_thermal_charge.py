from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.thermal_charge import make_model,encode,edge_values,save_checkpoint,load_checkpoint
from interpretability.thermal_symbolic import fit_local,fit_global,evaluate,native_intervention


class ThermalChargeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_edge_and_checkpoint_are_exact(self):
        model=make_model(48,3)
        z=np.linspace(23,71,193)
        raw=model(encode(z))[:,0].detach().numpy()
        np.testing.assert_allclose(edge_values(model,z),raw,rtol=0,atol=1e-14)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.pth';save_checkpoint(p,model,{'power':.5},{})
            loaded,_=load_checkpoint(p)
            np.testing.assert_allclose(edge_values(loaded,z),raw,rtol=0,atol=0)

    def test_free_frequency_and_component_recovery(self):
        # Deliberately non-parity frequency; recovery must not snap to pi.
        s=dict(kind='local',center=37.,scale=6.,harmonic=True,omega=2.43,
               coefficients=[.6,.1,-.08,.03,.06,.01,.02,-.004])
        z=31+(np.arange(300)+.31)/300*12
        zs=31+(np.arange(151)+.51)/151*12
        result,_=fit_local(z,evaluate(s,z),zs,evaluate(s,zs))
        self.assertTrue(result['harmonic'])
        self.assertAlmostEqual(result['omega'],s['omega'],places=6)
        np.testing.assert_allclose(evaluate(result,zs),evaluate(s,zs),atol=1e-8)
        np.testing.assert_allclose(evaluate(result,zs,True),evaluate(s,zs,True),atol=1e-8)

    def test_component_removal_retains_residual_and_handles_clipping(self):
        background=np.array([.5,.4,-.2]);component=np.array([.1,-.1,.3]);residual=np.array([.02,.03,-.04])
        raw=background+component+residual
        original,removed,change=native_intervention(raw,component,3.)
        np.testing.assert_allclose(removed,3*np.maximum(background+residual,0)**2)
        np.testing.assert_allclose(change,original-removed)
        o,r,c=native_intervention(raw,component,3.,dose=0)
        np.testing.assert_array_equal(o,r);np.testing.assert_array_equal(c,np.zeros(3))

    def test_smooth_null_does_not_create_parity_and_extended_grammar_recovers(self):
        z=31+(np.arange(300)+.31)/300*12;zs=31+(np.arange(151)+.51)/151*12
        s=dict(kind='local',center=37.,scale=6.,harmonic=False,omega=0.,degree=5,amplitude_degree=2,
               coefficients=[.6,.1,-.08,.03,-.04,.02])
        result,_=fit_local(z,evaluate(s,z),zs,evaluate(s,zs),degree=5,amplitude_degree=2)
        self.assertFalse(result['harmonic'])
        s.update(harmonic=True,omega=2.61,coefficients=s['coefficients']+[.05,.02,-.01,.03,-.01,.004])
        result,_=fit_local(z,evaluate(s,z),zs,evaluate(s,zs),degree=5,amplitude_degree=2)
        self.assertAlmostEqual(result['omega'],2.61,places=6)
        np.testing.assert_allclose(evaluate(result,zs,True),evaluate(s,zs,True),atol=1e-8)

    def test_gaussian_harmonic_search_recovers_nonparity_signal(self):
        z=23+(np.arange(256)+.31)/256*48;zs=23+(np.arange(127)+.51)/127*48
        s=dict(kind='global',center=47.,scale=24.,geometry=[49.,6.],harmonic=True,omega=2.7,
               coefficients=[.01,.005,.8,.08,-.03])
        result,_=fit_global(z,evaluate(s,z),zs,evaluate(s,zs),max_gaussians=1,max_nfev=150)
        self.assertTrue(result['harmonic'])
        self.assertAlmostEqual(result['omega'],2.7,places=5)
        np.testing.assert_allclose(evaluate(result,zs),evaluate(s,zs),atol=1e-6)


if __name__=='__main__':unittest.main()
