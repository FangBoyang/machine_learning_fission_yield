from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.gef_guided import (ChargeModel,YieldObjective,ShapeGuide,
    tensor,native_values,extract,symbol_predictions,fidelity,save_model,load_model)


class GuidedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_compact_gate_can_reach_exact_zero(self):
        m=ChargeModel()
        cut=float(1+19*torch.sigmoid(m.raw_cutoff.detach()))
        e=tensor([0,cut/2,cut,14,25])
        g=m.gate_values(e).detach().numpy()
        self.assertEqual(g[0],1);self.assertGreater(g[1],0)
        np.testing.assert_array_equal(g[2:],np.zeros(3))
        x=tensor([[38,14],[54,14]])
        torch.testing.assert_close(m(x),m(x,parity=False),atol=0,rtol=0)

    def test_excluded_labels_do_not_affect_training_loss_or_scales(self):
        z,e=np.meshgrid(np.arange(23,72),[0.,2.,4.,10.])
        f=pd.DataFrame(dict(Z=z.ravel(),E=e.ravel(),Yield=2+np.exp(-((z.ravel()-45)/6)**2)))
        training=(f.E!=4).to_numpy() & ~f.Z.isin([31,42]).to_numpy()
        changed=f.copy();changed.loc[~training,'Yield']=1e8
        a,b=YieldObjective(f,training),YieldObjective(changed,training)
        m=ChargeModel()
        torch.testing.assert_close(a(m),b(m),rtol=0,atol=0)
        torch.testing.assert_close(a.energy_scale,b.energy_scale,rtol=0,atol=0)

    def test_native_cubic_export_is_faithful_and_reload_exact(self):
        m=ChargeModel(grid=1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s=extract(m,p/'formula');f=fidelity(m,s)
            self.assertTrue(f['accepted'])
            z=np.arange(23,72);e=np.linspace(0,14,49)
            y=m(tensor(np.column_stack([z,e]))).detach().numpy()
            np.testing.assert_allclose(y,symbol_predictions(s,z,e),atol=.015,rtol=.015)
            save_model(p/'model.pth',m,{})
            r,_=load_model(p/'model.pth')
            np.testing.assert_allclose(r(tensor(np.column_stack([z,e]))).detach().numpy(),y,rtol=0,atol=0)

    def test_shape_guide_allows_offset_slope_and_sign_changes(self):
        s={'energy':[[.2,.1,.3,.15]]*12,'asymmetry':[[.1,.2,.3]]}
        g=ShapeGuide(s);t=g.t
        p=.2+.1*t+.3*t*t+.15*t**3
        v=4-2*t-3*p
        projected=g.projectors['energy'][0]@v
        torch.testing.assert_close(v,projected,atol=1e-12,rtol=0)
        new=t**5
        self.assertGreater(float(torch.mean((new-g.projectors['energy'][0]@new)**2)),1e-5)


if __name__=='__main__':unittest.main()
