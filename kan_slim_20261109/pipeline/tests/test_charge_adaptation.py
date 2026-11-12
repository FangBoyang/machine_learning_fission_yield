from pathlib import Path
import sys
import tempfile
import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.charge_depth import make_model, save_checkpoint, load_checkpoint, native_graph
from interpretability.charge_adaptation import FitConfig, EnergyConstraint, fit, mixed_loss, perturb_yields


class ChargeAdaptationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_identity_roundtrip_and_historical_silu(self):
        x = torch.tensor([[-1.,-.7],[.3,.9]], dtype=torch.float64)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'state.pth'
            for base in ['silu', 'identity']:
                model = make_model([2,4,2,1], base_fun=base)
                save_checkpoint(p, model, {}, {})
                loaded, _ = load_checkpoint(p)
                self.assertEqual(loaded.base_fun_name, base)
                torch.testing.assert_close(model(x), loaded(x), atol=0, rtol=0)
                torch.testing.assert_close(native_graph(loaded, x), loaded(x)[:,0])
                if base == 'silu':
                    state = torch.load(p, weights_only=False)
                    state.pop('base_fun')
                    torch.save(state, p)
                    old, _ = load_checkpoint(p)
                    torch.testing.assert_close(model(x), old(x), atol=0, rtol=0)

    def test_energy_constraint_offset_invariance_and_order(self):
        tr = dict(yield_scale=2., power=1.)
        f = pd.DataFrame(dict(Z=[24,23,24,23,24,23], E=[2.,0.,0.,1.,1.,2.], Yield=[4.,1.,2.,2.,3.,3.]))
        x = torch.tensor(f[['Z','E']].to_numpy())
        constraint = EnergyConstraint(x, f, tr)
        class M(torch.nn.Module):
            def __init__(self, offset, slope):
                super().__init__()
                self.offset = torch.nn.Parameter(torch.tensor(offset, dtype=torch.float64))
                self.slope = torch.nn.Parameter(torch.tensor(slope, dtype=torch.float64))
            def forward(self, x):
                return ((x[:,0]-22+self.slope*x[:,1]+self.offset*x[:,0])/2)[:,None]
        a, b = M(0.,1.), M(.5,1.)
        self.assertAlmostEqual(float(constraint.loss(a)), 0.)
        self.assertAlmostEqual(float(constraint.loss(b)), 0.)
        c = M(.5,1.1)
        constraint.loss(c).backward()
        self.assertLess(abs(float(c.offset.grad)), 1e-12)
        self.assertGreater(float(c.slope.grad), 0.)

    def test_validation_labels_cannot_change_training_trajectory(self):
        x = torch.tensor([[-1.,-1.],[0.,0.],[1.,1.],[.2,.8]], dtype=torch.float64)
        target = torch.tensor([[.5],[.7],[.9],[.4]], dtype=torch.float64)
        training = np.array([True,True,True,False])
        tr = dict(yield_scale=1., power=.5)
        cfg = FitConfig(adam_steps=5, lbfgs_steps=2)
        initial = {k:v.detach().clone() for k,v in make_model([2,2,1], seed=3).state_dict().items()}
        states = []
        for val in [.4, 50.]:
            y = target.clone(); y[-1] = val
            m = make_model([2,2,1], seed=3)
            m.load_state_dict(initial)
            _, final = fit(m, x, y, training, tr, cfg)
            states.append(final)
        for key in states[0]:
            torch.testing.assert_close(states[0][key], states[1][key], atol=0, rtol=0)

    def test_relative_noise_and_physical_gradient(self):
        a = torch.tensor([0.,1.,10.], dtype=torch.float64).repeat(100000,1)
        b = perturb_yields(a, .02, torch.Generator().manual_seed(6))
        self.assertTrue(torch.equal(b[:,0], a[:,0]))
        np.testing.assert_allclose((b[:,1:]/a[:,1:]-1).std(dim=0).numpy(), [.02,.02], atol=.0004)
        raw = torch.tensor([.3,.6], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([.2,.7], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(lambda r: mixed_loss(r,target,dict(yield_scale=2.,power=.5),.1,1.), (raw,)))


if __name__ == '__main__':
    unittest.main()
