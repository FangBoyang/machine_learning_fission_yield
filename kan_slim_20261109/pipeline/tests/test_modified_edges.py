from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.modified_edges import (NumericalSource, compile_exact, EdgeCore,
    AnchoredModel, numpy_predict, save_model, load_model, tensor)
from interpretability.split_grid_source import SplitGridSource


class ModifiedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_replacement_values_and_gradients_including_outer_support(self):
        source = NumericalSource(grids=(4, 3, 3))
        with torch.no_grad():
            for p in source.core.node_scale:
                p.uniform_(.6, 1.4)
            source.core.act_fun[0].mask[0, 0] = 0
        replacement = EdgeCore('modified', formula=compile_exact(source))
        rng = np.random.default_rng(11)
        x = tensor(rng.uniform([0., -9.], [94., 23.], size=(77, 2))).requires_grad_()
        a, b = source.raw(x), replacement(x)
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
        ga = torch.autograd.grad(a.sum(), x, retain_graph=True)[0]
        gb = torch.autograd.grad(b.sum(), x)[0]
        torch.testing.assert_close(ga, gb, atol=1e-9, rtol=1e-9)

    def test_anchor_blocks_energy_branch_and_initial_both_recovers_source(self):
        source = NumericalSource(grids=(4, 3, 3))
        formula = compile_exact(source)
        model = AnchoredModel('modified', 'modified', formula=formula)
        x = tensor([[33., 0.], [45., 5.], [57., 14.]])
        torch.testing.assert_close(model(x), source(x), atol=1e-10, rtol=1e-10)
        reference = tensor([[33., 14.], [54., 14.]])
        before = model(reference).detach()
        with torch.no_grad():
            for p in model.energy.parameters():
                p.add_(.2)
        torch.testing.assert_close(model(reference), before, atol=0, rtol=0)

    def test_independent_export_reload_and_all_arms_same_trainable_capacity(self):
        source = NumericalSource(grids=(4, 3, 3))
        f = compile_exact(source)
        x = tensor([[35., 1.], [46., 8.], [55., 14.]])
        counts = []
        for b, e in [('tanh', 'tanh'), ('modified', 'tanh'), ('tanh', 'modified'), ('modified', 'modified'), ('relu', 'relu')]:
            model = AnchoredModel(b, e, formula=f)
            counts.append(sum(p.numel() for p in model.parameters()))
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(.01)
            truth = model(x).detach().numpy()
            np.testing.assert_allclose(numpy_predict(model.export(), x[:, 0], x[:, 1]), truth, rtol=1e-11, atol=1e-11)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'model.pth'
                save_model(path, model, {})
                loaded, _ = load_model(path)
                torch.testing.assert_close(model(x), loaded(x), atol=0, rtol=0)
        self.assertEqual(set(counts), {122})

    def test_different_input_grids_compile_exactly_without_changing_charge_resolution(self):
        source=SplitGridSource(seed=2)
        first=source.core.act_fun[0]
        self.assertEqual(first.z_layer.num,24)
        self.assertEqual(first.e_layer.num,3)
        x=tensor(np.random.default_rng(5).uniform([10.,-3.],[80.,17.],size=(81,2))).requires_grad_()
        exact=EdgeCore('modified',formula=compile_exact(source))
        a,b=source.raw(x),exact(x)
        torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-9)
        ga=torch.autograd.grad(a.sum(),x,retain_graph=True)[0]
        gb=torch.autograd.grad(b.sum(),x)[0]
        torch.testing.assert_close(ga,gb,atol=1e-8,rtol=1e-8)


if __name__ == '__main__':
    unittest.main()
