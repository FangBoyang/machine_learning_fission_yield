"""Numerical checks for real pykan caches and reversible two-branch masks."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from kan import KAN

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from interpretability.attribution import analyze_structure, linear_cka
from interpretability.interventions import masked_edges, make_intervention_plan, run_interventions


class TinyAdapter:
    def __init__(self):
        self.features = ['Z_norm', 'E_norm']
        self.device, self.dtype, self.model_id = torch.device('cpu'), torch.float32, 'tiny'
        self.model = KAN(width=[2, 3, 1], grid=3, k=2, seed=7, save_act=False, auto_save=False)
        self.model.fix_symbolic(0, 0, 0, 'x', fit_params_bool=False, verbose=False, log_history=False)
        self.model.set_mode(0, 0, 0, 'sn')
        self.model.eval()

    def predict(self, X, batch_size=256):
        with torch.no_grad():
            y = self.model(torch.as_tensor(X, dtype=self.dtype)).numpy().ravel()
        return pd.DataFrame(dict(pred_norm=y, target_inverse=y,
            Yield_physical=y, Yield_post=np.maximum(y, 0), clipped=y < 0,
            invalid=~np.isfinite(y)))


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.adapter = TinyAdapter()
        self.X = np.random.default_rng(29).uniform(-.7, .7, (24, 2)).astype(np.float32)
        self.metadata = pd.DataFrame(dict(Z=np.tile([50, 51, 52], 8),
            A=np.tile([130, 131, 133], 8), E=np.repeat([1., 2.], 12)))

    def test_cka_rotation_scale_translation_and_degeneracy(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(60, 4))
        q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        self.assertAlmostEqual(linear_cka(x, 3*x@q+15), 1.0, places=12)
        self.assertLess(linear_cka(x, rng.normal(size=(60, 4))), 0.5)
        self.assertTrue(np.isnan(linear_cka(x, np.ones((60, 2)))))
        with self.assertRaises(ValueError):
            linear_cka(x, x[:20])

    def test_cache_contains_both_branches_and_analysis_restores_state(self):
        model = self.adapter.model
        before = {k: v.clone() for k, v in model.state_dict().items()}
        model.train()
        with tempfile.TemporaryDirectory() as folder:
            summary = analyze_structure(self.adapter, self.X, self.metadata, folder)
            self.assertEqual(summary['capture_max_abs_error'], 0)
            self.assertEqual(summary['branch_capture_max_abs_error'], 0)
            with torch.no_grad():
                t = torch.as_tensor(self.X)
                numeric = model.act_fun[0](t)[2].numpy()
                symbolic = model.symbolic_fun[0](t)[1].numpy()
            with np.load(summary['paths']['activations']) as cache:
                np.testing.assert_allclose(cache['edge_layer_0'], numeric+symbolic)
            self.assertGreater(np.max(np.abs(symbolic[:, 0, 0])), 0)
            edges = pd.read_csv(summary['paths']['edges'])
            self.assertEqual(len(edges), 2*3+3)
            self.assertTrue(np.isfinite(edges['attribution']).all())
            self.assertTrue(model.training)
            self.assertFalse(model.save_act)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(before[name], value), name)

    def test_two_branch_mask_restore_on_exception(self):
        model = self.adapter.model
        before = self.adapter.predict(self.X)['pred_norm'].to_numpy()
        numeric = model.act_fun[0].mask.detach().clone()
        symbolic = model.symbolic_fun[0].mask.detach().clone()
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with masked_edges(model, [(0, 0, 0)], dose=1):
                self.assertEqual(model.act_fun[0].mask[0, 0], 0)
                self.assertEqual(model.symbolic_fun[0].mask[0, 0], 0)
                with torch.no_grad():
                    t = torch.as_tensor(self.X)
                    self.assertTrue(torch.all(model.act_fun[0](t)[2][:, 0, 0] == 0))
                    self.assertTrue(torch.all(model.symbolic_fun[0](t)[1][:, 0, 0] == 0))
                raise RuntimeError('injected')
        self.assertTrue(torch.equal(numeric, model.act_fun[0].mask))
        self.assertTrue(torch.equal(symbolic, model.symbolic_fun[0].mask))
        np.testing.assert_array_equal(before, self.adapter.predict(self.X)['pred_norm'])
        with self.assertRaises(IndexError):
            with masked_edges(model, [(0, 0, 0), (0, 100, 0)]):
                pass
        self.assertTrue(torch.equal(numeric, model.act_fun[0].mask))
        self.assertTrue(torch.equal(symbolic, model.symbolic_fun[0].mask))

    def test_control_plan_and_full_predictions_are_reproducible(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = analyze_structure(self.adapter, self.X, self.metadata, Path(folder)/'structure')
            edges = pd.read_csv(summary['paths']['edges'])
            plan = make_intervention_plan(edges, top_k=1, repeats=2, seed=19)
            pd.testing.assert_frame_equal(plan, make_intervention_plan(edges, top_k=1, repeats=2, seed=19))
            candidate = plan.loc[plan['kind'] == 'candidate'].iloc[0]
            self.assertTrue((plan['layer'] == candidate['layer']).all())
            self.assertFalse((plan.loc[plan['kind'] != 'candidate', 'edge_id'] == candidate['edge_id']).any())
            out = run_interventions(self.adapter, self.X, self.metadata, edges,
                Path(folder)/'interventions', dict(top_k=1, repeats=2, seed=19, doses=[.5, 1.]))
            self.assertEqual(out['summary']['restored_max_abs_error'], 0)
            self.assertTrue(out['summary']['masks_restored_exactly'])
            self.assertEqual(len(out['predictions']), len(self.X)*(1+5*2))
            self.assertTrue(out['summary']['paths']['predictions'].endswith('.csv.gz'))
            self.assertEqual(len(pd.read_csv(out['summary']['paths']['predictions'])), len(out['predictions']))
            self.assertTrue((out['effects']['rms_output_change'] > 0).any())
            baseline = out['predictions'].loc[out['predictions']['kind'] == 'baseline']
            np.testing.assert_allclose(baseline['pred_norm'], self.adapter.predict(self.X)['pred_norm'])


if __name__ == '__main__':
    unittest.main()
