from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from interpretability.charge_pilot import (aggregate_charge, pilot_split, make_model,
    prune_hidden, save_checkpoint, load_checkpoint, predict, prepare_arrays, fit_model, snapshot)


class ChargePilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def frame(self):
        return pd.DataFrame([dict(source='JENDL', E=e, Z=z, A=a,
                                  Yield_ref=float(z+a), Yield_post=float(z+a)/2)
                             for e in [0., .5, 14.] for z in range(23,72) for a in [100,101]])

    def test_aggregation_sums_yield_and_does_not_mix_sources(self):
        f = self.frame()
        supplement = f.iloc[[0]].copy()
        supplement['source'] = 'supplementary'
        supplement['Yield_ref'] = 1e6
        out = aggregate_charge(pd.concat([f, supplement], ignore_index=True))
        self.assertEqual(len(out), 147)
        self.assertTrue(out.n_A.eq(2).all())
        np.testing.assert_allclose(out.Yield, 2*out.Z+201)
        self.assertAlmostEqual(out.Yield.sum(), f.Yield_ref.sum())

    def test_missing_support_and_duplicate_nuclei_are_rejected(self):
        f = self.frame()
        with self.assertRaisesRegex(ValueError, 'common'):
            aggregate_charge(f.iloc[1:])
        with self.assertRaisesRegex(ValueError, 'unique'):
            aggregate_charge(pd.concat([f, f.iloc[[0]]]))

    def test_gef_aggregation_is_reference_sum_on_its_own_support(self):
        f=self.frame();f['source']='GEF'
        out=aggregate_charge(f,source='GEF')
        np.testing.assert_allclose(out.Yield,2*out.Z+201)
        self.assertEqual(len(out),147)

    def test_training_monitor_cannot_select_on_validation_labels(self):
        x=torch.linspace(-1,1,12,dtype=torch.float64)
        x=torch.column_stack([x,x**2])
        training=np.arange(12)<8
        target=(.5+.2*x[:,0])[:,None]
        alternate=target.clone();alternate[~training]=100
        first=make_model(2,[3,3],seed=5)
        second=make_model(2,[3,3],seed=5)
        second.load_state_dict(snapshot(first))
        transform=dict(yield_scale=1.,power=.5)
        for model,label in [(first,target),(second,alternate)]:
            fit_model(model,x,label,training,transform,adam_steps=20,lbfgs_steps=0,monitor='training')
        for key,value in snapshot(first).items():
            torch.testing.assert_close(value,snapshot(second)[key],atol=0,rtol=0)

    def test_split_keeps_aggregate_intact_and_all_charges_in_training(self):
        out = aggregate_charge(self.frame())
        out['split'] = pilot_split(out)
        self.assertTrue(out.split.eq('validation').any())
        self.assertEqual(set(out.Z), set(out.loc[out.split.eq('train'), 'Z']))
        self.assertFalse(out.duplicated(['Z','E']).any())
        for _, g in out[out.split.eq('validation')].groupby('E'):
            self.assertEqual(set(g.Z % 2), {0,1})
        x, y, training, transform = prepare_arrays(out)
        np.testing.assert_allclose(transform['yield_scale']*y[:,0].numpy()**2, out.Yield)
        self.assertEqual(transform['yield_scale'], out.loc[training, 'Yield'].max())

    def test_structural_pruning_equals_masking_removed_output_edges(self):
        model = make_model(4, [5,4], seed=3)
        with torch.no_grad():
            for name in ['node_bias', 'subnode_bias']:
                for tensor in getattr(model, name):
                    tensor.uniform_(-.3,.3)
            for name in ['node_scale', 'subnode_scale']:
                for tensor in getattr(model, name):
                    tensor.uniform_(.5,1.5)
            model.act_fun[1].mask[[1,3],0] = 0
        x = torch.randn(23,2,dtype=torch.float64).clamp(-1,1)
        expected = model(x).detach()
        smaller = prune_hidden(model, [0,2])
        self.assertEqual(smaller.width_in, [2,2,1])
        torch.testing.assert_close(smaller(x), expected, atol=1e-12, rtol=1e-12)
        self.assertEqual(model.width_in, [2,4,1])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'small.pth'
            transform = dict(yield_scale=3., power=.5)
            save_checkpoint(path, smaller, transform, {})
            loaded, data = load_checkpoint(path)
            np.testing.assert_allclose(predict(loaded,x,data['transform'])[0], predict(smaller,x,transform)[0], atol=0,rtol=0)


if __name__ == '__main__':
    unittest.main()
