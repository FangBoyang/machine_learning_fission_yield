"""Scientific comparison checks: known errors, coverage and matched controls."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from interpretability.audit import label_split, validate_split, validate_preprocessing
from interpretability.model_adapter import model_identity
from interpretability.observables import compute_observables
from interpretability.quantification import (measurement_units, score_units, compare_units,
    intervention_contrasts, model_pairs, seed_summary)
from interpretability.runner import attach_predictions


def identity(seed=1, stage='finetuned'):
    return dict(model_id=f'v{seed}_{stage}', family='v', seed=seed, stage=stage,
                arm='full_transfer' if stage == 'finetuned' else 'gef_only', jendl_fraction=1.)


def units(errors):
    error = np.asarray(errors, float)
    return pd.DataFrame(dict(dataset='target', source='JENDL', split_id='fixed',
        support_scope='by_split', split='val', prediction_column='Yield_post',
        metric='yield_rmse', unit_id=[str(i) for i in range(len(error))],
        reference=np.ones(len(error)), prediction=1+error, valid=np.isfinite(error), error=error))


class QuantificationTests(unittest.TestCase):
    def test_pair_reduces_both_models_on_the_finite_intersection(self):
        result = compare_units(units([2., 100.]), units([1., np.nan])).iloc[0]
        self.assertEqual(result.n_common, 1)
        self.assertEqual(result.n_units_union, 2)
        self.assertEqual(result.left_value, 2.)
        self.assertEqual(result.right_value, 1.)
        self.assertEqual(result.delta_right_minus_left, -1.)

    def test_pair_rejects_different_references(self):
        other = units([1.])
        other['reference'] = 3.
        with self.assertRaisesRegex(ValueError, 'References disagree'):
            compare_units(units([2.]), other)

    def test_physics_units_recover_known_log_parity_amplitude_error(self):
        records = []
        for e in [1., 3.]:
            for z in range(40, 47):
                ref = np.exp(.1*(-1.)**z) * e
                pred = np.exp(.2*(-1.)**z) * e
                records.append(dict(**identity(), dataset='target', source='JENDL', split_id='fixed',
                    split='val', model_training_split='val', row_id=len(records), Z=z, N=80, A=z+80,
                    E=e, Yield_ref=ref, Yield_post=pred, Yield_physical=pred, invalid=False, clipped=False))
        frame = pd.DataFrame(records)
        options = dict(prediction_column='Yield_post')
        measurements = measurement_units(frame, compute_observables(frame, options), options)
        scores = score_units(measurements, identity())
        d3 = scores.query("metric == 'D3_rmse' and split == 'val'").iloc[0]
        self.assertAlmostEqual(d3.value, .1, places=12)
        self.assertEqual(d3.n_valid, 8)
        energy = scores.query("metric == 'energy_delta_rmse' and split == 'val'").iloc[0]
        self.assertEqual(energy.n_valid, 7)

    def test_empty_common_support_is_not_zero_error(self):
        result = compare_units(units([np.nan]), units([1.])).iloc[0]
        self.assertEqual(result.n_common, 0)
        self.assertTrue(np.isnan(result.delta_right_minus_left))

    def test_interventions_share_support_and_deduplicate_control_draws(self):
        plan = pd.DataFrame([
            dict(candidate='edge0', scenario='candidate0', kind='candidate', edge_id='edge0'),
            dict(candidate='edge0', scenario='random0', kind='random_same_layer', edge_id='edge1'),
            dict(candidate='edge0', scenario='random1', kind='random_same_layer', edge_id='edge1'),
            dict(candidate='edge0', scenario='nearest0', kind='nearest_attribution', edge_id='edge2')])
        scenarios = {('baseline', 0.): units([0., 0.]), ('candidate0', 1.): units([1., 4.]),
                     ('random0', 1.): units([.5, np.nan]), ('random1', 1.): units([.5, np.nan]),
                     ('nearest0', 1.): units([.25, 2.])}
        effects, contrasts = intervention_contrasts(scenarios, plan, identity())
        self.assertTrue((effects.n_common == 1).all())
        random = contrasts.query("control_kind == 'random_same_layer'").iloc[0]
        self.assertEqual(random.n_control_draws, 2)
        self.assertEqual(random.n_unique_controls, 1)
        self.assertEqual(random.candidate_minus_control_mean, .5)

    def test_seed_bootstrap_is_reproducible_and_single_seed_has_no_interval(self):
        rows = []
        for seed, delta in [(1, -1.), (2, -2.), (3, -3.)]:
            row = compare_units(units([4.]), units([4.+delta]))
            row = row.assign(family='v', seed=seed, arm='full_transfer', jendl_fraction=1., comparison='adaptation')
            rows.append(row)
        data = pd.concat(rows, ignore_index=True)
        a = seed_summary(data, paired=True, bootstrap_samples=100, seed=42)
        b = seed_summary(data, paired=True, bootstrap_samples=100, seed=42)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(a.iloc[0]['mean'], -2.)
        one = seed_summary(data.iloc[:1], paired=True)
        self.assertTrue(np.isnan(one.iloc[0].bootstrap_seed_mean_low))
        with self.assertRaisesRegex(ValueError, 'Multiple models'):
            seed_summary(pd.concat([data, data.iloc[:1]]), paired=True)

    def test_control_metadata_does_not_depend_on_prefix(self):
        cfg = dict(model=dict(seed=3), interpretability_control=dict(source_variant='w3_ft_235UALL_power',
                   arm='scratch', jendl_fraction=.25))
        result = model_identity('custom_run_01', cfg)
        self.assertEqual((result['family'], result['stage'], result['jendl_fraction']), ('w', 'scratch', .25))

    def test_ambiguous_model_pair_fails(self):
        a, b, c = identity(stage='pretrained'), identity(), identity(stage='pretrained')
        c['model_id'] = 'different_pretraining'
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            model_pairs([a, b, c])

    def test_omitted_rows_remain_outside_training(self):
        pdata = dict(data_info=dict(split=dict(train_indices=[0, 3], val_indices=[1], omitted_train_indices=[2]),
                     control_provenance=dict(arm='scratch')), X_train=np.zeros((2, 1)), X_val=np.zeros((1, 1)))
        train, val = validate_split(pdata, 4, jendl_rows=3)
        labelled = label_split(pd.DataFrame(dict(group_id=['a', 'b', 'c', 'd'])), train, val)
        self.assertEqual(labelled.split.tolist(), ['train', 'val', 'omitted', 'train'])
        pdata['data_info']['split']['omitted_train_indices'] = [0]
        with self.assertRaisesRegex(ValueError, 'complete row partition'):
            validate_split(pdata, 4, jendl_rows=3)

    def test_subset_prediction_keeps_evaluation_split_and_actual_membership(self):
        adapter = SimpleNamespace(**dict(identity(), stage='scratch'),
            info=dict(split=dict(train_indices=[0, 3], val_indices=[1])), training_groups={'a', 'd'})
        frame = pd.DataFrame(dict(dataset='target', row_id=range(4), group_id=['a', 'b', 'c', 'd'],
                                  split=['train', 'val', 'train', 'train'], coordinate_in_train=True))
        out = attach_predictions(adapter, frame, pd.DataFrame(dict(Yield_post=[1., 2., 3., 4.])))
        self.assertEqual(out.model_training_split.tolist(), ['train', 'val', 'omitted', 'train'])
        self.assertEqual(out.split.tolist(), frame.split.tolist())
        self.assertEqual(out.coordinate_in_train.tolist(), [True, False, False, True])

    def test_preprocessing_checks_selected_arrays_and_original_order(self):
        X = np.arange(6, dtype=np.float32).reshape(-1, 1)
        split = dict(train_indices=np.array([3, 4]), val_indices=np.array([1, 2, 5]), omitted_train_indices=np.array([0]))
        info = dict(split=split, control_provenance=dict(arm='scratch'))
        data = dict(data_info=info, X_train=X[[3, 4]].copy(), X_val=X[[1, 2, 5]].copy(),
                    y_train=X[[3, 4]].copy(), y_val=X[[1, 2, 5]].copy())
        adapter = SimpleNamespace(pdata=data, info=info, encode=lambda frame: X,
            model_id='subset', space='raw', power=1., target_key='target', config={},
            scalers={'target': SimpleNamespace(transform=lambda value: value)})
        frame = pd.DataFrame(dict(dataset=['target']*6))
        raw = pd.DataFrame(dict(Yield_ref=X.ravel()))
        expected = dict(train_indices=np.array([3, 0, 4]), val_indices=np.array([1, 2, 5]))
        with patch('interpretability.audit.apply_split', return_value=(expected,)):
            self.assertTrue(validate_preprocessing(adapter, frame, raw)['split_indices_match_config'])
            data['X_train'][0, 0] = 100.
            with self.assertRaisesRegex(ValueError, 'features differ'):
                validate_preprocessing(adapter, frame, raw)


if __name__ == '__main__':
    unittest.main()
