"""Numerical and support-contract checks for physics output diagnostics."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from interpretability.observables import compute_observables, log_third_difference


def prediction_table(rows):
    records = []
    for i, row in enumerate(rows):
        entry = dict(model_id="v1", stage="finetuned", family="v", seed=1,
                     dataset="235UALL", source="JENDL", row_id=i, split="val",
                     group_id=str(i), Z=50, N=80, A=130, E=1.0,
                     Yield_ref=2.0, Error_ref=0.5, Yield_physical=2.0,
                     Yield_post=2.0, pred_norm=0.0, target_inverse=1.0,
                     clipped=False, invalid=False, coordinate_in_train=False)
        entry.update(row)
        entry["A"] = entry["Z"] + entry["N"]
        records.append(entry)
    return pd.DataFrame.from_records(records)


def scope(table, source="JENDL", split="val"):
    return table.loc[(table["source"] == source) & (table["split"] == split) & (table["support_scope"] == "by_split")]


class LogD3Tests(unittest.TestCase):
    def test_quadratic_log_background_cancels(self):
        charges = np.arange(40, 49)
        amplitude = 0.17
        yields = np.exp(-3 + 0.02*charges - 0.0007*charges**2 + amplitude*(-1.0)**charges)
        result = log_third_difference(charges, yields)
        np.testing.assert_allclose(result["D3"], amplitude, atol=1e-14)
        self.assertTrue((result["status"] == "ok").all())

    def test_gaps_and_nonpositive_values_are_not_filled(self):
        gap = log_third_difference([40, 41, 43, 44], [1, 1, 1, 1])
        self.assertEqual(gap["status"].tolist(), ["missing_charge", "missing_charge"])
        self.assertTrue(gap["D3"].isna().all())
        zero = log_third_difference([40, 41, 42, 43], [1, 1, 0, 1])
        self.assertEqual(zero.iloc[0]["status"], "nonpositive_or_below_threshold")
        self.assertTrue(np.isnan(zero.iloc[0]["D3"]))

    def test_duplicate_charges_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            log_third_difference([40, 40, 41, 42], [1, 2, 3, 4])


class ObservableTests(unittest.TestCase):
    def test_duplicate_coordinates_average_without_source_or_split_pooling(self):
        frame = prediction_table([
            dict(Yield_ref=10., Yield_physical=12.),
            dict(Yield_ref=30., Yield_physical=12.),
            dict(Yield_ref=100., Yield_physical=12., split="train"),
            dict(Yield_ref=200., Yield_physical=12., source="supplement"),
            dict(Z=51, Yield_ref=4., Yield_physical=6.),
        ])
        tables = compute_observables(frame)
        charge = scope(tables["charge_yields"])
        row = charge.loc[charge["Z"] == 50].iloc[0]
        self.assertEqual(row["Yield_ref"], 20.)
        self.assertEqual(row["Yield_pred"], 12.)
        self.assertEqual(row["n_duplicate_records"], 1)
        self.assertEqual(row["n_nuclei_observed"], 1)
        all_rows = tables["charge_yields"].query("source == 'JENDL' and support_scope == 'all_rows' and Z == 50").iloc[0]
        self.assertAlmostEqual(all_rows["Yield_ref"], 140/3)
        self.assertEqual(scope(tables["charge_yields"], "supplement").iloc[0]["Yield_ref"], 200.)
        global_asymmetry = scope(tables["odd_even"]).query("axis == 'Z'").iloc[0]
        self.assertAlmostEqual(global_asymmetry["asymmetry_ref"], (20-4)/24)
        self.assertAlmostEqual(global_asymmetry["asymmetry_pred"], (12-6)/18)

    def test_invalid_predictions_keep_same_paired_aggregate_support(self):
        frame = prediction_table([
            dict(Z=50, N=80, Yield_ref=10., Yield_physical=8.),
            dict(Z=50, N=81, Yield_ref=100., Yield_physical=np.nan, invalid=True),
            *[dict(Z=z, Yield_ref=5., Yield_physical=5.) for z in [51, 52, 53]],
        ])
        tables = compute_observables(frame)
        first = scope(tables["charge_yields"]).query("Z == 50").iloc[0]
        self.assertEqual(first["Yield_ref"], 10.)
        self.assertEqual(first["Yield_pred"], 8.)
        self.assertEqual(first["n_nuclei_observed"], 2)
        self.assertEqual(first["n_nuclei_paired"], 1)
        self.assertEqual(first["status"], "partial_pair_support")
        d3 = scope(tables["log_d3"]).iloc[0]
        self.assertEqual(d3["status"], "incomplete_pair_support")
        self.assertTrue(np.isnan(d3["D3_pred"]))
        coverage = scope(tables["log_d3_coverage"]).iloc[0]
        self.assertEqual(coverage["n_valid_windows"], 0)
        self.assertEqual(coverage["n_incomplete_pair_windows"], 1)

    def test_energy_deltas_use_adjacent_available_energies_and_duplicate_means(self):
        frame = prediction_table([
            dict(E=1, Yield_ref=1, Yield_physical=2),
            dict(E=1, Yield_ref=3, Yield_physical=2),
            dict(E=4, Yield_ref=8, Yield_physical=11),
            dict(E=4, Yield_ref=20, Yield_physical=20, source="supplement"),
        ])
        result = scope(compute_observables(frame, {"energy_unit": "MeV"})["energy_deltas"])
        self.assertEqual(len(result), 1)
        row = result.iloc[0]
        self.assertEqual(row["delta_E"], 3)
        self.assertEqual(row["delta_Yield_ref"], 6)
        self.assertEqual(row["slope_ref"], 2)
        self.assertEqual(row["slope_pred"], 3)
        self.assertEqual(row["energy_unit"], "MeV")

    def test_point_metrics_stratify_overlap_and_preserve_observation_rows(self):
        frame = prediction_table([
            dict(Yield_ref=2, Yield_physical=4, coordinate_in_train=True),
            dict(Yield_ref=2, Yield_physical=2, coordinate_in_train=False),
        ])
        result = scope(compute_observables(frame)["point_metrics"])
        all_values = result.query("stratum == 'all'").iloc[0]
        self.assertEqual(all_values["n_rows"], 2)
        self.assertAlmostEqual(all_values["rmse"], np.sqrt(2))
        overlap = result.loc[(result["stratum"] == "coordinate_overlap") & (result["coordinate_in_train"] == True)].iloc[0]
        self.assertEqual(overlap["mae"], 2)

    def test_postprocessing_metrics_explicitly_include_flagged_clipped_values(self):
        frame = prediction_table([dict(Yield_physical=np.nan, Yield_post=0., Yield_ref=2., invalid=True, clipped=True)])
        physical = scope(compute_observables(frame)["point_metrics"]).query("stratum == 'all'").iloc[0]
        post = scope(compute_observables(frame, {"prediction_column": "Yield_post"})["point_metrics"]).query("stratum == 'all'").iloc[0]
        self.assertEqual(physical["n_valid"], 0)
        self.assertEqual(post["n_valid"], 1)
        self.assertEqual(post["mae"], 2)
        self.assertEqual(post["n_invalid"], 1)
        self.assertTrue(post["flagged_invalid_included"])

    def test_shell_regions_are_explicit_descriptive_bands(self):
        frame = prediction_table([dict(Z=z) for z in [46, 48, 50, 52, 54]])
        options = {"shell_regions": [dict(name="Z50_narrow", axis="Z", center=50, half_width=2, control_gap=1, control_width=1)]}
        shell = scope(compute_observables(frame, options)["shell_metrics"])
        self.assertEqual(shell.query("region_role == 'candidate_band'").iloc[0]["n_rows"], 3)
        self.assertEqual(shell.query("region_role == 'adjacent_band_unmatched'").iloc[0]["n_rows"], 2)
        self.assertTrue(shell["interpretation"].str.contains("not_causal").all())

    def test_input_is_not_mutated_and_invalid_nucleus_fails(self):
        frame = prediction_table([{}])
        original = frame.copy(deep=True)
        tables = compute_observables(frame)
        pd.testing.assert_frame_equal(frame, original)
        self.assertEqual(scope(tables["log_d3_coverage"]).iloc[0]["status"], "insufficient_charge_span")
        frame.loc[0, "N"] = 0
        with self.assertRaisesRegex(ValueError, "N must equal"):
            compute_observables(frame)

    def test_all_rows_pools_training_membership_but_keeps_external_identity(self):
        frame = prediction_table([
            dict(split="train", model_training_split="train", split_id="saved42", Yield_ref=2),
            dict(split="val", model_training_split="val", split_id="saved42", Yield_ref=4),
            dict(model_id="gef", split="train", model_training_split="external", split_id="saved42"),
            dict(model_id="gef", split="val", model_training_split="external", split_id="saved42"),
        ])
        charge = compute_observables(frame)["charge_yields"]
        pooled = charge.query("model_id == 'v1' and support_scope == 'all_rows'").iloc[0]
        self.assertEqual(pooled["Yield_ref"], 3)
        self.assertEqual(pooled["model_training_split"], "pooled_training_membership")
        self.assertEqual(pooled["split_id"], "saved42")
        external = charge.query("model_id == 'gef' and support_scope == 'all_rows'").iloc[0]
        self.assertEqual(external["model_training_split"], "external")


if __name__ == "__main__":
    unittest.main()
