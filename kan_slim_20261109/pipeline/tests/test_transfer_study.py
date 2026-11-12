"""Protocol tests for frozen-data transfer controls; no model training needed."""

import copy
import hashlib
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from interpretability import transfer_study as study


class TransferControlTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "pipeline" / "src").mkdir(parents=True)
        (self.root / "pipeline" / "src" / "02_train.py").write_text("# fixture", encoding="utf-8")
        self.source_variant = "v1_ft_235UALL_power_delta_np"
        self.pretrained_variant = "v1_gef_isomer_delta_np"
        self.cfg = {
            "experiment": {"name": self.source_variant},
            "data": {"features": ["Z_norm", "A_norm", "E_norm"],
                     "split": {"mode": "held_out", "val_from_first_n": 12, "seed": 42}},
            "target": {"space": "raw", "power": 0.35},
            "model": {"hidden_layers": [16, 16], "grid": 5, "k": 3, "seed": 1},
            "finetune": {"init_from": self.pretrained_variant,
                         "reuse_scalers_from": self.pretrained_variant, "freeze": []},
            "train": {"epochs": 2000, "resume": True, "batch_size": 512,
                      "criterion": {"type": "MSE"}, "optimizer": {"type": "AdamW", "lr": 0.001},
                      "early_stopping": {"monitor": "val_loss", "patience": 100},
                      "scheduler": {"type": "CosineAnnealingWarmRestarts", "T_0": 400},
                      "lbfgs": {"enabled": False}},
        }
        self.val = np.array([9, 1, 5])
        self.train = np.array([10, 8, 0, 2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 16, 17, 18, 19])
        X = np.arange(60, dtype=np.float32).reshape(20, 3)
        y = np.arange(20, dtype=np.float32).reshape(-1, 1) / 20
        self.data = {
            "X_train": X[self.train], "y_train": y[self.train],
            "X_val": X[self.val], "y_val": y[self.val],
            "device": "cuda", "feature_names": self.cfg["data"]["features"],
            "scalers": {"Yield_power": {"mean": np.array([2.0]), "scale": np.array([3.0])}},
            "raw_data": {"E_original": np.repeat(np.arange(5, dtype=float), 4),
                         "Error": np.arange(20, dtype=np.float32), "aug_source_index": None},
            "data_info": {"config": self.cfg, "n_samples": 20, "n_train": 17, "n_val": 3,
                          "variant": self.source_variant, "target_key": "Yield_power",
                          "split": {"mode": "held_out", "val_from_first_n": 12,
                                    "train_indices": self.train, "val_indices": self.val,
                                    "error_train": self.train.astype(np.float32).reshape(-1, 1),
                                    "error_val": self.val.astype(np.float32).reshape(-1, 1)}},
        }
        self.source_path = self.root / "pipeline" / "output" / self.source_variant / "data" / f"preprocessed_{self.source_variant}.pkl"
        self.source_path.parent.mkdir(parents=True)
        self.write_source()
        for variant in (self.source_variant, self.pretrained_variant):
            path = self.root / "pipeline" / "output" / variant / "models" / f"kan_best_{variant}.pth"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"original checkpoint fixture")
        self.original_hash = hashlib.sha256(self.source_path.read_bytes()).hexdigest()
        self.patcher = patch.object(study, "_checkpoint", side_effect=self.checkpoint)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def write_source(self):
        self.source_path.write_bytes(pickle.dumps(self.data))

    def checkpoint(self, path):
        return {"config": copy.deepcopy(self.cfg), "actual_grid": 15, "epoch": 80,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "path": str(path)}

    def prepare(self, options=None, destination="controls"):
        return study.prepare_controls(self.root, self.root / destination,
                                      families=("v",), seeds=(1,), options=options)

    def test_default_preserves_actual_arrays_scalers_indices_and_sources(self):
        manifest = self.prepare()
        self.assertEqual(manifest["status"], "prepared_not_trained")
        self.assertTrue(manifest["source_files_unchanged"])
        record = manifest["controls"][0]
        prepared = pickle.loads(Path(record["prepared_data_path"]).read_bytes())
        config = yaml.safe_load(Path(record["config_path"]).read_text(encoding="utf-8"))
        for key in ("X_train", "y_train", "X_val", "y_val"):
            np.testing.assert_array_equal(prepared[key], self.data[key])
        self.assertEqual(pickle.dumps(prepared["scalers"]), pickle.dumps(self.data["scalers"]))
        np.testing.assert_array_equal(prepared["data_info"]["split"]["train_indices"], self.train)
        np.testing.assert_array_equal(prepared["data_info"]["split"]["val_indices"], self.val)
        self.assertEqual(prepared["device"], "cpu")
        self.assertEqual(prepared["data_info"]["device"], "cpu")
        self.assertIsNone(config["finetune"]["init_from"])
        self.assertEqual(config["finetune"]["reuse_scalers_from"], self.pretrained_variant)
        self.assertFalse(config["train"]["resume"])
        self.assertEqual(config["model"]["grid"], 15)  # Actual pretrained grid, not stale config 5.
        self.assertEqual(config["train"]["epochs"], 2000)
        self.assertTrue(record["budget"]["comparison_with_saved_full_transfer_eligible"])
        self.assertEqual(hashlib.sha256(self.source_path.read_bytes()).hexdigest(), self.original_hash)
        self.assertFalse((Path(record["output_dir"]) / "models").exists())
        self.assertEqual(record["command_argv"][-2:], ["--config", record["config_path"]])

    def test_learning_curves_are_nested_keep_all_energies_and_pair_exactly(self):
        manifest = self.prepare({"learning_fractions": [0.1, 0.5, 1.0], "arms": ["scratch", "transfer"]})
        previous = set()
        for fraction in (0.1, 0.5, 1.0):
            pair = [r for r in manifest["controls"] if r["jendl_fraction_requested"] == fraction]
            self.assertEqual(len(pair), 2)
            self.assertEqual(pair[0]["train_indices_sha256"], pair[1]["train_indices_sha256"])
            self.assertEqual(pair[0]["scalers_pickle_sha256"], pair[1]["scalers_pickle_sha256"])
            prepared = pickle.loads(Path(pair[0]["prepared_data_path"]).read_bytes())
            split = prepared["data_info"]["split"]
            train = split["train_indices"]
            np.testing.assert_array_equal(train[train >= 12], np.arange(12, 20))
            np.testing.assert_array_equal(split["val_indices"], self.val)
            np.testing.assert_array_equal(prepared["X_val"], self.data["X_val"])
            np.testing.assert_array_equal(split["error_train"].flatten(), train)
            self.assertTrue(previous.issubset(set(train)))
            previous = set(train)
            self.assertEqual(set(self.data["raw_data"]["E_original"][train[train < 12]]), {0, 1, 2})
            indices = np.load(pair[0]["indices_path"])
            np.testing.assert_array_equal(indices["train_indices"], train)
            np.testing.assert_array_equal(indices["original_train_indices"], self.train)
            self.assertEqual(len(train) + len(split["omitted_train_indices"]), len(self.train))
            transfer_config = yaml.safe_load(Path(pair[1]["config_path"]).read_text(encoding="utf-8"))
            self.assertTrue(Path(transfer_config["finetune"]["init_from"]).is_absolute())
        self.assertEqual(previous, set(self.train))

    def test_sampling_is_reproducible_across_fraction_requests(self):
        first = study.nested_jendl_positions(self.data, [0.1, 0.5, 1.0], 123)
        second = study.nested_jendl_positions(self.data, [0.5], 123)
        np.testing.assert_array_equal(first[0.5], second[0.5])
        np.testing.assert_array_equal(first[1.0], np.arange(len(self.train)))

    def test_smoke_budget_is_explicitly_incomparable(self):
        self.cfg["train"]["lbfgs"]["enabled"] = True
        self.write_source()
        record = self.prepare({"epochs_override": 2})["controls"][0]
        self.assertTrue(record["budget"]["smoke_only"])
        self.assertFalse(record["budget"]["comparison_with_saved_full_transfer_eligible"])
        self.assertEqual(record["budget"]["source_target_max_epochs"], 2000)
        config = yaml.safe_load(Path(record["config_path"]).read_text(encoding="utf-8"))
        self.assertEqual(config["train"]["epochs"], 2)
        self.assertEqual(config["train"]["snapshot_epochs"], [0, 1, 2])
        self.assertFalse(config["train"]["lbfgs"]["enabled"])

    def test_repeated_preparation_refuses_overwrite(self):
        manifest = self.prepare()
        path = Path(manifest["controls"][0]["prepared_data_path"])
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(path.read_bytes(), before)

    def test_invalid_split_and_options_fail_before_writing(self):
        with self.assertRaises(ValueError):
            self.prepare({"learning_fractions": [0]})
        self.assertFalse((self.root / "controls").exists())
        self.data["data_info"]["split"]["val_indices"] = np.array([13, 1, 5])
        self.write_source()
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse((self.root / "controls").exists())

    def test_gaussian_index_reconstruction_is_not_silently_used(self):
        self.cfg["train"]["criterion"]["type"] = "gaussian_nll"
        self.write_source()
        with self.assertRaisesRegex(ValueError, "reconstructs split indices"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
