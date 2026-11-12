"""Prepare matched target-stage controls without changing saved data or weights.

The saved fine-tuning split is authoritative.  Preparation never calls the
preprocessor or fits a scaler.  Learning curves subsample only JENDL training
rows, stratified by incident neutron energy, and keep every supplementary row.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml


DEFAULT_SNAPSHOTS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _array_hash(value: Any) -> str:
    array = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(str(array.shape).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def _checkpoint(path: Path) -> dict:
    # These are existing, trusted project checkpoints, not downloaded objects.
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint:
        raise ValueError(f"Checkpoint has no embedded config: {path}")
    cfg = checkpoint["config"]
    k = int(cfg["model"]["k"])
    state = checkpoint["model_state"]
    grid = int(state["act_fun.0.coef"].shape[-1]) - k
    if grid <= 0 or int(state["act_fun.0.grid"].shape[-1]) != grid + 2 * k + 1:
        raise ValueError(f"Cannot infer actual spline grid: {path}")
    return {"config": cfg, "actual_grid": grid, "epoch": checkpoint.get("epoch"),
            "sha256": _sha256(path), "path": str(path)}


def _model_path(root: Path, variant: str) -> Path:
    for stage in ("best", "final"):
        path = root / "pipeline" / "output" / variant / "models" / f"kan_{stage}_{variant}.pth"
        if path.is_file():
            return path
    raise FileNotFoundError(f"No best/final checkpoint for {variant}")


def _saved_split(data: dict) -> tuple[np.ndarray, np.ndarray, int, int]:
    info = data["data_info"]
    split = info.get("split", {})
    if split.get("mode") != "held_out":
        raise ValueError("Controls require the saved JENDL held_out split")
    train_raw = np.asarray(split.get("train_indices"))
    val_raw = np.asarray(split.get("val_indices"))
    if train_raw.ndim != 1 or val_raw.ndim != 1:
        raise ValueError("Saved train_indices and val_indices must be one-dimensional")
    if train_raw.dtype.kind not in "iu" or val_raw.dtype.kind not in "iu":
        raise ValueError("Saved split indices must be integers")
    train = train_raw.astype(np.int64, copy=False)
    val = val_raw.astype(np.int64, copy=False)
    n = int(info["n_samples"])
    boundary = int(split.get("val_from_first_n", 0))
    if not 0 < boundary < n or not len(val):
        raise ValueError("Saved split must have JENDL validation and supplementary training rows")
    if len(train) != len(data["X_train"]) or len(train) != len(data["y_train"]):
        raise ValueError("Saved training indices are not aligned with training arrays")
    if len(val) != len(data["X_val"]) or len(val) != len(data["y_val"]):
        raise ValueError("Saved validation indices are not aligned with validation arrays")
    if not np.array_equal(np.sort(np.concatenate([train, val])), np.arange(n)):
        raise ValueError("Saved train/val indices must partition the original rows exactly")
    if np.any(val >= boundary):
        raise ValueError("Validation includes supplementary rows; expected JENDL-only validation")
    if not np.array_equal(np.sort(train[train >= boundary]), np.arange(boundary, n)):
        raise ValueError("Saved split does not retain all supplementary rows in training")
    if data.get("raw_data", {}).get("aug_source_index") is not None:
        raise ValueError("Augmented data needs a separate source-aware sampling protocol")
    return train, val, boundary, n


def nested_jendl_positions(data: dict, fractions=(0.1, 0.25, 0.5, 1.0),
                           sampling_seed: int = 42) -> dict[float, np.ndarray]:
    """Return positions in saved X_train; preserve row order and energy coverage.

    Each energy stratum has one fixed random ordering.  Taking increasingly long
    prefixes makes the subsets nested; ceil/minimum-one keeps small strata.
    The original validation set is never sampled or consulted for selection.
    """
    train, _, boundary, n = _saved_split(data)
    fractions = sorted(set(float(fraction) for fraction in fractions))
    if not fractions or any(not math.isfinite(f) or not 0 < f <= 1 for f in fractions):
        raise ValueError("learning_fractions must be nonempty and within (0, 1]")
    energies = np.asarray(data.get("raw_data", {}).get("E_original"), dtype=float)
    if energies.shape != (n,) or not np.all(np.isfinite(energies)):
        raise ValueError("Finite per-row incident neutron energy E_original is required")
    jendl_positions = np.flatnonzero(train < boundary)
    rng = np.random.RandomState(int(sampling_seed))
    strata = []
    for energy in np.unique(energies[train[jendl_positions]]):
        positions = jendl_positions[energies[train[jendl_positions]] == energy]
        # Canonical source-row ordering makes subsets insensitive to storage order.
        positions = positions[np.argsort(train[positions])]
        strata.append(rng.permutation(positions))
    subsets = {}
    for fraction in fractions:
        keep = train >= boundary
        for ordered in strata:
            count = min(len(ordered), max(1, math.ceil(fraction * len(ordered))))
            keep[ordered[:count]] = True
        subsets[fraction] = np.flatnonzero(keep)
    return subsets


def _powershell_command(argv: list[str]) -> str:
    return "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in argv)


def _safe_prefix(destination: Path, requested: str | None) -> str:
    if requested is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,75}", requested):
            raise ValueError("name_prefix must be 1-76 ASCII letters, digits, '_' or '-'")
        return requested
    label = re.sub(r"[^a-zA-Z0-9_-]", "_", destination.name)[:32] or "controls"
    digest = hashlib.sha256(str(destination).encode()).hexdigest()[:8]
    return f"interp_{label}_{digest}"


def prepare_controls(root: Path, destination: Path, families=("w",),
                     seeds=(1, 2, 3, 4, 5, 6), options=None) -> dict:
    """Create self-contained configs and frozen preprocessing copies; never train.

    Options: device (cpu), learning_fractions ([1.0]), sampling_seed (42),
    arms ([scratch], optionally transfer), epochs_override (explicit smoke only),
    name_prefix, num_threads (4), snapshot_epochs, python_executable.
    Configs/manifests go in destination; data/model paths use fresh, flat variants
    under root/pipeline/output, compatible with the existing 02_train.py entry.
    Repeated preparation into the same destination is rejected, never overwritten.
    """
    root, destination = Path(root).resolve(), Path(destination).resolve()
    options = dict(options or {})
    allowed = {"device", "learning_fractions", "sampling_seed", "arms", "epochs_override",
               "name_prefix", "num_threads", "snapshot_epochs", "python_executable"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown control preparation options: {sorted(unknown)}")
    families, seeds = tuple(families), tuple(int(seed) for seed in seeds)
    if not families or len(set(families)) != len(families) or any(f not in ("v", "w") for f in families):
        raise ValueError("families must contain unique v/w values")
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in range(1, 7) for s in seeds):
        raise ValueError("seeds must contain unique values from 1 through 6")
    arms = tuple(options.get("arms", ("scratch",)))
    if not arms or len(set(arms)) != len(arms) or any(arm not in ("scratch", "transfer") for arm in arms):
        raise ValueError("arms must contain unique scratch/transfer values")
    device = str(options.get("device", "cpu"))
    if device != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?", device):
        raise ValueError("device must be cpu, cuda or cuda:<index>")
    num_threads = int(options.get("num_threads", 4))
    if num_threads < 1:
        raise ValueError("num_threads must be positive")
    epochs_override = options.get("epochs_override")
    if epochs_override is not None:
        if isinstance(epochs_override, bool) or int(epochs_override) != epochs_override or int(epochs_override) < 1:
            raise ValueError("epochs_override must be a positive integer")
        epochs_override = int(epochs_override)
    prefix = _safe_prefix(destination, options.get("name_prefix"))
    manifest_path = destination / "manifest.json"
    if manifest_path.exists() or (destination / "commands.ps1").exists():
        raise FileExistsError(f"Control preparation already exists: {destination}")
    executable = str(options.get("python_executable", sys.executable))
    trainer = root / "pipeline" / "src" / "02_train.py"
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    jobs, original_files = [], {}
    # Validate every source and destination before writing any prepared files.
    for family in families:
        for seed in seeds:
            suffix = "_delta_np" if family == "v" else ""
            source_variant = f"{family}{seed}_ft_235UALL_power{suffix}"
            source_pkl = root / "pipeline" / "output" / source_variant / "data" / f"preprocessed_{source_variant}.pkl"
            before_hash = _sha256(source_pkl)
            with source_pkl.open("rb") as stream:
                data = pickle.load(stream)
            train, val, boundary, n = _saved_split(data)
            saved_cfg = data["data_info"]["config"]
            transfer = _checkpoint(_model_path(root, source_variant))
            cfg = copy.deepcopy(transfer["config"])
            if cfg["data"]["features"] != data["feature_names"] or cfg["target"] != saved_cfg["target"]:
                raise ValueError(f"Checkpoint/preprocessing contract differs: {source_variant}")
            if int(cfg["model"]["seed"]) != seed:
                raise ValueError(f"Unexpected model seed for {source_variant}")
            pretrained_variant = cfg.get("finetune", {}).get("init_from")
            if not pretrained_variant or not isinstance(pretrained_variant, str):
                raise ValueError(f"Missing GEF initialization provenance: {source_variant}")
            if pretrained_variant.endswith(".pth"):
                pretrained_path = Path(pretrained_variant)
                if not pretrained_path.is_absolute():
                    pretrained_path = root / pretrained_path
            else:
                pretrained_path = _model_path(root, pretrained_variant)
            pretrained = _checkpoint(pretrained_path)
            for key in ("hidden_layers", "k"):
                if cfg["model"][key] != pretrained["config"]["model"][key]:
                    raise ValueError(f"Source/target model architecture differs: {source_variant}")
            if cfg["train"]["criterion"]["type"] == "gaussian_nll":
                raise ValueError("02_train.py gaussian_nll reconstructs split indices; frozen-index controls require its alignment fix")
            subsets = nested_jendl_positions(data, options.get("learning_fractions", (1.0,)),
                                             options.get("sampling_seed", 42))
            for path, digest in ((source_pkl, before_hash), (Path(transfer["path"]), transfer["sha256"]),
                                 (Path(pretrained["path"]), pretrained["sha256"])):
                original_files[str(path)] = digest
            scalers_hash = hashlib.sha256(pickle.dumps(data["scalers"], protocol=4)).hexdigest()
            for fraction, positions in subsets.items():
                for arm in arms:
                    fraction_tag = format(fraction, ".12g").replace(".", "p")
                    variant = f"{prefix}_{family}{seed}_{arm}_j{fraction_tag}"
                    output_dir = root / "pipeline" / "output" / variant
                    config_path = destination / "configs" / f"{variant}.yaml"
                    index_path = destination / "indices" / f"{variant}.npz"
                    if output_dir.exists() or config_path.exists() or index_path.exists():
                        raise FileExistsError(f"Refusing to overwrite a prepared/existing variant: {variant}")
                    control_cfg = copy.deepcopy(cfg)
                    control_cfg["experiment"] = {
                        "name": variant,
                        "description": f"{arm}; frozen {source_variant} split/scalers; JENDL fraction={fraction:g}"}
                    control_cfg["model"]["grid"] = pretrained["actual_grid"]
                    control_cfg.setdefault("finetune", {})["init_from"] = str(pretrained_path.resolve()) if arm == "transfer" else None
                    control_cfg["finetune"]["freeze"] = []
                    control_cfg["train"]["resume"] = False
                    control_cfg["train"]["num_threads"] = num_threads
                    original_epochs = int(cfg["train"]["epochs"])
                    if epochs_override is not None:
                        control_cfg["train"]["epochs"] = epochs_override
                        # An explicit smoke budget must not trigger a long polish phase.
                        if control_cfg["train"].get("lbfgs", {}).get("enabled"):
                            control_cfg["train"]["lbfgs"]["enabled"] = False
                    snapshots = options.get("snapshot_epochs", DEFAULT_SNAPSHOTS)
                    snapshots = sorted(set(int(epoch) for epoch in snapshots))
                    if any(epoch < 0 for epoch in snapshots):
                        raise ValueError("snapshot_epochs cannot contain negative epochs")
                    control_cfg["train"]["snapshot_epochs"] = [e for e in snapshots if e <= control_cfg["train"]["epochs"]]
                    control_cfg["interpretability_control"] = {
                        "arm": arm, "source_variant": source_variant, "jendl_fraction": fraction,
                        "preprocessing": "frozen_saved_arrays_and_scalers", "smoke_only": epochs_override is not None,
                        "do_not_rerun_preprocessing": True,
                    }
                    copied = copy.deepcopy(data)
                    for key in ("X_train", "y_train"):
                        copied[key] = np.asarray(data[key])[positions].copy()
                    copied["device"] = device
                    info = copied["data_info"]
                    info.update(config=control_cfg, config_yaml=yaml.safe_dump(control_cfg, allow_unicode=True),
                                variant=variant, device=device, n_train=len(positions),
                                n_selected_samples=len(positions) + len(val))
                    info["split"]["train_indices"] = train[positions].copy()
                    if "error_train" in info["split"]:
                        info["split"]["error_train"] = np.asarray(data["data_info"]["split"]["error_train"])[positions].copy()
                    omitted = np.setdiff1d(train, train[positions])
                    info["split"]["omitted_train_indices"] = omitted
                    info["control_provenance"] = copy.deepcopy(control_cfg["interpretability_control"])
                    selected = train[positions]
                    selected_jendl = selected[selected < boundary]
                    energies = np.asarray(data["raw_data"]["E_original"])
                    energy_counts = [{"incident_energy": float(e), "n_train": int(np.sum(energies[selected_jendl] == e))}
                                     for e in np.unique(energies[selected_jendl])]
                    command = [executable, str(trainer), "--config", str(config_path)]
                    reasons = []
                    if epochs_override is not None:
                        reasons.append("Explicit smoke epoch override: not a scientific comparison with saved FT")
                    if fraction != 1:
                        reasons.append("Reduced JENDL subset requires a newly trained matching transfer arm")
                    record = {
                        "variant": variant, "family": family, "seed": seed, "arm": arm,
                        "jendl_fraction_requested": fraction,
                        "jendl_fraction_actual": len(selected_jendl) / int(np.sum(train < boundary)),
                        "n_train": len(positions), "n_jendl_train": len(selected_jendl),
                        "n_supplementary_train": n - boundary, "n_val": len(val),
                        "n_omitted_jendl_train": len(omitted), "jendl_energy_counts": energy_counts,
                        "source_preprocessed": {"path": str(source_pkl), "sha256": before_hash},
                        "source_transfer_checkpoint": {k: v for k, v in transfer.items() if k != "config"},
                        "source_pretrained_checkpoint": {k: v for k, v in pretrained.items() if k != "config"},
                        "scalers_pickle_sha256": scalers_hash,
                        "array_sha256": {key: _array_hash(copied[key]) for key in ("X_train", "y_train", "X_val", "y_val")},
                        "train_indices_sha256": _array_hash(selected), "val_indices_sha256": _array_hash(val),
                        "config_path": str(config_path), "indices_path": str(index_path),
                        "output_dir": str(output_dir),
                        "prepared_data_path": str(output_dir / "data" / f"preprocessed_{variant}.pkl"),
                        "command_argv": command, "command_powershell": _powershell_command(command),
                        "budget": {"source_target_max_epochs": original_epochs,
                                   "prepared_max_epochs": int(control_cfg["train"]["epochs"]),
                                   "smoke_only": epochs_override is not None,
                                   "source_target_train": copy.deepcopy(cfg["train"]),
                                   "prepared_train": copy.deepcopy(control_cfg["train"]),
                                   "device": device,
                                   "comparison_with_saved_full_transfer_eligible": not reasons,
                                   "ineligibility_reasons": reasons,
                                   "pretraining_compute_included_in_target_budget": False},
                    }
                    jobs.append((record, copied, control_cfg, selected, val, train, omitted))
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "configs").mkdir(exist_ok=True)
    (destination / "indices").mkdir(exist_ok=True)
    for record, copied, cfg, selected, val, original_train, omitted in jobs:
        data_path = Path(record["prepared_data_path"])
        data_path.parent.mkdir(parents=True, exist_ok=False)
        with data_path.open("xb") as stream:
            pickle.dump(copied, stream, protocol=pickle.HIGHEST_PROTOCOL)
        with Path(record["config_path"]).open("x", encoding="utf-8") as stream:
            yaml.safe_dump(cfg, stream, allow_unicode=True, sort_keys=False)
        with Path(record["indices_path"]).open("xb") as stream:
            np.savez_compressed(stream, train_indices=selected, val_indices=val,
                                original_train_indices=original_train, omitted_train_indices=omitted)
        record["prepared_data_sha256"] = _sha256(data_path)
        record["config_sha256"] = _sha256(Path(record["config_path"]))
        record["indices_sha256"] = _sha256(Path(record["indices_path"]))
    for original, digest in original_files.items():
        if _sha256(Path(original)) != digest:
            raise RuntimeError(f"Source changed during preparation: {original}")
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "prepared_transfer_controls", "status": "prepared_not_trained",
        "root": str(root), "destination": str(destination),
        "protocol": "Saved JENDL validation fixed; supplementary energy rows always train; source scalers reused",
        "energy_semantics": "incident_neutron_energy",
        "learning_curve_interpretation": "JENDL data efficiency conditional on fixed supplementary data",
        "sampling_seed": int(options.get("sampling_seed", 42)),
        "source_files_sha256": original_files, "source_files_unchanged": True,
        "commands_path": str(destination / "commands.ps1"),
        "notes": ["Run 02_train.py directly; never rerun 01_preprocess.py for these frozen subsets.",
                  "Eligibility records matched configuration and saved data, not proof of scientific equivalence.",
                  "Training and validation losses are validation-selected; this is not an independent test protocol.",
                  "Fractional learning curves need scratch and transfer trained on the same prepared subset."],
        "controls": [job[0] for job in jobs],
    }
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with (destination / "commands.ps1").open("x", encoding="utf-8") as stream:
        stream.write("# Prepared commands only. Do not rerun preprocessing.\n$ErrorActionPreference = 'Stop'\n")
        for record in manifest["controls"]:
            stream.write(record["command_powershell"] + "\nif ($LASTEXITCODE -ne 0) { throw 'Control training failed' }\n")
    return manifest
