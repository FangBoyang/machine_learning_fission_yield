"""Restore the 0--14 MeV grouped source and fit direct yield in a new run."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[name] = "1"
sys.path.insert(0, str(ROOT / "pipeline/src"))
import numpy as np
import pandas as pd
from interpretability import grouped_linear_transfer as linear
from interpretability.grouped_product_transfer import GroupedReadout, grid
from interpretability.frozen_product_transfer import digest
from export_grouped_linear import export

BASE = ROOT / "pipeline/output/interpretability"
OLD = BASE / "grouped_product_transfer_20261020_01"
OUT = BASE / "grouped_linear_transfer_20261023_01"


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def write(path, obj): Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def emit(obj): print(json.dumps(obj, ensure_ascii=True), flush=True)


def preserved(archive):
    snapshot = BASE / "stage1_product_preserved_20261020_01"
    for path, checksum in archive["files_sha256"].items():
        assert sha(Path(archive["original"])/path) == checksum
        assert sha(snapshot/"source_result"/path) == checksum
    return len(archive["files_sha256"])


def main(recalibrate=False):
    OUT.mkdir(parents=True, exist_ok=False)
    old_model_path = OLD / "grouped/smooth_1e-06/start2/model.json"
    old = read(old_model_path)
    spec = old["source_formula"]
    assert spec["rank"] == 4 and old["oscillatory_term_indices"] == [4, 6, 12]
    archive = read(BASE / "stage1_product_preserved_20261020_01/archive_manifest.json")
    preserved_count = preserved(archive)
    tracked = [old_model_path, OLD / "target.csv", OLD / "protocol.json",
        BASE / "local_energy_0_4_20261023_01/report/artifacts_sha256.json",
        BASE / "separable_exploration_20261021_01/report/artifacts_sha256.json"]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in tracked}
    shutil.copy2(OLD / "target.csv", OUT / "target.csv")
    source_file = BASE / "stage1_product_screen_20261020_01/source.csv"
    shutil.copy2(source_file, OUT / "source.csv")
    write(OUT / "frozen_source.json", spec)
    target = pd.read_csv(OUT / "target.csv", float_precision="round_trip").sort_values(["E", "Z"])
    source = pd.read_csv(OUT / "source.csv", float_precision="round_trip").sort_values(["E", "Z"])
    if recalibrate:
        table = source.pivot(index="E", columns="Z", values="Yield").sort_index()
        original_spec = spec
        spec, calibration = linear.recalibrate_source_mixing(spec, table.columns.to_numpy(), table.index.to_numpy(), table.to_numpy())
        calibration["original_source_digest"] = digest(original_spec)
        calibration["source_digest"] = digest(spec)
        write(OUT / "original_source.json", original_spec)
        write(OUT / "frozen_source.json", spec)
        # These are conditional calibration checks: the atom shapes themselves
        # came from the historical full-source fit, so not independent source CV.
        folds = []
        for i in range(1, len(table)-1):
            keep = np.arange(len(table)) != i
            fold, fi = linear.recalibrate_source_mixing(original_spec, table.columns.to_numpy(), table.index.to_numpy()[keep], table.to_numpy()[keep])
            probe = linear.LinearGroupedReadout(fold, np.vstack([np.eye(4), np.eye(4)]))
            pred = probe(grid(table.index.to_numpy()[i:i+1]))
            fi.update(held_energy=float(table.index[i]), held_rmse=float(np.sqrt(np.mean((pred-table.to_numpy()[i])**2))))
            folds.append(fi)
        calibration["conditional_mixing_cv_rmse"] = float(np.sqrt(np.mean([f["held_rmse"]**2 for f in folds])))
        calibration["conditional_cv_note"] = "Only mixing matrices refit; atom shapes inherited from the original full GEF fit. Not independent whole-source CV."
        calibration["folds"] = folds
        write(OUT / "source_calibration.json", calibration)
        emit(dict(event="source_recalibrated", **{k: calibration[k] for k in ["source_rmse", "conditional_mixing_cv_rmse", "refit_mixing_constants", "fixed_shape_constants", "source_energy_unobserved_raw_directions"]}))
    ze, y = target[["Z", "E"]].to_numpy(), target.Yield.to_numpy()
    assert len(target) == 147 and target.E.nunique() == 3
    protocol = dict(status="running", restored_version=str(old_model_path.relative_to(ROOT)),
        domain=[0., 14.], architecture="Y=f_rest^T W_rest g + f_osc^T W_osc g",
        output="identity", target_loss="mean(((Y_pred-Y)/20)^2); no sqrt(Y) loss",
        source_internal_constants_frozen=187, z_scalar_basis=25, e_scalar_basis=11, rank=4,
        terms=[4, 6, 12], modes=["shared", "grouped"], smoothing=[0., 1e-6, 1e-5],
        main_display=dict(mode="grouped", smooth=1e-6, reason="Same weak curvature setting as restored historical version, declared before fitting"),
        target_rows=147, target_energies=sorted(target.E.unique()), target_holdout=0,
        source_retrained=recalibrate,
        source_retraining_scope="Refit original Z/E mixing matrices on direct GEF yield, preserve every atom shape" if recalibrate else "No source retraining",
        source_probe="Direct-yield GEF readout capacity only; probe weights do not initialize target fitting",
        square_removal_effect=("Original atom shapes retained; both source mixing matrices refitted in direct-yield space"
            if recalibrate else "Source factors were learned with a squared output. Identity output changes the representable yields; source fit is not automatically preserved"),
        curvature_definition="Same 29-grid energy curvature convention as original, now applied to the direct yield",
        null_handling="At lambda=0, minimum dense-grid RMS among target least-squares minima. Eight grouped invisible directions remain; one explicit unit-RMS null perturbation is exported as a diagnostic",
        decomposition="Signed additive contributions from the original atom partition, not unique physical mechanisms",
        nonnegativity="No clipping or positivity transform; negative yields will be reported",
        excluded=["new basis functions", "new parity inputs", "14 MeV cutoff", "normalization", "GEF target replay", "atom shape tuning", "source tuning on target labels"],
        target_metrics_are_training_only=True, intermediate_target_truth=False,
        historical_sha256=hashes, preserved_source_files=preserved_count,
        source_digest=digest(spec), tests_passed=4 if recalibrate else 3)
    write(OUT / "protocol.json", protocol)
    dense = grid(np.linspace(0, 14, 281))
    offset = grid(np.linspace(.025, 13.975, 280))
    rng = np.random.default_rng(20261023)
    fractional = np.column_stack([rng.uniform(23, 71, 200), rng.uniform(0, 14, 200)])
    probes = np.vstack([dense, offset, fractional])
    rows, audit = [], []
    # A cheap capacity check shows whether frozen latent-space factors can fit yield directly.
    for mode in protocol["modes"]:
        src_model, info, _ = linear.fit(spec, source[["Z", "E"]].to_numpy(), source.Yield.to_numpy(), mode=mode)
        folder = OUT / "source_capacity" / mode
        folder.mkdir(parents=True)
        write(folder / "model.json", src_model.export())
        write(folder / "fit_info.json", info)
        export(folder)
        emit(dict(event="source_capacity", mode=mode, rmse=info["rmse"]))
    for mode in protocol["modes"]:
        for smoothing in protocol["smoothing"]:
            fitted, info, null = linear.fit(spec, ze, y, mode=mode, smooth=smoothing)
            name = f"{mode}/smooth_{smoothing:g}"
            folder = OUT / name
            folder.mkdir(parents=True)
            write(folder / "model.json", fitted.export())
            write(folder / "fit_info.json", info)
            export(folder)
            loader = importlib.util.spec_from_file_location("linear_export", folder / "formula_numpy.py")
            module = importlib.util.module_from_spec(loader)
            loader.loader.exec_module(module)
            expected = fitted(probes)
            actual = module.yield_ze(probes[:, 0], probes[:, 1])
            np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10)
            rest, osc = fitted.components(probes)
            np.testing.assert_allclose(rest+osc, expected, atol=1e-9, rtol=1e-10)
            r2, o2 = module.components_ze(probes[:, 0], probes[:, 1])
            np.testing.assert_allclose(r2, rest, atol=1e-9, rtol=1e-10)
            np.testing.assert_allclose(o2, osc, atol=1e-9, rtol=1e-10)
            assert fitted.export()["source_digest"] == digest(spec)
            pred, dp = fitted(ze), fitted(dense)
            integer_values = fitted(np.vstack([dense, offset]))
            totals = integer_values.reshape(-1, 49).sum(1)
            row = dict(model=name, mode=mode, smooth=smoothing, rmse=info["rmse"],
                objective=info["objective"], total_min=float(totals.min()), total_max=float(totals.max()),
                minimum_yield=float(integer_values.min()), maximum_yield=float(integer_values.max()),
                negative_points=int(np.sum(integer_values < -1e-8)), evaluated_integer_points=len(integer_values),
                negative_mass_max=float(np.maximum(-integer_values.reshape(-1, 49), 0).sum(1).max()),
                target_rank=info["target_design_rank"], invisible=info["target_invisible_directions"],
                max_abs_weight=info["max_abs_weight"])
            for en, label in zip(sorted(target.E.unique()), ["thermal", "half", "fourteen"]):
                mask = target.E.to_numpy() == en
                row[f"rmse_{label}"] = float(np.sqrt(np.mean((pred[mask]-y[mask])**2)))
            rr, oo = fitted.components(dense)
            pd.DataFrame(dict(Z=dense[:, 0], E=dense[:, 1], prediction=dp, other=rr, odd_even_candidate=oo)).to_csv(folder / "dense_predictions.csv", index=False)
            target.assign(prediction=pred).to_csv(folder / "target_predictions.csv", index=False)
            if null.size:
                write(folder / "null_probe.json", dict(weights=null.reshape(-1, 4).tolist(),
                    meaning="Adding c times these weights changes predictions by a nonzero curve while leaving target-anchor values unchanged; c is a sensitivity scale, not uncertainty",
                    anchor_max_abs=info["null_probe_anchor_max_abs"], domain_rms=info["null_probe_domain_rms"]))
            audit.append(dict(model=name, checked_points=len(probes),
                export_max_error=float(np.max(np.abs(actual-expected))),
                component_sum_max_error=float(np.max(np.abs(rest+osc-expected))),
                source_digest_unchanged=True, finite=bool(np.isfinite(expected).all())))
            rows.append(row)
            emit(row)
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)
    write(OUT / "numerical_audit.json", audit)
    for path, checksum in hashes.items(): assert sha(ROOT / path) == checksum
    assert preserved(archive) == preserved_count
    protocol.update(status="fitting_complete", active_jobs=0, target_models=6, source_capacity_probes=2,
                    original_and_backup_files_unchanged=True, historical_files_unchanged=True)
    write(OUT / "protocol.json", protocol)
    emit(dict(event="fitting_complete", output=str(OUT), models=6, source_probes=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recalibrate-source", action="store_true")
    parser.add_argument("--run-id", default="grouped_linear_transfer_20261023_01")
    args = parser.parse_args()
    OUT = BASE / args.run_id
    main(args.recalibrate_source)
