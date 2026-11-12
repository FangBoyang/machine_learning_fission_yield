"""Matched shared/grouped source-atom transfer pilot, with preserved inputs."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"pipeline/output/interpretability"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
from interpretability.frozen_product_transfer import digest, predict_numpy
from interpretability.grouped_product_transfer import (
    GroupedReadout, column_groups, factors, fit, grid, write_numpy_export)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(obj):
    print(json.dumps(obj, ensure_ascii=True), flush=True)


def run(args):
    started = time.perf_counter()
    out = BASE/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    previous = BASE/"stage2_product_transfer_20261020_02"
    prior = read(previous/"protocol.json")
    snapshot = BASE/"stage1_product_preserved_20261020_01"
    archive = read(snapshot/"archive_manifest.json")

    def preserved():
        for p, checksum in prior["target_input_hashes"].items():
            assert sha(ROOT/p) == checksum
        for p, checksum in archive["files_sha256"].items():
            assert sha(snapshot/"source_result"/p) == checksum
            assert sha(Path(archive["original"])/p) == checksum
        return True

    preserved()
    shutil.copytree(snapshot/"source_result/selected_formula", out/"frozen_source")
    shutil.copy2(previous/"target.csv", out/"target.csv")
    target = pd.read_csv(out/"target.csv", float_precision="round_trip").sort_values(["E", "Z"])
    assert len(target) == 147 and target.E.nunique() == 3 and target.Z.nunique() == 49
    assert not target.duplicated(["E", "Z"]).any()
    spec = read(out/"frozen_source/formula.json")
    source_hash = sha(out/"frozen_source/formula.json")
    ze, y = target[["Z", "E"]].to_numpy(), target.Yield.to_numpy()
    terms = (4, 6, 12)
    rest, oscillatory = column_groups(spec, terms)
    protocol = dict(
        status="running", started_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        architecture="Y=[f_rest(Z)^T W_rest g(E)+f_osc(Z)^T W_osc g(E)]^2",
        shared_control="W_rest=W_osc; equivalently Y=[f(Z)^T W g(E)]^2",
        modes=args.modes, smoothing_weights=args.smooth, starts=args.seeds,
        oscillatory_term_indices=list(terms), oscillatory_columns=oscillatory.tolist(),
        remaining_columns=rest.tolist(),
        grouping_basis="Previously inspected source atoms z4/z6/z12; complete sine/cosine pairs, near Z-period 2",
        grouping_is_exploratory=True, grouping_is_unique_physical_decomposition=False,
        source_terms={str(i): spec["z"][i] for i in terms},
        source_internal_constants_frozen=187, new_basis_functions=0,
        shared_parameters=16, grouped_parameters=32,
        inputs=["Z", "E"], target_rows=147, target_holdout_rows=0,
        all_target_errors_in_sample=True, target_input_hashes=prior["target_input_hashes"],
        target_provenance=prior["target_provenance"], target_sha256=sha(out/"target.csv"),
        source_canonical_digest=digest(spec), source_formula_sha256=source_hash,
        original_source_directory=archive["original"], original_source_files=archive["files_sha256"],
        point_loss="mean(((S^2-Y)/20)^2)+mean(((S-sqrt(Y))/sqrt(20))^2)",
        smooth_loss="lambda*mean([D2(Y/20)/D(E/14)^2]^2); 29 energies at 0:0.5:14, 49 integer charges",
        regularization_is_declared_generic_prior=True,
        no_added_physics=["no parity feature/loss", "no imposed decay/cutoff", "no monotonicity",
                          "no symmetry", "no yield normalization", "no GEF anchor/replay"],
        label_null_handling="Unregularized: preserve each start's null component, random for starts 1/2; regularized: optimize all full-domain directions",
        conditioning="Invertible scaled dense-design SVD; all dense nonzero directions retained",
        initializations="start0 exact source; starts1/2 root-space least-squares plus fixed-seed perturbations including target-invisible directions",
        optimizer=dict(name="scipy trust-region least_squares", analytic_jacobian=True,
                       max_nfev=args.max_nfev, ftol=1e-11, xtol=1e-11, gtol=1e-10),
        selection="Lowest full training objective per architecture and smoothing; no independently selected optimum",
        comparison="Matched shared/grouped control; prior mixed-tanh run is historical reference",
        intermediate_truth=False, uncertainty_note="Starts share one source and are not statistical confidence intervals",
        contribution_decomposition=False)
    write(out/"protocol.json", protocol)
    code = out/"code"; code.mkdir()
    for path in [Path(__file__), ROOT/"pipeline/src/interpretability/grouped_product_transfer.py",
                 ROOT/"pipeline/src/interpretability/product_symbolic.py",
                 ROOT/"pipeline/src/interpretability/frozen_product_transfer.py",
                 ROOT/"pipeline/tests/test_grouped_product_transfer.py"]:
        shutil.copy2(path, code/path.name)
    dense_e = np.linspace(0, 14, 281)
    offset_e = np.arange(.025, 14, .05)
    dx, ox = grid(dense_e), grid(offset_e)
    rng = np.random.default_rng(20261020)
    fractional = np.column_stack([rng.uniform(23, 71, 200), rng.uniform(0, 14, 200)])
    verification_x = np.vstack([dx, ox, fractional])
    source_identity = GroupedReadout(spec)(verification_x)
    identity_error = float(abs(source_identity-predict_numpy(spec, np.eye(4), verification_x)).max())
    np.testing.assert_allclose(source_identity, predict_numpy(spec, np.eye(4), verification_x),
                               atol=1e-9, rtol=1e-10)
    rows, details, audits, target_frames, dense_frames, choices = [], [], [], [], [], {}
    for mode in args.modes:
        for smooth in args.smooth:
            group = []
            for seed in args.seeds:
                name = f"{mode}/smooth_{smooth:g}/start{seed}"
                folder = out/name; folder.mkdir(parents=True)
                weights, info, history, initial = fit(
                    spec, ze, y, mode=mode, terms=terms, smooth=smooth, seed=seed,
                    max_nfev=args.max_nfev, progress=lambda row: emit(dict(model=name, **row)))
                model = GroupedReadout(spec, weights, terms, mode)
                exported = model.export()
                write(folder/"model.json", exported)
                write(folder/"fit_info.json", info)
                write(folder/"initial.json", initial)
                pd.DataFrame(history).to_csv(folder/"optimization_history.csv", index=False)
                write_numpy_export(folder, exported, out/"frozen_source/formula_numpy.py")
                restored = GroupedReadout.from_export(read(folder/"model.json"))
                pred, dense, offset = model(ze), model(dx), model(ox)
                checked = model(verification_x)
                np.testing.assert_array_equal(checked, restored(verification_x))
                loader = importlib.util.spec_from_file_location("independent_grouped", folder/"formula_numpy.py")
                module = importlib.util.module_from_spec(loader); loader.loader.exec_module(module)
                independent = module.grouped_yield_ze(verification_x[:, 0], verification_x[:, 1])
                np.testing.assert_allclose(checked, independent, rtol=1e-10, atol=1e-8)
                assert digest(model.spec) == digest(spec) == protocol["source_canonical_digest"]
                total = np.concatenate([dense.reshape(-1, 49).sum(1), offset.reshape(-1, 49).sum(1)])
                row = dict(model=name, mode=mode, smooth=smooth, seed=seed,
                           rmse=info["rmse"], objective=info["objective"], point_objective=info["point_objective"],
                           smooth_penalty=info["smooth_penalty"], total_min=float(total.min()),
                           total_max=float(total.max()), max_yield=float(max(dense.max(), offset.max())),
                           success=info["success"], nfev=info["nfev"], optimality=info["optimality"],
                           max_abs_weight=info["max_abs_weight"], target_design_rank=info["target_design_rank"],
                           optimized_directions=info["optimized_directions"], null_change_norm=info["null_change_norm"])
                for energy, ename in zip(sorted(target.E.unique()), ["thermal", "half", "fourteen"]):
                    mask = target.E.to_numpy() == energy
                    residual = pred[mask]-y[mask]
                    row[f"rmse_{ename}"] = float(np.sqrt(np.mean(residual**2)))
                    row[f"d3_error_{ename}"] = float(np.sqrt(np.mean(np.diff(residual, n=3)**2)))
                    details.append(dict(model=name, E=float(energy), rmse=row[f"rmse_{ename}"],
                                        d3_error=row[f"d3_error_{ename}"], total=float(pred[mask].sum())))
                rows.append(row); group.append(row)
                target_frames.append(target.assign(model=name, prediction=pred))
                dense_frames.append(pd.DataFrame(dict(model=name, Z=dx[:, 0], E=dx[:, 1], prediction=dense)))
                audits.append(dict(model=name, independent_numpy_max_error=float(abs(checked-independent).max()),
                                   checked_points=len(verification_x), exact_reload=True, source_digest_unchanged=True,
                                   finite=bool(np.isfinite(checked).all()), nonnegative=bool((checked >= 0).all()),
                                   grid_total_min=float(dense.reshape(-1,49).sum(1).min()),
                                   grid_total_max=float(dense.reshape(-1,49).sum(1).max()),
                                   offset_total_min=float(offset.reshape(-1,49).sum(1).min()),
                                   offset_total_max=float(offset.reshape(-1,49).sum(1).max())))
                emit(row)
                pd.DataFrame(rows).to_csv(out/"scores.csv", index=False)
                write(out/"numerical_audit.json", audits)
            choices[f"{mode}/smooth_{smooth:g}"] = min(group, key=lambda row: row["objective"])["model"]
    pd.DataFrame(details).to_csv(out/"fit_by_energy.csv", index=False)
    pd.concat(target_frames, ignore_index=True).to_csv(out/"target_predictions.csv", index=False)
    pd.concat(dense_frames, ignore_index=True).to_csv(out/"dense_predictions.csv", index=False)
    write(out/"selected_starts.json", choices)
    assert sha(out/"frozen_source/formula.json") == source_hash
    assert sha(out/"target.csv") == protocol["target_sha256"]
    protocol.update(status="training_complete", models=len(rows), preserved_inputs=preserved(),
                    source_identity_max_error=identity_error, elapsed_seconds=time.perf_counter()-started)
    write(out/"protocol.json", protocol)
    emit(dict(status="training_complete", models=len(rows), selected=choices,
              elapsed_seconds=protocol["elapsed_seconds"], output=str(out)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="grouped_product_transfer_20261020_01")
    parser.add_argument("--modes", nargs="+", default=["shared", "grouped"])
    parser.add_argument("--smooth", nargs="+", type=float, default=[0., 1e-6, 1e-5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--max-nfev", type=int, default=2000)
    run(parser.parse_args())
