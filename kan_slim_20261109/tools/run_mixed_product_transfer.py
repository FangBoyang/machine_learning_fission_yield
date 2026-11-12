"""Run the mixed-edge pilot; archive each fit and independent reconstruction."""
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
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
sys.path.insert(0, str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
import torch
from interpretability.product_symbolic import tensor
from interpretability.frozen_product_transfer import digest
from interpretability.mixed_product_transfer import (
    fit, numpy_predict, MixedProduct, write_numpy_export, initialize, unpack,
    refine_gauged, to_gauge, from_gauge)


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid(energy):
    ee, zz = np.meshgrid(energy, np.arange(23, 72), indexing="ij")
    return np.column_stack([zz.ravel(), ee.ravel()])


def emit(obj):
    print(json.dumps(obj, ensure_ascii=True), flush=True)


def run(args):
    start = time.perf_counter()
    out = BASE/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    previous = BASE/"stage2_product_transfer_20261020_02"
    prior_protocol = read(previous/"protocol.json")
    # Reuse the exactly reconstructed 147 labels and verify every raw input.
    for p, h in prior_protocol["target_input_hashes"].items():
        assert sha(ROOT/p) == h
    target_path = previous/"target.csv"
    target = pd.read_csv(target_path, float_precision="round_trip")
    assert len(target) == 147 and target.E.nunique() == 3 and target.Z.nunique() == 49
    assert not target.duplicated(["E", "Z"]).any()
    shutil.copy2(target_path, out/"target.csv")
    snapshot = BASE/"stage1_product_preserved_20261020_01"
    archive = read(snapshot/"archive_manifest.json")
    for p, h in archive["files_sha256"].items():
        assert sha(snapshot/"source_result"/p) == h and sha(Path(archive["original"])/p) == h
    shutil.copytree(snapshot/"source_result/selected_formula", out/"frozen_source")
    spec = read(out/"frozen_source/formula.json")
    ze, y = target[["Z", "E"]].to_numpy(), target.Yield.to_numpy()
    parents = {}
    for run_name in args.refine_from:
        parent = BASE/run_name
        frame = pd.read_csv(parent/"scores.csv")
        for _, row in frame.iterrows():
            key = (float(row.smooth), int(row.seed))
            if key in parents:
                raise ValueError(f"Duplicate parent {key}")
            parents[key] = parent/row.model/"model.json"
    protocol = dict(
        status="running", started_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        source_formula_sha256=sha(out/"frozen_source/formula.json"),
        source_canonical_digest=digest(spec), source_internal_constants_frozen=187,
        source_snapshot=str(snapshot), original_source_files=archive["files_sha256"],
        original_source_directory=archive["original"],
        target_sha256=sha(target_path), target_input_hashes=prior_protocol["target_input_hashes"],
        target_provenance=prior_protocol["target_provenance"],
        target_rows=147, heldout_target_rows=0, all_labels_used=True,
        architecture="Y=[mixed_f(Z)^T W mixed_g(E)]^2; mixed edge=a*fixed_GEF(u)+b*tanh(k*u+c)",
        parameter_count=48,
        parameters="W:16; 8 edges each with a,b,k,c:32; all independent/freely target-trained",
        initial_source_weights=[1., .5, 0.], seeds=[0, 1, 2],
        restart_meaning="Three target initializations with full/half/zero source coefficients; one fixed source formula, not source seeds or uncertainty intervals",
        inputs=["Z", "E"], input_scaling=["(Z-47)/24", "(E-7)/7"],
        source_function_inputs_not_trainably_transformed=True,
        tanh_shape_bounds=dict(slopes=[.05, 40.], shifts=[-40., 40.]),
        tanh_initial_centers="uniformly spaced normalized domain positions plus random jitter, no physical peak locations",
        data_loss="mean(((S^2-Y)/20)^2)+mean(((S-sqrt(Y))/sqrt(20))^2)",
        positive_root_convention="same as prior source and fixed-edge pilot",
        smooth_weights=args.smooth, smooth_grid="29 energies 0:0.5:14 x49Z; coordinates only, no additional labels",
        smooth_definition="lambda*mean([D2(Y/20)/D(E/14)^2]^2), finite energy differences",
        source_anchor=False, source_nullspace_frozen=False,
        parity_input=False, parity_loss=False, normalization=False,
        monotonicity=False, fixed_peak_count=False, cutoff=False,
        contribution_decomposition=False, source_weight_percentages_not_interpreted=True,
        optimizer=dict(name="scipy least_squares", jacobian="analytic", max_nfev=args.max_nfev,
                       ftol=1e-10, xtol=1e-10, gtol=1e-10),
        selection="lowest complete training objective per smooth setting; report all starts; no validated hyperparameter optimum",
        intermediate_target_truth=False, note=args.note,
        refinement_parent_runs=args.refine_from,
        independent_parameter_count=40 if args.refine_from else 48,
        parameterization="Exact unit-radius angle gauge, eight scale redundancies removed" if args.refine_from else "unconstrained edge coefficients a,b",
    )
    write(out/"protocol.json", protocol)
    code = out/"code"; code.mkdir()
    for path in [Path(__file__), ROOT/"pipeline/src/interpretability/mixed_product_transfer.py",
                 ROOT/"pipeline/src/interpretability/product_symbolic.py",
                 ROOT/"pipeline/src/interpretability/frozen_product_transfer.py",
                 ROOT/"pipeline/tests/test_mixed_product_transfer.py"]:
        shutil.copy2(path, code/path.name)
    dense_e = np.linspace(0, 14, 281)
    dense_x = grid(dense_e)
    rows, fits, dense, audit, details = [], [], [], [], []
    choices = {}
    for smooth in args.smooth:
        group = []
        for seed, source_weight in enumerate([1., .5, 0.]):
            name = f"smooth_{smooth:g}/start{seed}"
            folder = out/name; folder.mkdir(parents=True)
            if args.refine_from:
                parent_path = parents[(float(smooth), seed)]
                parent = read(parent_path)
                assert parent["source_digest"] == digest(spec)
                initial = np.array(parent["parameters"])
                gauged_initial = from_gauge(to_gauge(initial))
                invariant = float(abs(numpy_predict(spec, initial, dense_x)-
                                      numpy_predict(spec, gauged_initial, dense_x)).max())
                np.testing.assert_allclose(numpy_predict(spec, initial, dense_x),
                                           numpy_predict(spec, gauged_initial, dense_x),
                                           rtol=1e-11, atol=1e-8)
                write(folder/"initial.json", dict(parameters=initial.tolist(), seed=seed,
                    source_weight=source_weight, parent=str(parent_path), parent_sha256=sha(parent_path),
                    exact_gauge_query_max_error=invariant))
                p, q, info, history = refine_gauged(
                    spec, ze, y, initial, smooth=smooth, max_nfev=args.max_nfev,
                    progress=lambda entry: emit(dict(model=name, **entry)))
                write(folder/"optimizer_parameters.json", dict(
                    values=q.tolist(), independent_parameters=len(q),
                    definition="W row major, theta_z,kz,cz,theta_e,ke,ce; a=cos(theta), b=sin(theta)"))
                info.update(seed=seed, initial_source_weight=source_weight,
                            refinement_parent=str(parent_path), exact_gauge_query_max_error=invariant)
            else:
                write(folder/"initial.json", dict(parameters=initialize(seed, source_weight).tolist(),
                                                 seed=seed, source_weight=source_weight))
                p, info, history = fit(spec, ze, y, seed=seed, source_weight=source_weight,
                                      smooth=smooth, max_nfev=args.max_nfev,
                                      progress=lambda entry: emit(dict(model=name, **entry)))
            model = MixedProduct(spec, p)
            exported = model.export()
            write(folder/"model.json", exported); write(folder/"fit_info.json", info)
            pd.DataFrame(history).to_csv(folder/"optimization_history.csv", index=False)
            write_numpy_export(folder, exported, out/"frozen_source/formula_numpy.py")
            restored = MixedProduct.from_export(read(folder/"model.json"))
            with torch.no_grad():
                pred = model(tensor(ze)).numpy()
                dy = model(tensor(dense_x)).numpy()
                reloaded = restored(tensor(dense_x)).numpy()
            module_spec = importlib.util.spec_from_file_location("independent_mixed", folder/"formula_numpy.py")
            module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
            independent = module.mixed_yield_ze(dense_x[:, 0], dense_x[:, 1])
            assert digest(model.bank.export()) == digest(spec)
            assert all(not q.requires_grad for q in model.bank.parameters())
            np.testing.assert_array_equal(dy, reloaded)
            np.testing.assert_allclose(dy, independent, atol=1e-7, rtol=1e-10)
            total = dy.reshape(-1, 49).sum(1)
            row = dict(model=name, smooth=smooth, seed=seed, initial_source_weight=source_weight,
                       rmse=info["rmse"], objective=info["objective"], point_objective=info["point_objective"],
                       total_min=float(total.min()), total_max=float(total.max()),
                       max_single_yield=float(dy.max()), nfev=info["nfev"], success=info["success"],
                       optimality=info["optimality"], active_bounds=info["active_bounds"],
                       max_parameter=info["max_parameter"])
            rows.append(row); group.append(row)
            fits.append(target.assign(model=name, smooth=smooth, seed=seed, prediction=pred))
            dense.append(pd.DataFrame(dict(Z=dense_x[:, 0], E=dense_x[:, 1],
                                          model=name, smooth=smooth, seed=seed, prediction=dy)))
            for energy in np.sort(target.E.unique()):
                mask = target.E == energy
                details.append(dict(model=name, E=float(energy),
                    rmse=float(np.sqrt(np.mean((pred[mask]-y[mask])**2))),
                    mae=float(np.mean(abs(pred[mask]-y[mask]))),
                    total=float(pred[mask].sum())))
            audit.append(dict(model=name, frozen_source_unchanged=True, reload_exact=True,
                              numpy_max_absolute_error=float(abs(dy-independent).max()),
                              finite=bool(np.isfinite(dy).all()), nonnegative=bool((dy>=0).all())))
            emit(row)
            # Incremental records retain completed starts if a later fit fails.
            pd.DataFrame(rows).to_csv(out/"scores.csv", index=False)
            write(out/"numerical_audit.json", audit)
        choices[f"smooth_{smooth:g}"] = min(group, key=lambda row: row["objective"])["model"]
    pd.concat(fits, ignore_index=True).to_csv(out/"target_predictions.csv", index=False)
    pd.concat(dense, ignore_index=True).to_csv(out/"dense_predictions.csv", index=False)
    pd.DataFrame(details).to_csv(out/"fit_by_energy.csv", index=False)
    write(out/"selected_starts.json", choices)
    for p, h in archive["files_sha256"].items():
        assert sha(snapshot/"source_result"/p) == h and sha(Path(archive["original"])/p) == h
    assert sha(target_path) == protocol["target_sha256"]
    protocol.update(status="training_complete", elapsed_seconds=time.perf_counter()-start,
                    models=len(rows), original_source_and_snapshot_unchanged=True)
    write(out/"protocol.json", protocol)
    emit(dict(status="training_complete", output=str(out), selected=choices,
              elapsed_seconds=protocol["elapsed_seconds"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="mixed_product_transfer_20261020_01")
    parser.add_argument("--smooth", type=float, nargs="+", default=[0.])
    parser.add_argument("--max-nfev", type=int, default=2000)
    parser.add_argument("--note", default="Primary point-only mixed-edge trial; no GEF anchor")
    parser.add_argument("--refine-from", nargs="*", default=[])
    run(parser.parse_args())
