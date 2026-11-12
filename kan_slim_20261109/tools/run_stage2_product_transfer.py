"""Small target-stage pilot using only the frozen accepted analytic functions."""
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
BASE = ROOT / "pipeline/output/interpretability"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT / "pipeline/src"))
import numpy as np
import pandas as pd
import torch

from interpretability.product_symbolic import tensor
from interpretability.frozen_product_transfer import (
    FrozenProductReadout, design_numpy, factors_numpy, fit_readout,
    predict_numpy, digest, observable_space)
from run_elementary_full_data_study import prepare


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False),
                          encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid(energies):
    ee, zz = np.meshgrid(energies, np.arange(23, 72), indexing="ij")
    return np.column_stack([zz.ravel(), ee.ravel()])


def tag(anchor):
    return "unanchored" if not anchor else f"anchor_{anchor:g}"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(y, pred):
    return dict(rmse=float(np.sqrt(np.mean((pred-y)**2))),
                mae=float(np.mean(abs(pred-y))),
                max_absolute_error=float(abs(pred-y).max()))


def archive_check(snapshot):
    archive = json.loads((snapshot/"archive_manifest.json").read_text(encoding="utf-8"))
    for name, checksum in archive["files_sha256"].items():
        assert sha(snapshot/"source_result"/name) == checksum
        assert sha(Path(archive["original"])/name) == checksum
    assert sha(snapshot/"FORMULA_NOTES.txt") == archive["formula_notes_sha256"]
    return dict(files=len(archive["files_sha256"]), original_and_copy_unchanged=True)


def run(args):
    out = BASE/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    snapshot = BASE/args.snapshot
    preservation = archive_check(snapshot)
    source = snapshot/"source_result/selected_formula"
    frozen = out/"frozen_source"
    shutil.copytree(source, frozen)
    source_spec = json.loads((frozen/"formula.json").read_text(encoding="utf-8"))
    source_module = load_module(frozen/"formula_numpy.py", "frozen_stage1_standalone")
    target, hashes, provenance = prepare()
    target.to_csv(out/"target.csv", index=False)
    ze, y = target[["Z", "E"]].to_numpy(), target.Yield.to_numpy()
    energies = np.sort(target.E.unique())
    assert len(target) == 147 and len(energies) == 3
    assert len(target.groupby(["E", "Z"])) == 147
    _, _, _, rank_info = observable_space(design_numpy(source_spec, ze))
    dense_e = np.linspace(0, 14, 281)
    xx = grid(dense_e)
    source_y = predict_numpy(source_spec, np.eye(source_spec["rank"]), ze)
    source_dense = predict_numpy(source_spec, np.eye(source_spec["rank"]), xx)
    # The source energy dictionary induces an interpolation operator on
    # target-observable updates. It uses input coordinates, never new labels.
    _, eg = factors_numpy(source_spec, np.column_stack([energies*0+47, energies]))
    _, ed = factors_numpy(source_spec, np.column_stack([dense_e*0+47, dense_e]))
    coeff = ed @ np.linalg.pinv(eg)
    energy_operator = pd.DataFrame(dict(
        E=dense_e, thermal=coeff[:, 0], half_MeV=coeff[:, 1],
        fourteen_MeV=coeff[:, 2], absolute_sum=abs(coeff).sum(1)))
    energy_operator.to_csv(out/"energy_interpolation_operator.csv", index=False)
    np.testing.assert_allclose(eg @ np.linalg.pinv(eg), np.eye(3), atol=1e-11)
    protocol = dict(
        started_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        status="running", stage="target_only_readout", contribution_decomposition=False,
        source_archive=str(snapshot), source_formula_sha256=sha(frozen/"formula.json"),
        source_canonical_digest=digest(source_spec), frozen_internal_constants=187,
        architecture="Y(Z,E)=[f(Z)^T W g(E)]^2; fixed four f and four g functions",
        structure_change="Dense external mixing W replaces source identity mixing; no new edge functions",
        input_features=["Z", "E"], parity_input=False,
        input_affine_transforms_trainable=False,
        functions_evaluated_at_original_physical_inputs=True,
        target_rows=147, target_holdout_rows=0, all_rows_used=True,
        target_provenance=provenance, target_input_hashes=hashes,
        trainable_interface=rank_info,
        nullspace_rule="W starts at I; updates restricted to row space of 147x16 labeled design; exact invisible directions frozen",
        point_loss="mean(((S^2-Y)/20)^2)+mean(((S-sqrt(Y))/sqrt(20))^2)",
        root_branch="Signed positive latent root, same convention as source-stage fit",
        extra_prior="For lambda>0 only: lambda*mean((W-I)^2); explicitly reported, not source-yield replay",
        anchor_strengths=args.anchors, optimization_restarts=args.seeds,
        restart_meaning="One common source; different target-optimizer starts, not independent GEF models or uncertainty intervals",
        no_added_constraints=["no normalization", "no parity penalty", "no symmetry",
                              "no peak template", "no energy monotonicity", "no hard cutoff"],
        optimizer="analytic-Jacobian trust-region least squares in SVD-conditioned observable coordinates",
        max_nfev=args.max_nfev, selection="lowest full 147-point objective within each anchor; no hyperparameter winner selected",
        intermediate_energy_truth=False, dense_query="0:0.05:14 MeV x 49 integer Z",
        source_energy_operator_max_abs_sum=float(abs(coeff).sum(1).max()),
        preservation=preservation)
    write(out/"protocol.json", protocol)
    code = out/"code"
    code.mkdir()
    for path in [Path(__file__), ROOT/"tools/preserve_stage1_product.py",
                 ROOT/"pipeline/src/interpretability/frozen_product_transfer.py",
                 ROOT/"pipeline/src/interpretability/product_symbolic.py",
                 ROOT/"pipeline/tests/test_frozen_product_transfer.py",
                 ROOT/"tools/run_elementary_full_data_study.py"]:
        shutil.copy2(path, code/path.name)
    scores, fits, dense, audit, details = [], [], [], [], []
    selected = {}
    fits.append(target.assign(model="source", seed=-1, anchor=np.nan, prediction=source_y))
    dense.append(pd.DataFrame(dict(Z=xx[:, 0], E=xx[:, 1], model="source", seed=-1,
                                  anchor=np.nan, prediction=source_dense)))
    for anchor in args.anchors:
        group = []
        for seed in args.seeds:
            name = f"{tag(anchor)}/seed{seed}"
            folder = out/name
            folder.mkdir(parents=True)
            weights, info, history = fit_readout(
                source_spec, ze, y, seed=seed, anchor=anchor, max_nfev=args.max_nfev)
            model = FrozenProductReadout(source_spec, weights)
            bank_before = digest(model.bank.export())
            with torch.no_grad():
                pred = model(tensor(ze)).numpy()
                dd = model(tensor(xx)).numpy()
            model_spec = model.export()
            write(folder/"model.json", model_spec)
            write(folder/"fit_info.json", info)
            pd.DataFrame(history).to_csv(folder/"optimization_history.csv", index=False)
            # The stage-one standalone evaluator reads its adjacent formula.json.
            shutil.copy2(frozen/"formula.json", folder/"formula.json")
            # Fully independent executable output, using the unchanged stage-one
            # standalone NumPy expressions plus the 16 external numbers.
            exported = (frozen/"formula_numpy.py").read_text(encoding="utf-8")
            exported += "\nEXTERNAL_WEIGHTS = np.array(" + repr(weights.tolist()) + ")\n"
            exported += """\ndef stage2_yield_ze(z,e):
    f,g=factors_ze(z,e)
    return np.einsum('...i,ij,...j->...',f,EXTERNAL_WEIGHTS,g)**2
\n"""
            (folder/"formula_numpy.py").write_text(exported, encoding="utf-8")
            independent = load_module(folder/"formula_numpy.py", f"export_{seed}_{tag(anchor)}")
            pp = independent.stage2_yield_ze(xx[:, 0], xx[:, 1])
            restored = FrozenProductReadout.from_export(
                json.loads((folder/"model.json").read_text(encoding="utf-8")))
            with torch.no_grad():
                reread = restored(tensor(xx)).numpy()
            np.testing.assert_allclose(dd, pp, atol=1e-9, rtol=1e-11)
            np.testing.assert_array_equal(dd, reread)
            assert bank_before == digest(model.bank.export()) == digest(source_spec)
            assert all(not p.requires_grad for p in model.bank.parameters())
            assert info["null_update_norm"] < 1e-8
            # Exact latent interpolation identity uses signed source/target S.
            source_s = design_numpy(source_spec, xx) @ np.eye(4).ravel()
            delta_train = design_numpy(source_spec, ze) @ (weights-np.eye(4)).ravel()
            predicted_delta = coeff @ delta_train.reshape(3, 49)
            delta_dense = (design_numpy(source_spec, xx) @ (weights-np.eye(4)).ravel()).reshape(-1, 49)
            np.testing.assert_allclose(predicted_delta, delta_dense, atol=2e-9)
            row = dict(model=name, anchor=anchor, seed=seed, **metrics(y, pred),
                       objective=info["objective"],
                       total_min=float(dd.reshape(-1, 49).sum(1).min()),
                       total_max=float(dd.reshape(-1, 49).sum(1).max()),
                       max_abs_weight=info["max_abs_weight"],
                       weight_change_norm=info["weight_change_norm"],
                       converged=info["success"], nfev=info["nfev"])
            scores.append(row); group.append(row)
            fits.append(target.assign(model=name, seed=seed, anchor=anchor, prediction=pred))
            dense.append(pd.DataFrame(dict(Z=xx[:, 0], E=xx[:, 1], model=name,
                                          seed=seed, anchor=anchor, prediction=dd)))
            for energy in energies:
                mask = target.E == energy
                details.append(dict(model=name, E=float(energy),
                    **metrics(y[mask], pred[mask]), total=float(pred[mask].sum()),
                    target_total=float(y[mask].sum())))
            audit.append(dict(model=name, finite=bool(np.isfinite(dd).all()),
                nonnegative=bool(np.all(dd >= 0)), frozen_bank_unchanged=True,
                independent_numpy_max_error=float(abs(dd-pp).max()),
                reload_exact=True, null_update_norm=info["null_update_norm"],
                latent_interpolation_identity_error=float(abs(predicted_delta-delta_dense).max())))
            print(json.dumps(row, ensure_ascii=False), flush=True)
        selected[tag(anchor)] = min(group, key=lambda item: item["objective"])["model"]
    for energy in energies:
        mask = target.E == energy
        details.append(dict(model="source", E=float(energy),
                            **metrics(y[mask], source_y[mask]),
                            total=float(source_y[mask].sum()), target_total=float(y[mask].sum())))
    pd.DataFrame(scores).to_csv(out/"scores.csv", index=False)
    pd.DataFrame(details).to_csv(out/"fit_by_energy.csv", index=False)
    pd.concat(fits, ignore_index=True).to_csv(out/"target_predictions.csv", index=False)
    pd.concat(dense, ignore_index=True).to_csv(out/"dense_predictions.csv", index=False)
    write(out/"selected_restarts.json", selected)
    write(out/"numerical_audit.json", dict(models=audit, preservation=archive_check(snapshot),
        copied_formula_file_unchanged=sha(frozen/"formula.json")==protocol["source_formula_sha256"],
        label_inputs_unchanged=all(sha(ROOT/p)==h for p,h in hashes.items()),
        source_target_fit=metrics(y, source_y),
        source_dense_numpy_error=float(abs(source_dense-source_module.yield_ze(xx[:, 0],xx[:, 1])).max())))
    protocol.update(status="training_complete", elapsed_seconds=time.perf_counter()-start)
    write(out/"protocol.json", protocol)
    print(json.dumps(dict(status="training_complete", output=str(out),
                          selected=selected, elapsed_seconds=protocol["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="stage2_product_transfer_20261020_01")
    parser.add_argument("--snapshot", default="stage1_product_preserved_20261020_01")
    parser.add_argument("--anchors", type=float, nargs="+", default=[0.])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-nfev", type=int, default=2000)
    run(parser.parse_args())
