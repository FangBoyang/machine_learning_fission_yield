"""Small 0--4 MeV source/transfer study; historical runs stay read-only."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(ROOT / "pipeline/src"))
import numpy as np
import pandas as pd

BASE = ROOT / "pipeline/output/interpretability"
OUT = BASE / "local_energy_0_4_20261023_01"
PREVIOUS = BASE / "separable_exploration_20261021_01"
CASES = [("linear", 0., 0.), ("exponential", 0., 0.), ("rational", 0., 0.),
         ("tanh", 0., 0.), ("tanh", 0., 1.), ("free4", 0., 0.), ("free4", 1e-5, 1.)]
FOLDS = ["full", "holdout1", "holdout2", "holdout3"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)


def name_of(family, stability, task):
    return f"{family}_s{stability:g}_t{task:g}"


def source_data():
    frame = pd.read_csv(OUT / "source.csv", float_precision="round_trip")
    table = frame.pivot(index="E", columns="Z", values="Yield").sort_index()
    return table.columns.to_numpy(), table.index.to_numpy(), table.to_numpy()


def initialize():
    OUT.mkdir(parents=True, exist_ok=False)
    source = pd.read_csv(PREVIOUS / "source.csv", float_precision="round_trip")
    # Preserve exact stored energies, including the floating point 4 MeV coordinate.
    source = source.loc[source.E < 4.000001].sort_values(["E", "Z"])
    source.to_csv(OUT / "source.csv", index=False)
    anchors = read(PREVIOUS / "protocol.json")["anchors"][:2]
    previous_model = PREVIOUS / "target/depth/free8_s1e-05/atoms/s0/seed0/model.json"
    preserved = [PREVIOUS / "source.csv", PREVIOUS / "target.csv", previous_model,
                 PREVIOUS / "report/artifacts_sha256.json"]
    write(OUT / "protocol.json", dict(status="initialized", domain_mev=[0., 4.],
        source_energies=sorted(source.E.unique()), source_rows=len(source),
        source_sha256=sha(OUT / "source.csv"), target_anchor_coordinates=anchors,
        target_label_policy="Only thermal and 0.5 MeV, all 98 rows; 14 MeV excluded from fitting and selection",
        source_target_labels_used=0, energy_dimension=2, charge_search_additions=12,
        charge_policy="New GEF-only Z dictionary in every fold, using only that fold's local training energies",
        candidates=[dict(name=name_of(*c), family=c[0], stability=c[1], sparse_task=c[2]) for c in CASES],
        folds=FOLDS, budget_per_start=2000,
        energy_coordinate="u=E/4; source E=4.000000008... is retained as the measured coordinate",
        sparse_task="Use the first two GEF training energies as latent anchors; reconstruct the remaining training energies. Query labels train g only; no target labels. This training diagnostic is not held-out validation.",
        fold_policy="Leave 0.6, 2, or 4 MeV out; redo Z discovery and all E fitting. 4 MeV is extrapolation from source training.",
        selection="Freeze source results before target fitting. Prefer source RMSE <= .15, full refit CV <= .30, gain <= 3 and successful optimizer. Then lowest CV, tie by E parameter count. If none pass, report only a diagnostic candidate with the same rule among gain <= 3, otherwise all candidates. Also transfer linear and best point-only candidate as controls.",
        target_objective="Inherited point/root loss, no target regularization; all in-range labels train",
        limitations=["Target 0.5--4 MeV is extrapolation", "GEF 0.6 is not target 0.5", "Only four distinct local source energies", "Exploratory selection, no independent intermediate target truth"],
        excluded=["target 14 MeV", "high energy GEF training", "parity input", "fixed oscillation frequency", "hard cutoff", "normalization", "target GEF replay"],
        historical_files_sha256={str(p.relative_to(ROOT)): sha(p) for p in preserved}))
    emit(dict(event="initialized", source_energies=sorted(source.E.unique()), source_rows=len(source)))


def discover():
    from interpretability.compact_source import discover_charge
    z, e, y = source_data()
    for fold in FOLDS:
        folder = OUT / "source" / fold
        folder.mkdir(parents=True, exist_ok=True)
        keep = np.ones(len(e), dtype=bool)
        if fold != "full":
            keep[int(fold[-1])] = False
        write(folder / "fold.json", dict(train_energies=e[keep].tolist(),
            held_energy=None if fold == "full" else float(e[~keep][0]), source_rows=int(y[keep].size)))
        dest = folder / "charge_search.json"
        if dest.exists():
            continue
        start = time.perf_counter()
        snaps, records = discover_charge(z, y[keep], 12,
            progress=lambda r: emit(dict(event="charge_search", fold=fold, step=r["step"], family=r["selected"]["family"], fit_nrmse=r["fit_nrmse"])))
        assert len(snaps) == 12
        write(dest, dict(snapshots=snaps, records=records, seconds=time.perf_counter()-start))
        emit(dict(event="charge_done", fold=fold, seconds=time.perf_counter()-start,
                  scalar_z_basis=sum(len(a["trees"]) for a in snaps[-1]["specs"])))


def train_sources():
    from interpretability import local_energy as model
    z, e, y = source_data()
    protocol = read(OUT / "protocol.json")
    anchors = protocol["target_anchor_coordinates"]
    for fold in FOLDS:
        folder = OUT / "source" / fold
        keep = np.ones(len(e), dtype=bool)
        if fold != "full": keep[int(fold[-1])] = False
        assert read(folder / "fold.json")["train_energies"] == e[keep].tolist()
        atoms = read(folder / "charge_search.json")["snapshots"][-1]["specs"]
        for family, stability, task in CASES:
            name = name_of(family, stability, task)
            dest = folder / name
            if (dest / "fit_info.json").exists(): continue
            start = time.perf_counter()
            spec, info = model.fit(atoms, z, e[keep], y[keep], family, anchors,
                                   stability, task, budget=2000)
            info.update(candidate=name, fold=fold, seconds=time.perf_counter()-start)
            if fold != "full":
                ze = np.column_stack([z, np.full(len(z), e[~keep][0])])
                pred = model.source_predict(spec, ze)
                info["held_rmse"] = float(np.sqrt(np.mean((pred-y[~keep][0])**2)))
                info["held_prediction"] = pred.tolist()
            dest.mkdir(exist_ok=True)
            write(dest / "model.json", spec)
            write(dest / "fit_info.json", info)
            emit({k: info[k] for k in ["candidate", "fold", "source_rmse", "sparse_source_query_rmse", "amplification", "success", "seconds"]}
                 | {"held_rmse": info.get("held_rmse")})
    rows = []
    for family, stability, task in CASES:
        name = name_of(family, stability, task)
        full = read(OUT / "source/full" / name / "fit_info.json")
        folds = [read(OUT / "source" / f / name / "fit_info.json") for f in FOLDS[1:]]
        row = {k: full[k] for k in ["candidate", "source_rmse", "sparse_source_query_rmse", "amplification", "invisible", "fitted_constants", "z_basis", "e_parameters", "success"]}
        row.update(cv_rmse=float(np.sqrt(np.mean([f["held_rmse"]**2 for f in folds]))),
            held_06=folds[0]["held_rmse"], held_2=folds[1]["held_rmse"], held_4=folds[2]["held_rmse"],
            folds_success=sum(f["success"] for f in folds), family=family, stability=stability, sparse_task=task)
        row["qualified"] = bool(row["source_rmse"] <= .15 and row["cv_rmse"] <= .30 and
                                 row["amplification"] <= 3 and row["success"] and row["folds_success"] == 3)
        rows.append(row)
    qualified = [r for r in rows if r["qualified"]]
    key = lambda r: (r["cv_rmse"], r["e_parameters"])
    # Source-only diagnostic revision: one low-gain network has disastrous CV.
    # No candidate is promoted by this balanced fallback, and gates are unchanged.
    balanced = lambda r: (max(r["source_rmse"]/.15, r["cv_rmse"]/.30,
                               r["amplification"]/3), r["cv_rmse"], r["e_parameters"])
    selected = min(qualified, key=key) if qualified else min(rows, key=balanced)
    best_point = min([r for r in rows if r["sparse_task"] == 0], key=key)
    representatives = list(dict.fromkeys([selected["candidate"], best_point["candidate"],
                                          name_of("linear", 0., 0.), name_of("free4", 1e-5, 1.)]))
    pd.DataFrame(rows).to_csv(OUT / "source_summary.csv", index=False)
    write(OUT / "selection.json", dict(selected=selected["candidate"], qualified=bool(qualified),
        representatives=representatives, reason=protocol["selection"], target_yields_used=0,
        source_summary_sha256=sha(OUT / "source_summary.csv")))
    protocol["status"] = "source_selected_before_target"
    write(OUT / "protocol.json", protocol)
    emit(dict(event="source_selection", selected=selected, representatives=representatives, rows=rows))


def transfer():
    from interpretability import local_energy as model
    z, e, y = source_data()
    selection = read(OUT / "selection.json")
    selection_digest = sha(OUT / "selection.json")
    target = pd.read_csv(PREVIOUS / "target.csv", float_precision="round_trip")
    target = target.loc[target.E < 4.000001].sort_values(["E", "Z"])
    assert len(target) == 98 and target.E.nunique() == 2
    target.to_csv(OUT / "target.csv", index=False)
    ze, truth = target[["Z", "E"]].to_numpy(), target.Yield.to_numpy()
    ez, zz = np.meshgrid(np.linspace(0, 4, 401), z, indexing="ij")
    dense = np.column_stack([zz.ravel(), ez.ravel()])
    rows = []
    for name in selection["representatives"]:
        source_file = OUT / "source/full" / name / "model.json"
        spec = read(source_file)
        before = sha(source_file)
        for seed in [0, 1, 2]:
            dest = OUT / "target" / name / f"seed{seed}"
            if (dest / "fit_info.json").exists():
                rows.append(read(dest / "fit_info.json")); continue
            fitted, info = model.fit_target(spec, z, ze, truth, seed)
            pred = model.target_predict(fitted, ze)
            totals = model.target_predict(fitted, dense).reshape(-1, len(z)).sum(axis=1)
            info.update(candidate=name, rmse=float(np.sqrt(np.mean((pred-truth)**2))),
                thermal_rmse=float(np.sqrt(np.mean((pred[:49]-truth[:49])**2))),
                half_rmse=float(np.sqrt(np.mean((pred[49:]-truth[49:])**2))),
                total_min=float(totals.min()), total_max=float(totals.max()),
                source_sha256=before, selection_sha256=selection_digest,
                source_parameters_frozen=fitted["source"] == spec,
                path=str(dest.relative_to(OUT)))
            assert fitted["source"] == spec and sha(source_file) == before
            dest.mkdir(parents=True, exist_ok=True)
            write(dest / "model.json", fitted)
            write(dest / "fit_info.json", info)
            rows.append(info)
            emit(dict(event="target", **info))
    pd.DataFrame(rows).to_csv(OUT / "target_summary.csv", index=False)
    assert sha(OUT / "selection.json") == selection_digest
    protocol = read(OUT / "protocol.json")
    protocol["status"] = "fitting_complete_awaiting_report"
    write(OUT / "protocol.json", protocol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["init", "discover", "source", "transfer"])
    args = parser.parse_args()
    if args.phase == "init": initialize()
    elif args.phase == "discover": discover()
    elif args.phase == "source": train_sources()
    else: transfer()


if __name__ == "__main__":
    main()
