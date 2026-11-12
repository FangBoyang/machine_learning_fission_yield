"""New direct-yield source selection, frozen before target transfer."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[name] = "1"
sys.path.insert(0, str(ROOT / "pipeline/src"))
import numpy as np
import pandas as pd
from interpretability import direct_grouped_selection as model
from interpretability.grouped_product_transfer import grid
from interpretability.frozen_product_transfer import digest
from interpretability.source_complexity import pareto_flags

BASE = ROOT / "pipeline/output/interpretability"
OUT = BASE / "direct_grouped_selection_20261023_01"
FAMILIES = ["tanh2", "quadratic", "linear_exp", "birational", "logquad", "linear_tanh", "double_tanh"]
FOLDS = ["full"]+[f"holdout{i}" for i in range(1, 8)]
Z_BUDGETS = [8, 12]

def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def write(path, value): Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def emit(value): print(json.dumps(value, ensure_ascii=True), flush=True)
def name(zb, family, aware): return f"z{zb}_{family}_a{int(aware)}"
def data():
    frame = pd.read_csv(OUT / "source.csv", float_precision="round_trip")
    t = frame.pivot(index="E", columns="Z", values="Yield").sort_index()
    return t.columns.to_numpy(), t.index.to_numpy(), t.to_numpy()
def keep_for(fold, e):
    keep = np.ones(len(e), dtype=bool)
    if fold != "full": keep[int(fold[7:])] = False
    return keep

def initialize():
    OUT.mkdir(exist_ok=False)
    src = BASE / "grouped_linear_recalibrated_20261023_01"
    shutil.copy2(src / "source.csv", OUT / "source.csv")
    original = read(src / "protocol.json")
    tracked = [src / "grouped/smooth_1e-06/model.json", src / "source.csv", src / "target.csv",
               BASE / "grouped_linear_summary_20261023_01/artifacts_sha256.json",
               BASE / "stage1_product_preserved_20261020_01/archive_manifest.json"]
    write(OUT / "protocol.json", dict(status="initialized", selected_user_reference=str(tracked[0].relative_to(ROOT)),
        domain=[0., 14.], source_rows=441, target_rows=147, output="identity", data_loss="Direct-yield MSE only",
        families=FAMILIES, z_budgets=Z_BUDGETS, transfer_aware=[False, True], folds=FOLDS,
        target_anchors=original["target_energies"],
        source_gates=dict(rmse=.15, cv_rmse=.30, gain=3.),
        source_selection="Use only GEF: Pareto on source RMSE, full-refit energy CV, interpolation gain and constant count. Prefer qualified candidates; otherwise diagnostic fallback minimizing worst normalized gate ratio. Among scores within 5% choose least constants. Freeze before new target labels are opened.",
        charge_selection="Direct-yield greedy grammar, 12 additions; compare snapshots at 8 and 12 and jointly refine their Z shape constants on each fold's GEF only. Complete learned harmonics with normalized frequency >=55 are the oscillatory candidate group. Frequency threshold is an explicit grouping convention, not a parity input or fixed learned frequency.",
        energy_selection="At most three E functions to remove label-invisible E directions; tanh2 is a lower-capacity control. No network or fixed parity envelope.",
        transfer_aware_objective="Direct GEF MSE + unit-weight GEF sparse-three-anchor query MSE + 1e-5 mean squared target-coordinate interpolation map. Sparse anchors are first two and last available GEF energies, never held labels.",
        optimizer_budget=dict(z_refinement=220, energy_per_start=600),
        target_modes=["combined", "retained4", "atoms"], target_smoothing=[0., 1e-6],
        primary_transfer_mode="retained4", primary_target_smoothing=1e-6,
        primary_mode_reason="Keep four source-derived Z combinations per group, while reducing E capacity to 2/3; primary determined before fitting",
        labels_used_for_source=0, target_holdout=0, intermediate_target_truth=False,
        excluded=["output square", "sqrt-target loss", "fixed parity input", "hard cutoff", "normalization", "target GEF replay", "target tuning of source functions"],
        historical_sha256={str(p.relative_to(ROOT)): sha(p) for p in tracked}))
    emit(dict(event="initialized", output=str(OUT)))

def discover(folds):
    z, e, y = data()
    for fold in folds:
        folder = OUT / "source" / fold; folder.mkdir(parents=True, exist_ok=True)
        keep = keep_for(fold, e)
        write(folder / "fold.json", dict(train_energies=e[keep].tolist(), held_energy=None if fold=="full" else float(e[~keep][0])))
        destination = folder / "charge_search.json"
        if not destination.exists():
            begin = time.perf_counter()
            snaps, records = model.discover(z, y[keep], progress=lambda r: emit(dict(event="z_search", fold=fold, step=r["step"], family=r["selected"]["family"], nrmse=r["fit_nrmse"])))
            write(destination, dict(snapshots=snaps, candidates=records, seconds=time.perf_counter()-begin))
        snaps = read(destination)["snapshots"]
        for zb in Z_BUDGETS:
            output = folder / f"z{zb}.json"
            if output.exists(): continue
            atoms, info = model.refine_atoms(snaps[zb-1]["specs"], z, y[keep])
            write(output, dict(atoms=atoms, info=info))
            emit(dict(event="z_refined", fold=fold, budget=zb, **info))

def sources(folds):
    z, e, y = data(); protocol = read(OUT / "protocol.json")
    for fold in folds:
        keep = keep_for(fold, e); folder = OUT / "source" / fold
        assert read(folder / "fold.json")["train_energies"] == e[keep].tolist()
        for zb in Z_BUDGETS:
            charge = read(folder / f"z{zb}.json")
            atoms = charge["atoms"]
            for family in FAMILIES:
                for aware in [False, True]:
                    candidate = name(zb, family, aware); dest = folder / candidate
                    if (dest / "fit_info.json").exists(): continue
                    begin = time.perf_counter()
                    spec, info = model.fit_source(atoms, z, e[keep], y[keep], family, protocol["target_anchors"], aware)
                    info.update(candidate=candidate, fold=fold, z_budget=zb, family=family, transfer_aware=aware,
                                seconds=time.perf_counter()-begin, z_refinement_success=charge["info"]["success"])
                    if fold != "full":
                        pred = model.source_predict(spec, grid(e[~keep], z))
                        info.update(held_rmse=float(np.sqrt(np.mean((pred-y[~keep].ravel())**2))), held_prediction=pred.tolist())
                    dest.mkdir(parents=True, exist_ok=True)
                    write(dest / "model.json", spec); write(dest / "fit_info.json", info)
                    emit({k:info.get(k) for k in ["candidate","fold","source_rmse","held_rmse","amplification","success","nfev"]})

def select():
    protocol = read(OUT / "protocol.json"); rows=[]
    for zb in Z_BUDGETS:
        for family in FAMILIES:
            for aware in [False, True]:
                candidate = name(zb, family, aware)
                full = read(OUT / "source/full" / candidate / "fit_info.json")
                folds = [read(OUT / "source" / f / candidate / "fit_info.json") for f in FOLDS[1:]]
                row = {k:full[k] for k in ["candidate","z_budget","family","transfer_aware","source_rmse","amplification","invisible","fitted_constants","z_basis","energy_dimension"]}
                row.update(cv_rmse=float(np.sqrt(np.mean([f["held_rmse"]**2 for f in folds]))),
                           full_success=full["success"] and full["z_refinement_success"],
                           fold_success=sum(f["success"] and f["z_refinement_success"] for f in folds))
                gates=protocol["source_gates"]
                row["gate_ratio"] = max(row["source_rmse"]/gates["rmse"], row["cv_rmse"]/gates["cv_rmse"],row["amplification"]/gates["gain"])
                row["qualified"] = bool(row["gate_ratio"] <= 1 and row["invisible"]==0 and row["full_success"] and row["fold_success"]==7)
                rows.append(row)
    flags=pareto_flags(rows,["source_rmse","cv_rmse","amplification","fitted_constants"])
    for row, flag in zip(rows,flags): row["pareto"]=flag
    pool=[r for r in rows if r["qualified"]] or [r for r in rows if r["pareto"] and r["invisible"]==0]
    best=min(r["gate_ratio"] for r in pool)
    chosen=min((r for r in pool if r["gate_ratio"]<=best*1.05), key=lambda r:(r["fitted_constants"],r["gate_ratio"]))
    representatives={chosen["candidate"]:chosen}
    for candidate in [min(rows,key=lambda r:r["source_rmse"]), min(rows,key=lambda r:r["cv_rmse"]),
                      min((r for r in rows if r["transfer_aware"] != chosen["transfer_aware"] and r["family"]==chosen["family"] and r["z_budget"]==chosen["z_budget"]),key=lambda r:r["gate_ratio"])]:
        representatives[candidate["candidate"]]=candidate
    selection=dict(selected=chosen, representatives=list(representatives.values()), qualified_count=sum(r["qualified"] for r in rows),
                   new_target_labels_used=0, frozen_before_target_fit=True, historical_target_results_already_known=True)
    pd.DataFrame(rows).to_csv(OUT / "source_summary.csv",index=False); write(OUT / "selection.json",selection)
    emit(dict(event="source_selected",**selection))

def transfer():
    selection=read(OUT / "selection.json"); selected_hash=sha(OUT / "selection.json")
    protocol=read(OUT / "protocol.json")
    src=BASE / "grouped_linear_recalibrated_20261023_01/target.csv"
    shutil.copy2(src, OUT / "target.csv")
    t=pd.read_csv(src,float_precision="round_trip").sort_values(["E","Z"])
    ze,y=t[["Z","E"]].to_numpy(),t.Yield.to_numpy(); z,e,sy=data()
    dense=grid(np.linspace(0,14,29),z); check=grid(np.linspace(0,14,561),z); rows=[]
    for choice in selection["representatives"]:
        spec=read(OUT / "source/full" / choice["candidate"] / "model.json")
        for mode in protocol["target_modes"]:
            bank=model.make_bank(spec,z,e,sy,mode)
            for smooth in protocol["target_smoothing"]:
                dest=OUT / "target" / choice["candidate"] / mode / f"s{smooth:g}"
                fitted,info=model.fit_target(spec,bank,mode,ze,y,dense,smooth)
                values=model.target_predict(fitted,check).reshape(-1,len(z)); pred=model.target_predict(fitted,ze)
                totals=values.sum(1)
                info.update(candidate=choice["candidate"],mode=mode,source_digest=digest(spec),selection_sha256=selected_hash,
                    total_min=float(totals.min()),total_max=float(totals.max()),min_yield=float(values.min()),
                    negative_points=int(np.sum(values<-1e-8)),evaluated_integer_points=values.size,
                    max_negative_mass=float(np.maximum(-values,0).sum(1).max()),path=str(dest.relative_to(OUT)))
                for en,label in zip(sorted(t.E.unique()),["thermal","half","fourteen"]):
                    mask=t.E.to_numpy()==en;info["rmse_"+label]=float(np.sqrt(np.mean((pred[mask]-y[mask])**2)))
                dest.mkdir(parents=True,exist_ok=True);write(dest / "model.json",fitted);write(dest / "fit_info.json",info)
                rows.append(info);emit(info)
    assert selected_hash==sha(OUT / "selection.json")
    pd.DataFrame(rows).to_csv(OUT / "target_summary.csv",index=False)
    protocol.update(status="fitting_complete",active_jobs=0,target_models=len(rows),source_models=28*8)
    write(OUT / "protocol.json",protocol)

def polish(folds):
    z,e,y=data()
    for fold in folds:
        keep=keep_for(fold,e);folder=OUT / "source" / fold
        for zb in Z_BUDGETS:
            path=folder / f"z{zb}.json"; saved=read(path)
            if saved["info"]["success"] or saved.get("continuation_done"):continue
            shutil.copy2(path,path.with_name(f"z{zb}_initial220.json"))
            atoms,info=model.refine_atoms(saved["atoms"],z,y[keep],budget=780)
            info["initial_nfev"]=saved["info"]["nfev"]
            info["total_nfev"]=info["nfev"]+info["initial_nfev"]
            write(path,dict(atoms=atoms,info=info,continuation_done=True))
            emit(dict(event="z_continued",fold=fold,budget=zb,**info))

if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["init","discover","polish","source","select","transfer"])
    p.add_argument("--folds",default=",".join(FOLDS));args=p.parse_args()
    if args.phase=="init":initialize()
    elif args.phase=="discover":discover(args.folds.split(","))
    elif args.phase=="polish":polish(args.folds.split(","))
    elif args.phase=="source":sources(args.folds.split(","))
    elif args.phase=="select":select()
    elif args.phase=="transfer":transfer()
