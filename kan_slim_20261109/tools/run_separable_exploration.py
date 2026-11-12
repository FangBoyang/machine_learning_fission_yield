"""Staged exploration: elementary E, source stability, then budget-matched depth."""
from pathlib import Path
import argparse
import shutil
import time
import run_compact_source_study as study
import numpy as np
import pandas as pd
from interpretability import separable_exploration as model
from interpretability.grouped_product_transfer import grid
from interpretability.frozen_product_transfer import digest

OUT=study.BASE/"separable_exploration_20261021_01"
PARENT=study.BASE/"compact_stable_study_20261020_01"
SHALLOW=["linear_exp","biexp","birational","logquad","powerquad","linear_tanh","double_tanh","mlp4","free4"]
FOLDS=["full"]+[f"holdout{i}" for i in range(1,8)]


def initialize():
    OUT.mkdir(parents=True,exist_ok=False)
    shutil.copy2(PARENT/"source.csv",OUT/"source.csv")
    parent=study.read(PARENT/"protocol.json")
    p=dict(status="initialized",source_sha256=study.sha(OUT/"source.csv"),
        anchors=parent["target_anchor_coordinates"],input_variables=["Z","E"],
        source_z_bank="Each fold's prior C(no stability) GEF-only learned Z atom bank; shapes frozen, all new C and E parameters fit directly to fold GEF",
        fold_local_bank_provenance={},source_target_labels_used=0,
        shallow_cases=SHALLOW,source_stability_followup="Best two elementary families by seven-fold CV, then lambda=1e-5",
        depth_trigger="More than half of shallow candidates fail source qualifications, or no shallow transfer passes joint diagnostic gates",
        depth_cases=[f"{f}_s{s:g}" for f in ["mlp9","mlp4x4","free8","free4x4"] for s in [0.,1e-5]],
        depth_parameter_match="mlp9/mlp4x4: 36 E parameters, constant plus two outputs. free8/free4x4: 40 E parameters, three learned outputs. Bias-free linear output.",
        source_budget="Two starts; root variable projection max150 then point/root fit max500; identical per start for matched depth",
        source_gates=dict(rmse=.15,cv_rmse=.2702616062842062*1.1,gain=3.,invisible=0),
        target_gates=dict(rmse=.5,rmse_fourteen=.4,total_deviation=5.),
        target_gates_note="Exploratory training/diagnostic thresholds, not validation of unobserved target energies",
        transfer_modes=["combined_grouped","retained4_grouped","atoms"],
        transfer_note="Retained4 includes the 3 fitted source Z functions plus one source-residual Z direction. Atoms uses full frozen Z dictionary. No new target-learned internal shapes.",
        target_smoothing=[0.,1e-6],target_starts=[0,1,2],all_target_rows=147,
        source_selection="freeze two best qualified sources by CV, else two best CV diagnostics, before each batch's target fits",
        depth_transfer_selection="Transfer all eight matched source settings after freezing source results; both source-stability weights in both architecture pairs",
        independent_target_intermediate_truth=False,
        excluded=["parity input","fixed oscillation frequency","forced 14 MeV cutoff","yield normalization","GEF target penalty"])
    for fold in FOLDS:
        path=PARENT/"source"/fold/"r3_e5_z12_s0/formula.json"
        p["fold_local_bank_provenance"][fold]=dict(path=str(path),sha256=study.sha(path),
            fold=study.read(path.parent.parent/"fold.json"))
    study.write(OUT/"protocol.json",p)
    code=OUT/"code";code.mkdir()
    for path in [Path(__file__),study.ROOT/"pipeline/src/interpretability/separable_exploration.py",
                 study.ROOT/"pipeline/tests/test_separable_exploration.py"]:
        shutil.copy2(path,code/path.name)
    study.emit(dict(event="initialized",output=str(OUT)))


def cases(phase):
    if phase=="shallow":return [(x,0.) for x in SHALLOW]
    if phase=="stable":return [(x,1e-5) for x in study.read(OUT/"stable_plan.json")["families"]]
    if phase=="depth":
        assert study.read(OUT/"depth_decision.json")["triggered"]
        return [(x,s) for x in ["mlp9","mlp4x4","free8","free4x4"] for s in [0.,1e-5]]
    raise ValueError(phase)


def source(phase,fold):
    z,e,y=study.load_source(OUT);p=study.read(OUT/"protocol.json")
    provenance=p["fold_local_bank_provenance"][fold];path=Path(provenance["path"])
    assert study.sha(path)==provenance["sha256"]
    atoms=study.read(path)["z"]
    held=None if fold=="full" else int(fold.replace("holdout",""))
    keep=np.ones(len(e),bool)
    if held is not None:keep[held]=False
    assert provenance["fold"]["train_energies"]==e[keep].tolist()
    folder=OUT/"source"/phase/fold;folder.mkdir(parents=True,exist_ok=True)
    study.write(folder/"fold.json",dict(held_energy=None if held is None else float(e[held]),
        train_energies=e[keep].tolist(),z_bank=provenance,target_yields_used=0))
    for family,stability in cases(phase):
        name=f"{family}_s{stability:g}";dest=folder/name
        if (dest/"fit_info.json").exists():continue
        start=time.perf_counter()
        spec,info=model.fit(atoms,z,e[keep],y[keep],family,p["anchors"],stability)
        dest.mkdir(parents=True,exist_ok=True);study.write(dest/"model.json",spec)
        info.update(candidate=name,phase=phase,fold=fold,seconds=time.perf_counter()-start)
        if held is not None:
            pred=model.source_predict(spec,grid(e[held:held+1],z))
            info["held_rmse"]=study.rmse(pred,y[held])
            study.write(dest/"held_prediction.json",dict(prediction=pred.tolist(),energy=float(e[held])))
        study.write(dest/"fit_info.json",info)
        study.emit({k:info[k] for k in ["candidate","phase","fold","source_rmse","success","nfev","amplification","seconds"]}|{"held_rmse":info.get("held_rmse")})


def summarize(phase):
    p=study.read(OUT/"protocol.json");rows=[]
    for family,stability in cases(phase):
        name=f"{family}_s{stability:g}"
        full=study.read(OUT/"source"/phase/"full"/name/"fit_info.json")
        folds=[study.read(OUT/"source"/phase/fold/name/"fit_info.json") for fold in FOLDS[1:]]
        row={k:full[k] for k in ["candidate","source_rmse","fitted_constants","amplification","invisible"]}
        row.update(phase=phase,cv_rmse=float(np.sqrt(np.mean([r["held_rmse"]**2 for r in folds]))),
            full_success=full["success"],fold_success=sum(r["success"] for r in folds),
            family=family,stability=stability)
        gates=p["source_gates"]
        row["qualified"]=bool(row["source_rmse"]<=gates["rmse"] and row["cv_rmse"]<=gates["cv_rmse"]
            and row["amplification"]<=gates["gain"] and row["invisible"]==0)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/f"{phase}_summary.csv",index=False)
    study.emit(dict(phase=phase,summary=rows))
    return rows


def plan_stable():
    rows=summarize("shallow")
    families=[r["family"] for r in sorted((r for r in rows if not r["family"].startswith(("mlp","free"))),key=lambda r:r["cv_rmse"])[:2]]
    study.write(OUT/"stable_plan.json",dict(families=families,reason="Best two elementary families by source-only whole-energy CV",target_yields_used=0))


def select(batch):
    phases=["shallow","stable"] if batch=="shallow" else ["depth"]
    rows=sum([summarize(phase) for phase in phases],[])
    qualified=[r for r in rows if r["qualified"]]
    selected=sorted(qualified or rows,key=lambda r:(r["cv_rmse"],r["fitted_constants"]))[:2]
    if batch=="depth":
        # Full matched factorial: don't confound depth with a per-architecture
        # choice of source regularization. All source choices freeze first.
        selected=rows
    study.write(OUT/f"{batch}_selection.json",dict(representatives=selected,
        source_qualified_count=len(qualified),all_cases=len(rows),frozen_before_batch_target_fit=True,
        labels_used_for_source=0,exploratory_history="Prior target studies already known; current source choice uses only GEF diagnostics"))
    study.emit(dict(event="source_selection",batch=batch,selected=selected,qualified=len(qualified)))


def transfer(batch):
    selection_file=OUT/f"{batch}_selection.json";checksum=study.sha(selection_file)
    selection=study.read(selection_file);p=study.read(OUT/"protocol.json")
    target_path=study.BASE/"stage2_product_transfer_20261020_02/target.csv"
    target=pd.read_csv(target_path,float_precision="round_trip").sort_values(["E","Z"])
    assert len(target)==147
    shutil.copy2(target_path,OUT/"target.csv")
    ze,y=target[["Z","E"]].to_numpy(),target.Yield.to_numpy()
    z,e,sy=study.load_source(OUT);dense=grid(np.linspace(0,14,29))
    check=grid(np.linspace(0,14,281));rows=[]
    for choice in selection["representatives"]:
        source_path=OUT/"source"/choice["phase"]/"full"/choice["candidate"]/"model.json"
        spec=study.read(source_path);source_hash=digest(spec)
        for mode in p["transfer_modes"]:
            bank=model.make_bank(spec,z,e,sy,mode)
            for smooth in p["target_smoothing"]:
                for seed in p["target_starts"]:
                    dest=OUT/"target"/batch/choice["candidate"]/mode/f"s{smooth:g}"/f"seed{seed}"
                    if (dest/"fit_info.json").exists():
                        rows.append(study.read(dest/"fit_info.json"));continue
                    fitted,info=model.fit_target(spec,bank,mode.endswith("grouped"),ze,y,dense,smooth,seed)
                    assert digest(fitted["source"])==source_hash==digest(spec)
                    pred=model.target_predict(fitted,ze);values=model.target_predict(fitted,check).reshape(-1,49)
                    totals=values.sum(1);info.update(source=choice["candidate"],phase=choice["phase"],batch=batch,mode=mode,
                        rmse=study.rmse(pred,y),total_min=float(totals.min()),total_max=float(totals.max()),
                        source_digest=source_hash,source_selection_sha256=checksum,
                        source_qualified=choice["qualified"],path=str(dest.relative_to(OUT)))
                    for energy,label in zip(sorted(target.E.unique()),["thermal","half","fourteen"]):
                        mask=target.E.to_numpy()==energy;info["rmse_"+label]=study.rmse(pred[mask],y[mask])
                    g=p["target_gates"]
                    info["joint_diagnostic_pass"]=bool(choice["qualified"] and info["rmse"]<=g["rmse"] and
                        info["rmse_fourteen"]<=g["rmse_fourteen"] and max(abs(totals-200))<=g["total_deviation"])
                    dest.mkdir(parents=True,exist_ok=True);study.write(dest/"model.json",fitted);study.write(dest/"fit_info.json",info)
                    rows.append(info)
                    study.emit({k:info[k] for k in ["source","mode","smooth","seed","rmse","total_min","total_max","success","joint_diagnostic_pass"]})
    pd.DataFrame(rows).to_csv(OUT/f"{batch}_target_summary.csv",index=False)
    assert checksum==study.sha(selection_file)
    if batch=="shallow":
        failures=selection["all_cases"]-selection["source_qualified_count"]
        decision=dict(triggered=failures>selection["all_cases"]/2 or not any(r["joint_diagnostic_pass"] for r in rows),
            failed_shallow_source_cases=failures,total_shallow_source_cases=selection["all_cases"],
            any_joint_diagnostic_pass=any(r["joint_diagnostic_pass"] for r in rows),
            reason="User-authorized depth comparison after shallow alternatives substantially fail; matched 36- and 40-parameter E pairs")
        study.write(OUT/"depth_decision.json",decision);study.emit(decision)


def capacity():
    z,e,y=study.load_source(OUT);p=study.read(OUT/"protocol.json");rows=[]
    for family in [x for x in SHALLOW if not x.startswith(("mlp","free"))]:
        spec,info=model.fit([],z,e,y,family,p["anchors"],budget=250,free_z=True)
        row={k:info[k] for k in ["source_rmse","success","nfev","amplification"]}
        row["family"]=family;rows.append(row);study.emit(dict(event="free_Z_capacity",**row))
    study.write(OUT/"energy_capacity_probe.json",dict(note="49 independent charge coefficients per E function, no held-energy validation; numerical capacity diagnostic, not usable symbolic model",results=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["init","capacity","shallow","stable","depth","plan-stable","select","transfer"])
    parser.add_argument("--fold",default="full")
    parser.add_argument("--batch",choices=["shallow","depth"],default="shallow")
    args=parser.parse_args()
    if args.phase=="init":initialize()
    elif args.phase=="capacity":capacity()
    elif args.phase=="plan-stable":plan_stable()
    elif args.phase=="select":select(args.batch)
    elif args.phase=="transfer":transfer(args.batch)
    else:
        for fold in FOLDS if args.fold=="all" else [args.fold]:source(args.phase,fold)
