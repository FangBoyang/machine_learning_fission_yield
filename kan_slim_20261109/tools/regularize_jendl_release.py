"""Bounded soft-constraint follow-up to the Z-release and E-edge ablations."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key]="1"
import json, shutil
import optimize_jendl_basis_release as run
from optimize_jendl_coupling import split_bank,solve
from optimize_jendl_basis_release import grid
import numpy as np
import pandas as pd

OUT=run.OUT/"shrinkage"


def main():
    OUT.mkdir(exist_ok=False)
    table=pd.read_csv(run.OUT/"comparison.csv")
    pool=table[(table.nominal_weights<=42)&(table.osc_directions>3)]
    good_min=pool[(pool.min_yield>=-.22562)&(pool.osc_rms14<=.09426)]
    parents=set()
    for count,group in good_min.groupby("nominal_weights"):
        parents.add(group.sort_values("rmse").iloc[0]["case"])
    parents.update(pool.sort_values("rmse").head(4)["case"])
    parents.update(["release_01_06","release_01_04_06_09"])
    parents=sorted(parents)
    strengths=np.logspace(-6,2,17)
    run.write(OUT/"protocol.json",dict(parents=parents,penalty_strengths=strengths.tolist(),
        penalty_scopes=["polynomial","all"],new_functions=False,
        explanation="Quadratic RMS penalty on the non-source oscillatory Z subspace, using its existing E functions. The source Z span is unpenalized. All target weights remain fitted; penalty is an explicit added training preference.",
        target_labels_train_only=True,no_monotonic_or_positivity_constraint=True,
        guards="No worse continuous minimum than old24; sampled odd RMS non-increasing; odd RMS14 <=1.25 times old30; all three anchor RMSE no worse than old24; total error <=1e-3",
        selection="Prefer smallest target weight count within5percent of best guarded RMSE across all three searches, then lowest RMSE; all results are exploratory."))
    protocol=run.read(run.OUT/"protocol.json")
    base=run.read(run.PREVIOUS/"bank_followup/source3_constant_5_3_p0_t0/model.json")
    spec=base["source"]
    t=pd.read_csv(run.OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze,y,z=t[["Z","E"]].to_numpy(),t.Yield.to_numpy(),np.sort(t.Z.unique())
    dense=grid(np.linspace(0,14,29),z)
    def guard(r):
        return bool(r["min_yield"]>=protocol["baseline_metrics"]["min_yield"]-1e-8
            and r["osc_positive_variation"]<=1e-7
            and r["osc_rms14"]<=1.25*protocol["pilot_metrics"]["osc_rms14"]
            and max(abs(r["total_min"]-200),abs(r["total_max"]-200))<=1e-3
            and all(a<=b+1e-8 for a,b in zip(r["per_energy_rmse"],protocol["baseline_metrics"]["per_energy_rmse"])))
    rows=[]
    for parent in parents:
        original=run.read(run.OUT/"models"/parent/"model.json")
        banks,retained=split_bank(spec,base["z_banks"],original["z_banks"],z)
        for scope in ["polynomial","all"]:
            for j,strength in enumerate(strengths):
                model,info=solve(spec,banks,retained,"full",ze,y,dense,penalty=float(strength),penalty_scope=scope)
                case=parent+f"__{scope}_{j:02}"
                info.update(case=case,parent=parent,**run.metrics(model,ze,y,z))
                info["screen_pass"]=guard(info)
                run.write(OUT/"models"/case/"model.json",model)
                run.write(OUT/"models"/case/"fit_info.json",info)
                rows.append(info)
        eligible=[r for r in rows if r["screen_pass"]]
        print(json.dumps(dict(parent=parent,fits=len(rows),best=min(eligible,key=lambda r:r["rmse"]) if eligible else None)),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"comparison.csv",index=False)
    combined=[]
    for folder in [run.OUT,run.OUT/"coupling",OUT]:
        for path in (folder/"models").glob("*/fit_info.json"):
            r=run.read(path)
            r["model_path"]=str(path.with_name("model.json").relative_to(run.OUT))
            r["final_guard_pass"]=guard(r)
            combined.append(r)
    eligible=[r for r in combined if r["nominal_weights"]<=42 and r["final_guard_pass"]]
    best=min(eligible,key=lambda r:r["rmse"])
    near=[r for r in eligible if r["rmse"]<=best["rmse"]*1.05]
    choice=min(near,key=lambda r:(r["nominal_weights"],r["rmse"]))
    sizes=sorted(set(r["nominal_weights"] for r in eligible))
    frontier=[min([r for r in eligible if r["nominal_weights"]==n],key=lambda r:r["rmse"]) for n in sizes]
    run.write(OUT/"selection.json",dict(choice=choice,best_screened=best,best_by_weight_count=frontier,
        all_models=len(combined),guards_include_all_anchor_energies=True,
        prior_candidates_not_deleted=True,independent_target_test=False))
    for path,value in protocol["tracked_sha256"].items():assert run.sha(run.ROOT/path)==value
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    shutil.copy2(Path(__file__).with_name("optimize_jendl_coupling.py"),OUT/"coupling_solver_snapshot.py")
    print(json.dumps(dict(status="complete",models=len(rows),choice=choice,best_screened=best)),flush=True)


if __name__=="__main__":main()
