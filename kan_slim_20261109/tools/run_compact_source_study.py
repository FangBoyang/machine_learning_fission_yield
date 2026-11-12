"""Bounded complexity-aware source study, then frozen-bank target diagnostics."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"pipeline/output/interpretability"
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
sys.path.insert(0,str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
import torch
from interpretability.compact_source import (
    ENERGY_FAMILIES,discover_charge,fit_direct,source_groups,readout_design,fit_transfer)
from interpretability.product_symbolic import numpy_predict,write_formula,ProductSource,fit_source,tensor
from interpretability.source_complexity import formula_energy_geometry,pareto_flags
from interpretability.grouped_product_transfer import grid,GroupedReadout,write_numpy_export
from interpretability.frozen_product_transfer import digest

RUN_DEFAULT="compact_source_study_20261020_01"
BUDGETS=[4,6,8]

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def write(p,value):Path(p).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def emit(value):print(json.dumps(value,ensure_ascii=True),flush=True)
def rmse(a,b):return float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))
def load_source(out):
    data=pd.read_csv(out/"source.csv",float_precision="round_trip")
    table=data.pivot(index="E",columns="Z",values="Yield").sort_index()
    return table.columns.to_numpy(),table.index.to_numpy(),table.to_numpy()
def candidates():
    return [(f"{family}_z{budget}",family,budget) for family in ENERGY_FAMILIES for budget in BUDGETS]


def initialize(out):
    out.mkdir(parents=True,exist_ok=False)
    source=BASE/"stage1_product_screen_20261020_01/source.csv"
    shutil.copy2(source,out/"source.csv")
    prior=read(BASE/"grouped_product_transfer_20261020_01/protocol.json")
    z,e,y=load_source(out)
    policy=dict(status="initialized",source_rows=int(y.size),source_energies=e.tolist(),
        source_sha256=sha(out/"source.csv"),inputs=["Z","E"],target_labels_used_for_source=0,
        target_anchor_coordinates=prior["target_provenance"]["energies"],
        source_folds=[dict(name=f"holdout{i}",held_index=i,held_energy=float(e[i]))
                      for i in range(1,len(e)-1)],
        source_model="Y=[phi_Z(Z)^T C g_E(E)]^2, identity E mixing; scalar energy basis dimension 2/3/4",
        source_loss="mean(((S^2-Y)/20)^2)+mean(((S-sqrt(Y))/sqrt(20))^2)",
        z_addition_budgets=BUDGETS,energy_families=ENERGY_FAMILIES,
        complexity="Z shape constants + E shape constants + all C entries; fixed E identity entries reported separately",
        z_search="Fold-local direct sqrt(GEF) multioutput grammar search, max frequency 80 in normalized Z, no fixed period",
        z_shape_refinement="Z shapes learned during each fold search then fixed while C and E shapes are calibrated",
        e_bounds="center [-1.4,1.4], width [0.08,2] in normalized E, exponential slope [-4,4]; declared generic shape limits",
        source_optimizer="Four root variable-projection starts (max160), best two distinct starts joint point/root least-squares(max450), exact Jacobian",
        selection=dict(primary_source_rmse_cap=.15,energy_dimension_cap=3,
                       amplification_cap=3.,near_best_cv_relative=1.10,
                       rule="Among fully identifiable candidates meeting source fit and gain caps, smallest fitted-constant count within 10% of best aggregate whole-energy CV RMSE; tie by CV",
                       fallback="If no qualified candidate, declare none; diagnostic representative is best CV among <=3 E dimensions",
                       transfer_representatives="primary plus lowest CV within each nominal E dimension 2/3/4; at most four; selected before target labels are read"),
        cv_note="Refit charge search and energy shapes in every held-energy fold. Reused GEF data: model-selection diagnostic, not final independent test.",
        transfer=dict(modes=["shared","grouped"],smooth=[0.,1e-6],starts=[0,1,2],
                      all_target_rows=147,source_internal_constants_frozen=True,
                      group_rule="Complete learned Z harmonic atoms with normalized frequency >=55; exploratory group, not unique physical parity component",
                      regularizer="Optional generic energy curvature, identical scaling as previous study"),
        excluded=["parity input","fixed period","hard high-energy cutoff","yield normalization","GEF readout anchor","target-driven source selection"],
        independent_intermediate_target_truth=False)
    write(out/"protocol.json",policy)
    code=out/"code";code.mkdir()
    for p in [Path(__file__),ROOT/"pipeline/src/interpretability/compact_source.py",
              ROOT/"pipeline/src/interpretability/source_complexity.py",
              ROOT/"pipeline/src/interpretability/product_symbolic.py",
              ROOT/"pipeline/tests/test_compact_source.py"]:
        shutil.copy2(p,code/p.name)
    emit(dict(event="initialized",output=str(out),candidates=len(candidates()),folds=7))


def source_fold(out,name):
    z,e,y=load_source(out)
    protocol=read(out/"protocol.json")
    assert sha(out/"source.csv")==protocol["source_sha256"]
    folder=out/"source"/name;folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    held=None if name=="full" else int(name.replace("holdout",""))
    keep=np.ones(len(e),bool)
    if held is not None:keep[held]=False
    write(folder/"fold.json",dict(name=name,train_energies=e[keep].tolist(),
          held_energy=None if held is None else float(e[held]),source_sha256=sha(out/"source.csv"),
          all_discovery_and_calibration_use_only_train_rows=True))
    discovery=folder/"charge_search.json"
    if discovery.exists():
        snapshots=read(discovery)["snapshots"]
    else:
        snapshots,records=discover_charge(z,y[keep],max(BUDGETS),
            progress=lambda row:emit(dict(event="z_search",fold=name,**row)))
        write(discovery,dict(snapshots=snapshots,candidates=records))
    if len(snapshots)<max(BUDGETS):
        raise RuntimeError("Charge search ended before the declared maximum budget")
    rows=[]
    for model_name,family,budget in candidates():
        dest=folder/model_name
        if (dest/"fit_info.json").exists():
            info=read(dest/"fit_info.json")
        else:
            spec,info=fit_direct(snapshots[budget-1]["specs"],z,e[keep],y[keep],family)
            write_formula(dest,spec)
            geometry=formula_energy_geometry(spec,np.linspace(0,14,281),protocol["target_anchor_coordinates"])
            write(dest/"energy_geometry.json",geometry)
            info.update(candidate=model_name,fold=name,z_additions=budget,
                        geometry_energy_rank=geometry["dense_rank"],
                        anchor_rank=geometry["anchor_rank"],
                        energy_invisible_directions=geometry["invisible_directions"],
                        amplification=geometry["max_identifiable_l2_gain"],
                        oscillatory_groups=source_groups(spec))
            if held is not None:
                pred=numpy_predict(spec,grid(e[held:held+1],z))
                info["held_rmse"]=rmse(pred,y[held])
                write(dest/"held_prediction.json",dict(E=float(e[held]),Z=z.tolist(),prediction=pred.tolist()))
            write(dest/"fit_info.json",info)
        rows.append(info)
        emit(dict(event="source_fit",fold=name,candidate=model_name,
                  rmse=info["source_rmse"],held_rmse=info.get("held_rmse"),
                  constants=info["fitted_constants"],gain=info["amplification"],
                  success=info["success"]))
    # Same GEF folds for the old numerical rank-four source architecture.
    if not (folder/"numeric_reference.json").exists():
        model=ProductSource(z,e[keep],y[keep],rank=4)
        info=fit_source(model,grid(e[keep],z),y[keep].ravel())
        write(folder/"numeric_reference_model.json",model.export())
        if held is not None:
            with torch.no_grad():pred=model(tensor(grid(e[held:held+1],z))).numpy()
            info["held_rmse"]=rmse(pred,y[held])
        write(folder/"numeric_reference.json",info)
    write(folder/"completion.json",dict(status="complete",candidates=len(rows),seconds=time.perf_counter()-start))
    emit(dict(event="source_fold_complete",fold=name,seconds=time.perf_counter()-start))


def select(out):
    protocol=read(out/"protocol.json")
    z,e,y=load_source(out)
    rows=[]
    for name,family,budget in candidates():
        full=read(out/"source/full"/name/"fit_info.json")
        folds=[read(out/"source"/f["name"]/name/"fit_info.json") for f in protocol["source_folds"]]
        row={k:full[k] for k in ["candidate","energy_dimension","z_additions","fitted_constants",
                                "source_rmse","geometry_energy_rank","energy_invisible_directions","amplification"]}
        row["cv_rmse"]=float(np.sqrt(np.mean([f["held_rmse"]**2 for f in folds])))
        row["worst_fold_rmse"]=max(f["held_rmse"] for f in folds)
        row["source_solver_success"]=full["success"]
        row["cv_solver_success"]=sum(f["success"] for f in folds)
        rule=protocol["selection"]
        row["qualified"]=bool(row["source_rmse"]<=rule["primary_source_rmse_cap"]
            and row["energy_dimension"]<=rule["energy_dimension_cap"]
            and row["geometry_energy_rank"]==row["energy_dimension"]
            and row["energy_invisible_directions"]==0 and row["amplification"]<=rule["amplification_cap"])
        rows.append(row)
    for row,flag in zip(rows,pareto_flags(rows,["cv_rmse","fitted_constants","amplification","energy_invisible_directions"])):
        row["pareto"]=flag
    qualified=[r for r in rows if r["qualified"]]
    if qualified:
        best_cv=min(r["cv_rmse"] for r in qualified)
        near=[r for r in qualified if r["cv_rmse"]<=1.1*best_cv]
        primary=min(near,key=lambda r:(r["fitted_constants"],r["cv_rmse"]))["candidate"]
    else:
        primary=min((r for r in rows if r["energy_dimension"]<=3),key=lambda r:r["cv_rmse"])["candidate"]
    representatives=[primary]
    for q in [2,3,4]:
        dimension_rows=[r for r in rows if r["energy_dimension"]==q]
        if not dimension_rows:
            continue
        name=min(dimension_rows,key=lambda r:r["cv_rmse"])["candidate"]
        if name not in representatives:representatives.append(name)
    pd.DataFrame(rows).to_csv(out/"source_summary.csv",index=False)
    fold_refs=[read(out/"source"/f["name"]/"numeric_reference.json")["held_rmse"] for f in protocol["source_folds"]]
    linear=[]
    for i in range(1,len(e)-1):
        keep=np.arange(len(e))!=i
        pred=np.array([np.interp(e[i],e[keep],column) for column in y[keep].T])
        linear.append(rmse(pred,y[i]))
    result=dict(status="source_selection_frozen",primary=primary,qualified_candidates=len(qualified),
                primary_is_qualified=bool(qualified),transfer_representatives=representatives,
                target_yield_labels_accessed=False,
                numeric_rank4_whole_energy_cv_rmse=float(np.sqrt(np.mean(np.square(fold_refs)))),
                linear_yield_whole_energy_cv_rmse=float(np.sqrt(np.mean(np.square(linear)))),
                summary_sha256=sha(out/"source_summary.csv"))
    write(out/"selection.json",result)
    emit(result)


def transfer(out):
    selection=read(out/"selection.json")
    assert sha(out/"source_summary.csv")==selection["summary_sha256"]
    selection_hash=sha(out/"selection.json")
    target_path=BASE/"stage2_product_transfer_20261020_02/target.csv"
    target=pd.read_csv(target_path,float_precision="round_trip").sort_values(["E","Z"])
    assert len(target)==147 and target.E.nunique()==3 and target.Z.nunique()==49
    ze,y=target[["Z","E"]].to_numpy(),target.Yield.to_numpy()
    shutil.copy2(target_path,out/"target.csv")
    dense=grid(np.linspace(0,14,29))
    checks=np.vstack([grid(np.linspace(0,14,281)),grid(np.arange(.025,14,.05))])
    rows=[];audits=[]
    for source_name in selection["transfer_representatives"]:
        source_dir=out/"source/full"/source_name
        spec=read(source_dir/"formula.json")
        source_digest=digest(spec)
        terms=source_groups(spec)
        for mode in ["shared","grouped"]:
            if mode=="grouped" and not terms:
                emit(dict(event="skipped_grouped_no_harmonic_atoms",source=source_name))
                continue
            for smooth in [0.,1e-6]:
                for seed in [0,1,2]:
                    name=f"{source_name}/{mode}/smooth_{smooth:g}/start{seed}"
                    dest=out/"transfer"/name
                    if (dest/"fit_info.json").exists():
                        info=read(dest/"fit_info.json")
                        exported=read(dest/"model.json")
                        weights=np.array(exported["external_weights"])
                    else:
                        weights,info=fit_transfer(spec,ze,y,dense,mode,smooth,seed)
                        dest.mkdir(parents=True,exist_ok=True)
                        model=GroupedReadout(spec,weights,terms or [1],mode)
                        exported=model.export()
                        write(dest/"model.json",exported)
                        write_numpy_export(dest,exported,source_dir/"formula_numpy.py")
                        pred=(readout_design(spec,ze,mode)@weights.ravel())**2
                        values=(readout_design(spec,checks,mode)@weights.ravel())**2
                        totals=np.r_[values[:13769].reshape(-1,49).sum(1),values[13769:].reshape(-1,49).sum(1)]
                        info.update(model=name,source=source_name,rmse=rmse(pred,y),
                                    total_min=float(totals.min()),total_max=float(totals.max()),
                                    source_digest=source_digest,oscillatory_terms=terms)
                        for energy,label in zip(sorted(target.E.unique()),["thermal","half","fourteen"]):
                            mask=target.E.to_numpy()==energy
                            info["rmse_"+label]=rmse(pred[mask],y[mask])
                            info["d3_error_"+label]=rmse(np.diff(pred[mask],n=3),np.diff(y[mask],n=3))
                        write(dest/"fit_info.json",info)
                    restored=GroupedReadout.from_export(exported)
                    pred=restored(checks)
                    loader=importlib.util.spec_from_file_location("independent_compact",dest/"formula_numpy.py")
                    module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module)
                    independent=module.grouped_yield_ze(checks[:,0],checks[:,1])
                    np.testing.assert_allclose(pred,independent,atol=1e-8,rtol=1e-10)
                    assert digest(spec)==source_digest==restored.export()["source_digest"]
                    audits.append(dict(model=name,checked_points=len(checks),source_frozen=True,
                                       independent_numpy_max_error=float(np.max(abs(pred-independent))),
                                       finite=bool(np.isfinite(pred).all()),nonnegative=bool((pred>=0).all())))
                    rows.append(info)
                    emit(dict(event="target_fit",model=name,rmse=info["rmse"],success=info["success"],
                              total=[info["total_min"],info["total_max"]],invisible=info["target_invisible_directions"]))
                    pd.DataFrame(rows).to_csv(out/"transfer_summary.csv",index=False)
    assert sha(out/"selection.json")==selection_hash
    write(out/"transfer_audit.json",audits)
    write(out/"training_completion.json",dict(status="training_complete",
          source_full_candidates=len(candidates()),source_fold_fits=7*len(candidates()),
          target_models=len(rows),source_selection_frozen_before_target=True,
          selection_sha256=selection_hash,target_sha256=sha(out/"target.csv")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["init","source","select","transfer"])
    parser.add_argument("--split",default="all")
    parser.add_argument("--run-id",default=RUN_DEFAULT)
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=BASE/args.run_id
    if args.phase=="init":initialize(out)
    elif args.phase=="source":
        names=["full"]+[f["name"] for f in read(out/"protocol.json")["source_folds"]]
        for name in names if args.split=="all" else [args.split]:
            source_fold(out,name)
    elif args.phase=="select":select(out)
    else:transfer(out)
