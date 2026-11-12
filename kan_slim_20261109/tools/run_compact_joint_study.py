"""Declared adaptive follow-up: joint constants and a compact mixed E span."""
from pathlib import Path
import argparse
import shutil
import time
import run_compact_source_study as study
from interpretability.compact_joint import fit_joint
from interpretability.product_symbolic import numpy_predict,write_formula
from interpretability.source_complexity import formula_energy_geometry
from interpretability.compact_source import source_groups
from interpretability.grouped_product_transfer import grid
import numpy as np
import torch

BASE=study.BASE
PARENT=BASE/"compact_source_study_20261020_01"
CASES=[("r2_e4_z8",2,2,8),("r3_e4_z6",3,2,6),("r3_e4_z8",3,2,8),
       ("r3_e5_z8",3,3,8),("r4_e5_z8",4,3,8)]
study.candidates=lambda:[(name,None,budget) for name,rank,n,budget in CASES]


def initialize(out):
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(PARENT/"source.csv",out/"source.csv")
    p=study.read(PARENT/"protocol.json")
    p.update(status="initialized",adaptive_followup_to=str(PARENT),
        adaptive_reason="Initial 27 small frozen-Z-shape candidates did not meet joint fit/stability gates. Refine existing Z constants and allow 2/3/4-dimensional mixtures of 4/5 elementary E atoms.",
        declared_before_target_labels_read=True,
        cases=[dict(name=n,rank=r,tanh_atoms=t,z_additions=b) for n,r,t,b in CASES],
        source_model="Y=[(phi_Z A)^T (psi_E B)]^2; rank2/3/4, raw E bank constant+linear+2/3 learned tanh atoms",
        z_shape_refinement="All Z and E atom shapes and both mixing matrices jointly fitted to only this fold's GEF rows",
        source_optimizer="Two declared SVD-root starts; bounded exact/complex-step Jacobian least_squares, max600 per start",
        complexity="All fitted Z/E shape and mixing constants; includes factorization gauge redundancy",
        z_search_reused="Only same-fold charge dictionaries from parent; no full-fold dictionary used in held-energy folds")
    study.write(out/"protocol.json",p)
    code=out/"code";code.mkdir()
    for path in [Path(__file__),study.ROOT/"tools/run_compact_source_study.py",
                 study.ROOT/"pipeline/src/interpretability/compact_joint.py",
                 study.ROOT/"pipeline/src/interpretability/compact_source.py",
                 study.ROOT/"pipeline/tests/test_compact_joint.py"]:
        shutil.copy2(path,code/path.name)
    study.emit(dict(event="initialized_joint",candidates=len(CASES),folds=7,output=str(out)))


def source_fold(out,name):
    start=time.perf_counter()
    z,e,y=study.load_source(out)
    protocol=study.read(out/"protocol.json")
    assert study.sha(out/"source.csv")==protocol["source_sha256"]
    parent=PARENT/"source"/name
    fold=study.read(parent/"fold.json")
    held=None if name=="full" else int(name.replace("holdout",""))
    keep=np.ones(len(e),bool)
    if held is not None:keep[held]=False
    np.testing.assert_array_equal(e[keep],fold["train_energies"])
    folder=out/"source"/name;folder.mkdir(parents=True,exist_ok=True)
    study.write(folder/"fold.json",fold)
    snapshots=study.read(parent/"charge_search.json")["snapshots"]
    for model_name,rank,ntanh,budget in CASES:
        dest=folder/model_name
        if (dest/"fit_info.json").exists():
            info=study.read(dest/"fit_info.json")
        else:
            spec,info=fit_joint(snapshots[budget-1]["specs"],z,e[keep],y[keep],rank,ntanh)
            write_formula(dest,spec)
            geometry=formula_energy_geometry(spec,np.linspace(0,14,281),protocol["target_anchor_coordinates"])
            study.write(dest/"energy_geometry.json",geometry)
            info.update(candidate=model_name,fold=name,z_additions=budget,
                        geometry_energy_rank=geometry["dense_rank"],anchor_rank=geometry["anchor_rank"],
                        energy_invisible_directions=geometry["invisible_directions"],
                        amplification=geometry["max_identifiable_l2_gain"],oscillatory_groups=source_groups(spec))
            if held is not None:
                pred=numpy_predict(spec,grid(e[held:held+1],z))
                info["held_rmse"]=study.rmse(pred,y[held])
                study.write(dest/"held_prediction.json",dict(E=float(e[held]),Z=z.tolist(),prediction=pred.tolist()))
            study.write(dest/"fit_info.json",info)
        study.emit(dict(event="joint_source_fit",fold=name,candidate=model_name,
                         rmse=info["source_rmse"],held_rmse=info.get("held_rmse"),
                         constants=info["fitted_constants"],gain=info["amplification"],
                         success=info["success"],nfev=info["nfev"]))
    for filename in ["numeric_reference.json","numeric_reference_model.json"]:
        shutil.copy2(parent/filename,folder/filename)
    study.write(folder/"completion.json",dict(status="complete",candidates=len(CASES),seconds=time.perf_counter()-start))
    study.emit(dict(event="joint_fold_complete",fold=name,seconds=time.perf_counter()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["init","source","select","transfer"])
    parser.add_argument("--run-id",default="compact_joint_study_20261020_01")
    parser.add_argument("--split",default="all")
    args=parser.parse_args();torch.set_num_threads(1)
    out=BASE/args.run_id
    if args.phase=="init":initialize(out)
    elif args.phase=="source":
        names=["full"]+[f["name"] for f in study.read(out/"protocol.json")["source_folds"]]
        for name in names if args.split=="all" else [args.split]:source_fold(out,name)
    elif args.phase=="select":study.select(out)
    else:study.transfer(out)
