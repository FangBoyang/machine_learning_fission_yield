"""Final bounded source comparison: moderately sized Z and geometry penalty."""
from pathlib import Path
import argparse
import shutil
import time
import run_compact_source_study as study
from interpretability.compact_joint import fit_joint
from interpretability.compact_source import discover_charge,source_groups
from interpretability.product_symbolic import numpy_predict,write_formula
from interpretability.source_complexity import formula_energy_geometry
from interpretability.grouped_product_transfer import grid
import numpy as np
import torch

PARENT=study.BASE/"compact_source_study_20261020_01"
CASES=[("r3_e5_z12_s0",0.),("r3_e5_z12_s1e-05",1e-5)]
study.candidates=lambda:[(name,None,12) for name,weight in CASES]

def initialize(out):
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(PARENT/"source.csv",out/"source.csv")
    p=study.read(study.BASE/"compact_joint_study_20261020_01/protocol.json")
    p.update(status="initialized",adaptive_followup_to="compact_joint_study_20261020_01",
        adaptive_reason="Joint small banks remained inaccurate/ill-conditioned; compare a moderate Z budget with and without a basis-invariant sampling sensitivity penalty.",
        declared_before_target_labels_read=True,
        cases=[dict(name=n,rank=3,tanh_atoms=3,z_additions=12,source_stability=w) for n,w in CASES],
        z_addition_budgets=[12],z_search_reused=False,
        source_optimizer="Two declared SVD-root starts; bounded exact/complex-step Jacobian least_squares, max900 per start",
        source_stability="lambda*mean(K(E)^2), K=g(E) inverse(g(anchor_E)); 29 dense energies, 3 known target energy coordinates, zero target yields",
        source_stability_is_explicit_numerical_prior=True,
        target_labels_used_for_source=0)
    p["selection"]["transfer_representatives"]="Both predeclared stability weights; source choice frozen before target labels"
    study.write(out/"protocol.json",p)
    code=out/"code";code.mkdir()
    for path in [Path(__file__),study.ROOT/"tools/run_compact_source_study.py",
                 study.ROOT/"pipeline/src/interpretability/compact_joint.py",
                 study.ROOT/"pipeline/src/interpretability/compact_source.py",
                 study.ROOT/"pipeline/tests/test_compact_joint.py"]:
        shutil.copy2(path,code/path.name)
    study.emit(dict(event="initialized_stable",candidates=2,folds=7))

def source_fold(out,name):
    start=time.perf_counter()
    z,e,y=study.load_source(out);p=study.read(out/"protocol.json")
    folder=out/"source"/name;folder.mkdir(parents=True,exist_ok=True)
    held=None if name=="full" else int(name.replace("holdout",""))
    keep=np.ones(len(e),bool)
    if held is not None:keep[held]=False
    study.write(folder/"fold.json",dict(name=name,train_energies=e[keep].tolist(),
        held_energy=None if held is None else float(e[held]),all_discovery_and_calibration_use_only_train_rows=True))
    if (folder/"charge_search.json").exists():
        snapshots=study.read(folder/"charge_search.json")["snapshots"]
    else:
        snapshots,records=discover_charge(z,y[keep],12,
            progress=lambda row:study.emit(dict(event="stable_z_search",fold=name,**row)))
        study.write(folder/"charge_search.json",dict(snapshots=snapshots,candidates=records))
    for model_name,weight in CASES:
        dest=folder/model_name
        if (dest/"fit_info.json").exists():info=study.read(dest/"fit_info.json")
        else:
            spec,info=fit_joint(snapshots[11]["specs"],z,e[keep],y[keep],3,3,900,weight,p["target_anchor_coordinates"])
            write_formula(dest,spec)
            geom=formula_energy_geometry(spec,np.linspace(0,14,281),p["target_anchor_coordinates"])
            study.write(dest/"energy_geometry.json",geom)
            info.update(candidate=model_name,fold=name,z_additions=12,
                geometry_energy_rank=geom["dense_rank"],anchor_rank=geom["anchor_rank"],
                energy_invisible_directions=geom["invisible_directions"],
                amplification=geom["max_identifiable_l2_gain"],oscillatory_groups=source_groups(spec))
            if held is not None:
                pred=numpy_predict(spec,grid(e[held:held+1],z))
                info["held_rmse"]=study.rmse(pred,y[held])
                study.write(dest/"held_prediction.json",dict(E=float(e[held]),Z=z.tolist(),prediction=pred.tolist()))
            study.write(dest/"fit_info.json",info)
        study.emit(dict(event="stable_source_fit",fold=name,candidate=model_name,
            rmse=info["source_rmse"],held_rmse=info.get("held_rmse"),constants=info["fitted_constants"],
            gain=info["amplification"],success=info["success"],nfev=info["nfev"]))
    for filename in ["numeric_reference.json","numeric_reference_model.json"]:
        shutil.copy2(PARENT/"source"/name/filename,folder/filename)
    study.write(folder/"completion.json",dict(status="complete",candidates=2,seconds=time.perf_counter()-start))
    study.emit(dict(event="stable_fold_complete",fold=name,seconds=time.perf_counter()-start))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["init","source","select","transfer"])
    parser.add_argument("--run-id",default="compact_stable_study_20261020_01")
    parser.add_argument("--split",default="all")
    args=parser.parse_args();torch.set_num_threads(1)
    out=study.BASE/args.run_id
    if args.phase=="init":initialize(out)
    elif args.phase=="source":
        names=["full"]+[f["name"] for f in study.read(out/"protocol.json")["source_folds"]]
        for name in names if args.split=="all" else [args.split]:source_fold(out,name)
    elif args.phase=="select":
        study.select(out)
        selected=study.read(out/"selection.json")
        selected["transfer_representatives"]=[name for name,w in CASES]
        study.write(out/"selection.json",selected)
    else:study.transfer(out)
