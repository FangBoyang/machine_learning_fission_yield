"""Expand the accepted Z span to the full existing dictionary; no new shapes."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:os.environ[key]="1"
import itertools, json, shutil
import optimize_jendl_basis_release as prior
from optimize_jendl_basis_release import m,old,matrix,condition_columns,grid,digest
import numpy as np
import pandas as pd

OUT=prior.ROOT/"pipeline/output/interpretability/jendl_z_capacity_20261025_01"


def read(p):return prior.read(p)
def write(p,value):return prior.write(p,value)


def data():
    t=pd.read_csv(prior.OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    return t,t[["Z","E"]].to_numpy(),t.Yield.to_numpy(),np.sort(t.Z.unique())


def metrics(model,t,ze,y,z):
    result=prior.metrics(model,ze,y,z)
    points=t[t.Z==52]
    p=m.target_predict(model,points[["Z","E"]].to_numpy())
    result.update(z52_predictions=p.tolist(),z52_reference=points.Yield.tolist(),
        z52_low_energy_delta=float(p[1]-p[0]),
        z52_max_anchor_error=float(np.max(np.abs(p-points.Yield.to_numpy()))))
    en=np.linspace(0,14,1401)
    parts=prior.energy_coefficients(model,z)
    shape=model["source"]["energy_by_group"][0]
    osc=old.energy(shape["family"],en,np.array(shape["parameters"]))@parts[1].T
    for name,lo,hi in [("left",34,42),("right",51,59)]:
        q=np.sqrt(np.mean(osc[:,(z>=lo)&(z<=hi)]**2,axis=1))
        result[name+"_odd_rms_positive_variation"]=float(np.maximum(np.diff(q),0).sum())
    return result


def bank_options(source,base,z,group):
    phi=matrix(source["z"],(z-47)/24);indices=old.groups(source)[group]
    identity=np.eye(phi.shape[1]);blocks={};offset=0
    for i,a in enumerate(source["z"]):
        columns=list(range(offset,offset+len(a["trees"])));offset+=len(columns)
        if i not in [0,1,6] and int(i in source["oscillatory_terms"])==group:blocks[i]=columns
    unique=[];mapping=[]
    for count in range(len(blocks)+1):
        for atoms in itertools.combinations(blocks,count):
            columns=[c for a in atoms for c in blocks[a]]
            bank=np.column_stack([base,identity[:,columns]]) if columns else base.copy()
            bank=bank@condition_columns(phi@bank)
            if bank.shape[1]==len(indices):
                bank=identity[:,indices];bank=bank@condition_columns(phi@bank)
            f=phi@bank;projector=f@np.linalg.pinv(f,rcond=1e-10)
            equivalent=next((i for i,o in enumerate(unique) if o["bank"].shape[1]==bank.shape[1]
                and np.allclose(o["projector"],projector,atol=1e-9,rtol=0)),None)
            if equivalent is None:
                equivalent=len(unique);unique.append(dict(bank=bank,projector=projector,atoms=list(atoms)))
            mapping.append(dict(atoms=list(atoms),unique=equivalent,directions=bank.shape[1]))
    return unique,mapping


def main():
    OUT.mkdir(exist_ok=False)
    baseline_path=prior.OUT/"models/release_01_06/model.json"
    source_model=read(baseline_path);source=source_model["source"]
    t,ze,y,z=data();dense=grid(np.linspace(0,14,29),z)
    tracked={str(p.relative_to(prior.ROOT)):prior.sha(p) for p in [baseline_path,
        prior.OUT/"report/recommendation.json",prior.OUT/"target.csv",
        prior.OUT/"followup/models/positive_total_budget20/model.json"]}
    write(OUT/"protocol.json",dict(
        task="User requests more Z freedom after inspecting Z52 energy evolution",
        baseline="36 weights;7rest+5osc Z directions",source_Z_scalar_functions=22,
        maximum_target_weights=66,source_Z_shapes_and_E_frozen=True,
        E_functions=["1","E/14","exp(-0.9967608128274376*E)"],
        all147_target_points_train=True,independent_test=False,
        no_special_Z52_weight_or_sign_constraint=True,no_new_function_or_output_transform=True,
        method="Enumerate all distinct spans obtained by releasing the remaining complete original atom blocks around the36weight model. Global linear least squares, same1e-6curvature. For each weight count retain point-best and minimum-tail-loss alternatives for optional nonnegative fits.",
        selection="Exploratory accuracy/capacity and energy-shape comparison. Do not discard every model with nonzero odd-RMS rebound; report global and regional amplitudes explicitly. No claim of preserved monotonicity or independent physics validation.",
        positive_comparison="Same existing weights, total yield inequalities and three observed anchor-total equalities; numerical tolerance2e-9, adaptive budget24",
        baseline_metrics=metrics(source_model,t,ze,y,z),tracked_sha256=tracked))
    shutil.copy2(prior.OUT/"target.csv",OUT/"target.csv")
    options=[]
    for group in range(2):
        bank,mapping=bank_options(source,np.array(source_model["z_banks"][group]),z,group)
        options.append(bank);write(OUT/f"group{group}_subsets.json",mapping)
    print(json.dumps(dict(group_options=[len(o) for o in options],fits=len(options[0])*len(options[1]))),flush=True)
    rows=[]
    for i,rest in enumerate(options[0]):
        for j,osc in enumerate(options[1]):
            name=f"rest{i:03}_osc{j:02}"
            model,info=m.fit_target(source,[rest["bank"],osc["bank"]],ze,y,dense,smooth=1e-6)
            assert info["nominal_weights"]==info["target_rank"] and info["invisible"]==0
            assert info["success"] and info["kkt_stationarity_max"]<1e-8
            assert model["source_digest"]==digest(source) and model["source"]==source
            info.update(case=name,extra_rest_atoms=rest["atoms"],extra_osc_atoms=osc["atoms"],
                        **metrics(model,t,ze,y,z))
            write(OUT/"models"/name/"model.json",model);write(OUT/"models"/name/"fit_info.json",info)
            rows.append(info)
        if (i+1)%10==0:print(json.dumps(dict(rest_spaces_done=i+1,models=len(rows),best_rmse=min(r["rmse"] for r in rows))),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"comparison.csv",index=False)
    frontier=[];positive_cases=set()
    base=read(OUT/"protocol.json")["baseline_metrics"]
    for count in sorted(set(r["nominal_weights"] for r in rows)):
        subset=[r for r in rows if r["nominal_weights"]==count]
        point=min(subset,key=lambda r:r["rmse"])
        near=[r for r in subset if r["rmse"]<=1.10*point["rmse"]]
        tail=min(near,key=lambda r:(-r["min_yield"],r["rmse"]))
        prior_shape=[r for r in subset if r["min_yield"]>=base["min_yield"]-1e-8
                     and r["osc_positive_variation"]<=1e-7 and r["osc_rms14"]<=1.25*base["osc_rms14"]]
        stable=min(prior_shape,key=lambda r:r["rmse"]) if prior_shape else None
        frontier.append(dict(weights=count,point_best=point,tail_alternative=tail,old_shape_guard_best=stable))
        positive_cases.update([point["case"],tail["case"]])
        if stable:positive_cases.add(stable["case"])
    write(OUT/"scan_selection.json",dict(frontier=frontier,positive_followup_cases=sorted(positive_cases),
        fits=len(rows),unique_group_spaces=[len(o) for o in options],best_point=min(rows,key=lambda r:r["rmse"])))
    for path,value in tracked.items():assert prior.sha(prior.ROOT/path)==value
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    print(json.dumps(dict(status="scan_complete",models=len(rows),positive_followups=len(positive_cases),
        frontier=[dict(weights=r["weights"],rmse=r["point_best"]["rmse"],delta52=r["point_best"]["z52_low_energy_delta"],
                       stable_rmse=r["old_shape_guard_best"]["rmse"] if r["old_shape_guard_best"] else None) for r in frontier])),flush=True)


if __name__=="__main__":main()
