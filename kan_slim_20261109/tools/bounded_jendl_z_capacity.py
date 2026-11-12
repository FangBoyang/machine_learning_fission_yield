"""Compare added Z capacity while capping tails at the prior model's minimum.

Translation by the already-present constant direction is an exact way to reuse
the nonnegative QP. The shift is absorbed into existing weights, not appended to
the exported formula. The new model remains the same direct additive formula.
"""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:os.environ[key]="1"
import json,shutil
import expand_jendl_z_capacity as run
from expand_jendl_z_capacity import m,grid,prior,np,pd,matrix


def fit_floor(source,banks,ze,y,dense,z,floor):
    fitted,info=m.fit_target(source,banks,ze,y-floor,dense,smooth=1e-6,
                            positive=True,anchor_totals=True,constraint_steps=24)
    phi=matrix(source["z"],(z-47)/24)
    constant=np.linalg.lstsq(phi@banks[0],np.ones(len(z)),rcond=1e-11)[0]
    assert np.max(np.abs(phi@banks[0]@constant-1))<1e-10
    weights=np.array(fitted["weights"])
    weights[:3*banks[0].shape[1]:3]+=floor*constant
    fitted["weights"]=weights.tolist()
    fitted["training_minimum_yield_bound"]=floor
    info.update(positive=False,minimum_yield_bound=floor,
        solver="Convex quadratic fit with a lower bound on the existing total yield; constant-direction translation absorbed into weights",
        constraint_minimum=info["constraint_minimum"]+floor,
        continuous_minimum_search=info["continuous_minimum_search"]+floor)
    for step in info["constraint_trace"]:step["minimum"]+=floor
    return fitted,info


def main():
    out=run.OUT/"bounded";out.mkdir(exist_ok=False)
    selected=run.read(run.OUT/"scan_selection.json")
    protocol=run.read(run.OUT/"protocol.json")
    floor=protocol["baseline_metrics"]["min_yield"]
    run.write(out/"protocol.json",dict(parents=selected["positive_followup_cases"],
        minimum_yield_bound=floor,bound_source="Exact continuous-E minimum of the previous36weight model",
        source_shapes_frozen=True,no_new_function=True,all147_training=True,
        no_special_Z52_loss_or_sign_constraint=True,no_monotonic_constraint=True,
        rationale="Control tail deterioration without requiring strict nonnegativity. This is an explicit added training constraint, not an output correction.",
        numerical_tolerance=2e-9))
    t,ze,y,z=run.data();dense=grid(np.linspace(0,14,29),z)
    rows=[]
    for case in selected["positive_followup_cases"]:
        original=run.read(run.OUT/"models"/case/"model.json")
        model,info=fit_floor(original["source"],[np.array(b) for b in original["z_banks"]],ze,y,dense,z,floor)
        info.update(case=case,parent=f"models/{case}",**run.metrics(model,t,ze,y,z))
        info["bound_pass"]=bool(info["success"] and info["min_yield"]>=floor-2e-9 and info["kkt_stationarity_max"]<2e-6)
        run.write(out/"models"/case/"model.json",model);run.write(out/"models"/case/"fit_info.json",info)
        rows.append(info);pd.DataFrame(rows).to_csv(out/"comparison.csv",index=False)
        print(json.dumps(dict(case=case,weights=info["nominal_weights"],rmse=info["rmse"],
            minY=info["min_yield"],pass_bound=info["bound_pass"],
            Z52=info["z52_predictions"],delta52=info["z52_low_energy_delta"],
            oddUp=info["osc_positive_variation"],odd14=info["osc_rms14"])),flush=True)
    run.write(out/"completion.json",dict(models=len(rows),passing=sum(r["bound_pass"] for r in rows),minimum_yield_bound=floor))
    for path,value in protocol["tracked_sha256"].items():assert prior.sha(prior.ROOT/path)==value
    shutil.copy2(Path(__file__),out/Path(__file__).name)


if __name__=="__main__":main()
