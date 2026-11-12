"""Nonnegative comparisons for the larger, otherwise unchanged Z spaces."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:os.environ[key]="1"
import json,shutil
import expand_jendl_z_capacity as run
from expand_jendl_z_capacity import m,grid,prior,np,pd


def main():
    out=run.OUT/"positive";out.mkdir(exist_ok=False)
    selected=run.read(run.OUT/"scan_selection.json")
    t,ze,y,z=run.data();dense=grid(np.linspace(0,14,29),z)
    run.write(out/"protocol.json",dict(parents=selected["positive_followup_cases"],
        initial_constraint_budget=24,positivity_tolerance=2e-9,
        method="Convex quadratic fit of existing weights; adaptive exact-E minima for the common linear-exp family",
        constraints=["Total signed yield >=0 on adaptive integer-Z, continuous-E checks","Sums at the three observed energies equal target sums"],
        no_new_function=True,source_shapes_frozen=True,Z52_has_no_extra_weight_or_sign_constraint=True,
        primary_selection="Compare all energies and Z52. Report point-best by size and smallest model within5percent of the best total RMSE. Separately identify models with naturally positive Z52 low-energy change and Z52 maximum anchor error <=0.3. Selection uses target training labels.",
        no_hard_monotonicity_filter=True,odd_rebound_to_be_reported=True))
    rows=[]
    for case in selected["positive_followup_cases"]:
        parent=run.read(run.OUT/"models"/case/"model.json")
        model,info=m.fit_target(parent["source"],[np.array(b) for b in parent["z_banks"]],
            ze,y,dense,smooth=1e-6,positive=True,anchor_totals=True,constraint_steps=24)
        info.update(case=case,parent=f"models/{case}",**run.metrics(model,t,ze,y,z))
        info["numerical_positive_pass"]=bool(info["success"] and info["min_yield"]>=-2e-9 and info["kkt_stationarity_max"]<2e-6)
        run.write(out/"models"/case/"model.json",model);run.write(out/"models"/case/"fit_info.json",info)
        rows.append(info)
        pd.DataFrame(rows).to_csv(out/"comparison.csv",index=False)
        print(json.dumps(dict(case=case,weights=info["nominal_weights"],rmse=info["rmse"],
            minY=info["min_yield"],success=info["success"],KKT=info["kkt_stationarity_max"],
            Z52=info["z52_predictions"],delta52=info["z52_low_energy_delta"],
            oddUp=info["osc_positive_variation"],odd14=info["osc_rms14"])),flush=True)
    eligible=[r for r in rows if r["numerical_positive_pass"]]
    point=min(eligible,key=lambda r:r["rmse"])
    compact=min([r for r in eligible if r["rmse"]<=1.05*point["rmse"]],key=lambda r:(r["nominal_weights"],r["rmse"]))
    z52=[r for r in eligible if r["z52_low_energy_delta"]>0 and r["z52_max_anchor_error"]<=.3]
    z52_best=min(z52,key=lambda r:r["rmse"]) if z52 else None
    run.write(out/"selection.json",dict(point_best=point,compact_within5percent=compact,
        z52_best=z52_best,models=len(rows),passing=len(eligible),
        note="Post-source target-training selection; no independent intermediate data. Constraints and odd-RMS rebound are explicit."))
    for path,value in run.read(run.OUT/"protocol.json")["tracked_sha256"].items():assert prior.sha(prior.ROOT/path)==value
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    print(json.dumps(dict(status="complete",models=len(rows),point_best=point,compact=compact,z52_best=z52_best)),flush=True)


if __name__=="__main__":main()
