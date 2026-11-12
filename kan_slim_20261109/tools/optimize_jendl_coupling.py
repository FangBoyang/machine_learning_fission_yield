"""Ablate existing E connections of the newly released Z directions."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
import sys, copy, json, shutil
import optimize_jendl_basis_release as run
from optimize_jendl_basis_release import m, old, matrix, condition_columns, grid, digest
import numpy as np
import pandas as pd

OUT = run.OUT / "coupling"


def split_bank(spec, original, enlarged, z):
    """Separate retained source space and released complement in RMS Z units."""
    phi = matrix(spec["z"], (z-47)/24)
    result, sizes = [], []
    for base, extended in zip(original, enlarged):
        base, extended = np.asarray(base), np.asarray(extended)
        base = base @ condition_columns(phi @ base)
        f = phi @ base
        residual = extended - base @ np.linalg.lstsq(f, phi @ extended, rcond=1e-11)[0]
        remaining = extended.shape[1] - base.shape[1]
        if remaining:
            u, s, vt = np.linalg.svd(phi @ residual, full_matrices=False)
            assert s[remaining-1] > 1e-9 and (len(s)==remaining or s[remaining] < 1e-8)
            extra = residual @ vt[:remaining].T / s[:remaining] * np.sqrt(len(z))
            result.append(np.column_stack([base, extra]))
        else:
            result.append(base)
        sizes.append(base.shape[1])
        fnew = phi @ result[-1]
        np.testing.assert_allclose(fnew.T @ fnew / len(z), np.eye(fnew.shape[1]), atol=1e-9)
    return result, sizes


def solve(spec, banks, retained, mode, ze, y, dense, penalty=0., smooth=1e-6, penalty_scope="polynomial"):
    """Global linear least squares with absent connections represented by zeros."""
    model = dict(format="direct_grouped_target_v2", output="identity", source=copy.deepcopy(spec),
                 source_digest=digest(spec), z_banks=[b.tolist() for b in banks])
    mask = []
    for group, bank in enumerate(banks):
        for direction in range(bank.shape[1]):
            for energy in range(3):
                mask.append(group == 0 or direction < retained[group] or energy in {
                    "exp_only": (2,), "constant_exp": (0,2), "linear_exp": (1,2), "full": (0,1,2)}[mode])
    mask = np.asarray(mask)
    d, dc = m.design(model, ze)[:,mask], m.design(model, dense)[:,mask]
    transform = condition_columns(dc)
    assert transform.shape[0] == transform.shape[1]
    a, ac = d @ transform, dc @ transform
    ne, nz = len(np.unique(dense[:,1])), len(np.unique(dense[:,0]))
    factor = np.sqrt(smooth/((ne-2)*nz)) * (ne-1)**2
    left = [a / np.sqrt(len(y)), factor*np.diff(ac.reshape(ne,nz,-1),n=2,axis=0).reshape(-1,a.shape[1])]
    right = [y/np.sqrt(len(y)), np.zeros((ne-2)*nz)]
    if penalty:
        # Shrink the existing polynomial or complete E contribution in new
        # oscillatory directions. No extra output function is added.
        offset = banks[0].shape[1] * 3
        polynomial_rows = []
        for direction in range(retained[1], banks[1].shape[1]):
            for energy in np.linspace(0,14,57):
                row = np.zeros(len(mask))
                if penalty_scope == "polynomial":
                    row[offset+3*direction:offset+3*direction+2] = [1.,energy/14]
                elif penalty_scope == "all":
                    shape=spec["energy_by_group"][1]
                    row[offset+3*direction:offset+3*direction+3] = old.energy(shape["family"],np.array([energy]),np.array(shape["parameters"]))[0]
                else:raise ValueError(penalty_scope)
                polynomial_rows.append(row)
        if polynomial_rows:
            regularizer = np.asarray(polynomial_rows)[:,mask] @ transform
            left.append(np.sqrt(penalty/57) * regularizer)
            right.append(np.zeros(len(regularizer)))
    left, right = np.vstack(left), np.concatenate(right)
    free = np.linalg.lstsq(left,right,rcond=1e-11)[0]
    weights = np.zeros(len(mask)); weights[mask] = transform @ free
    model.update(weights=weights.tolist(), connection_mask=mask.tolist(),
        connection_mode=mode, retained_directions=retained, polynomial_penalty=penalty,
        penalty_scope=penalty_scope)
    singular = np.linalg.svd(a,compute_uv=False)
    rank = int(np.sum(singular>singular[0]*1e-10))
    assert rank == int(mask.sum())
    stationarity = float(np.max(np.abs(left.T @ (left @ free-right))))
    assert stationarity < 1e-8
    return model, dict(success=True, nominal_weights=int(mask.sum()), target_rank=rank,
        stored_weight_slots=len(mask), fixed_zero_connections=int((~mask).sum()), invisible=0,
        mode=mode, polynomial_penalty=penalty, penalty_scope=penalty_scope, smooth=smooth, positive=False, anchor_totals=False,
        solver="Global linear least squares with selected E connections absent",
        kkt_stationarity_max=stationarity, objective=float(np.sum((left @ free-right)**2)))


def main():
    OUT.mkdir(exist_ok=False)
    protocol = run.read(run.OUT/"protocol.json")
    base = run.read(run.PREVIOUS/"bank_followup/source3_constant_5_3_p0_t0/model.json")
    spec = base["source"]
    t = pd.read_csv(run.OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze,y,z = t[["Z","E"]].to_numpy(),t.Yield.to_numpy(),np.sort(t.Z.unique())
    dense = grid(np.linspace(0,14,29),z)
    old_selection=run.read(run.OUT/"selection.json")
    run.write(OUT/"protocol.json",dict(
        reason="Control Z-E combinatorial capacity without adding any function or changing source shapes",
        input_scan_models=417, modes=["exp_only","constant_exp","linear_exp"],
        effect="Only newly released oscillatory Z directions lose selected E connections; retained source directions keep all three E functions",
        retained_source_Z_span=True, no_new_decay_rate=True, no_hard_14MeV_cutoff=True,
        screening=protocol["screening"], maximum_osc_rms14=1.25*protocol["pilot_metrics"]["osc_rms14"],
        selection="Across the earlier complete-connection candidates and these ablations, choose the smallest number of weights within5percent of best screened RMSE; then lowest RMSE at that weight count.",
        prior_complete_connection_results_known=True, target_training_only=True))
    rows=[]
    inputs=pd.read_csv(run.OUT/"comparison.csv")
    for number, parent in inputs.iterrows():
        if parent["nominal_weights"]>42 or parent["osc_directions"]<=3:continue
        old_model=run.read(run.OUT/"models"/parent["case"]/"model.json")
        banks, retained=split_bank(spec,base["z_banks"],old_model["z_banks"],z)
        for mode in ["exp_only","constant_exp","linear_exp"]:
            case=parent["case"]+"__"+mode
            model,info=solve(spec,banks,retained,mode,ze,y,dense)
            info.update(case=case,parent=parent["case"],released_atom_blocks=run.read(run.OUT/"models"/parent["case"]/"fit_info.json")["released_atom_blocks"],
                        **run.metrics(model,ze,y,z))
            info["screen_pass"]=bool(info["min_yield"]>=protocol["baseline_metrics"]["min_yield"]-1e-8
                and info["osc_positive_variation"]<=1e-7
                and info["osc_rms14"]<=1.25*protocol["pilot_metrics"]["osc_rms14"]
                and max(abs(info["total_min"]-200),abs(info["total_max"]-200))<=1e-3)
            run.write(OUT/"models"/case/"model.json",model)
            run.write(OUT/"models"/case/"fit_info.json",info)
            rows.append(info)
        if number%100==0:
            eligible=[r for r in rows if r["screen_pass"]]
            print(json.dumps(dict(inputs_processed=int(number),fits=len(rows),screened=len(eligible),
                best=min(eligible,key=lambda r:r["rmse"]) if eligible else None)),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"comparison.csv",index=False)
    combined=[]
    for folder in [run.OUT, OUT]:
        for info in (folder/"models").glob("*/fit_info.json"):
            r=run.read(info);r["model_path"]=str(info.with_name("model.json").relative_to(run.OUT))
            r["screen_pass"]=bool(r["screen_pass"] and r["osc_rms14"]<=1.25*protocol["pilot_metrics"]["osc_rms14"])
            combined.append(r)
    eligible=[r for r in combined if r["screen_pass"] and r["nominal_weights"]<=42]
    best=min(eligible,key=lambda r:r["rmse"])
    choice=min([r for r in eligible if r["rmse"]<=1.05*best["rmse"]],key=lambda r:(r["nominal_weights"],r["rmse"]))
    pareto=[min([r for r in eligible if r["nominal_weights"]==n],key=lambda r:r["rmse"])
            for n in sorted(set(r["nominal_weights"] for r in eligible))]
    run.write(OUT/"selection.json",dict(choice=choice,best_screened=best,best_by_weight_count=pareto,
        complete_connection_choice=old_selection["working_candidate"],target_training_only=True))
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    for path,value in protocol["tracked_sha256"].items():assert run.sha(run.ROOT/path)==value
    print(json.dumps(dict(status="complete",models=len(rows),choice=choice,best_screened=best)),flush=True)


if __name__=="__main__":main()
