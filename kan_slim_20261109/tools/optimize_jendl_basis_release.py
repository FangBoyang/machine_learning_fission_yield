"""Release existing complete Z blocks while preserving the learned E functions.

This is target-training model selection, not a held-out accuracy experiment.
All historical artifacts remain read-only.  No Z/E shape is retrained.
"""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
import sys, json, hashlib, itertools, shutil
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline/src"))
import numpy as np
import pandas as pd
from interpretability import direct_grouped_refinement as m
from interpretability import direct_grouped_selection as old
from interpretability.product_symbolic import matrix
from interpretability.separable_exploration import condition_columns
from interpretability.grouped_product_transfer import grid
from interpretability.frozen_product_transfer import digest

PREVIOUS = ROOT / "pipeline/output/interpretability/direct_grouped_refinement_20261025_01"
DIAGNOSIS = ROOT / "pipeline/output/interpretability/jendl_capacity_diagnosis_20261025_01"
OUT = ROOT / "pipeline/output/interpretability/jendl_basis_release_20261025_01"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def energy_coefficients(model, z):
    """Return per-Z coefficients of [1, E/14, exp(-k E)] for both groups."""
    source = model["source"]
    assert source["energy_by_group"][0] == source["energy_by_group"][1]
    assert source["energy_by_group"][0]["family"] == "linear_exp"
    phi = matrix(source["z"], (np.asarray(z) - 47) / 24)
    result, offset = [], 0
    for bank in model["z_banks"]:
        bank = np.asarray(bank)
        count = 3 * bank.shape[1]
        weights = np.asarray(model["weights"])[offset:offset + count].reshape(-1, 3)
        result.append(phi @ bank @ weights)
        offset += count
    assert offset == len(model["weights"])
    return result


def extrema(coefficients, rate):
    """Exact stationary-point formula on 0<=E<=14 for each fixed integer Z."""
    coefficients = np.atleast_2d(coefficients)
    a, b, c = coefficients.T
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = b / (14 * rate * c)
        stationary = -np.log(ratio) / rate
    valid = (ratio > 0) & (stationary > 0) & (stationary < 14)
    energies = np.column_stack([np.zeros(len(a)), np.full(len(a), 14.), np.where(valid, stationary, 0.)])
    values = a[:, None] + b[:, None] * energies / 14 + c[:, None] * np.exp(-rate * energies)
    low, high = np.argmin(values, axis=1), np.argmax(values, axis=1)
    ix = np.arange(len(a))
    return values[ix, low], energies[ix, low], values[ix, high], energies[ix, high]


def metrics(model, ze, y, z, energies=None):
    energies = np.linspace(0, 14, 561) if energies is None else energies
    parts = energy_coefficients(model, z)
    shape = model["source"]["energy_by_group"][0]
    rate = float(np.exp(shape["parameters"][0]) / 14)
    g = old.energy(shape["family"], energies, np.array(shape["parameters"]))
    osc = g @ parts[1].T
    rms = np.sqrt(np.mean(osc ** 2, axis=1))
    low, low_e, _, _ = extrema(sum(parts), rate)
    total_low, total_low_e, total_high, total_high_e = extrema(sum(parts).sum(0), rate)
    prediction = m.target_predict(model, ze)
    minimum = int(np.argmin(low))
    return dict(rmse=float(np.sqrt(np.mean((prediction - y) ** 2))),
        per_energy_rmse=np.sqrt(np.mean((prediction - y).reshape(3, -1) ** 2, axis=1)).tolist(),
        max_anchor_absolute_error=float(np.max(np.abs(prediction-y))),
        min_yield=float(low[minimum]), min_yield_z=int(z[minimum]), min_yield_e=float(low_e[minimum]),
        total_min=float(total_low[0]), total_max=float(total_high[0]),
        total_min_e=float(total_low_e[0]), total_max_e=float(total_high_e[0]),
        osc_rms0=float(rms[0]), osc_rms14=float(rms[-1]),
        osc_positive_variation=float(np.maximum(np.diff(rms), 0).sum()),
        rest_directions=len(model["z_banks"][0][0]), osc_directions=len(model["z_banks"][1][0]))


def main():
    OUT.mkdir(exist_ok=False)
    base_path = PREVIOUS / "bank_followup/source3_constant_5_3_p0_t0/model.json"
    pilot_path = DIAGNOSIS / "models/add_atom06/model.json"
    base, pilot = read(base_path), read(pilot_path)
    spec = base["source"]
    banks = [np.array(b) for b in base["z_banks"]]
    t = pd.read_csv(PREVIOUS / "target.csv", float_precision="round_trip").sort_values(["E", "Z"])
    ze, y = t[["Z", "E"]].to_numpy(), t.Yield.to_numpy()
    z = np.sort(t.Z.unique())
    dense = grid(np.linspace(0, 14, 29), z)
    phi = matrix(spec["z"], (z - 47) / 24)
    eye = np.eye(phi.shape[1])
    base_metrics, pilot_metrics = metrics(base, ze, y, z), metrics(pilot, ze, y, z)
    tracked = {str(p.relative_to(ROOT)): sha(p) for p in [base_path, pilot_path,
        PREVIOUS / "target.csv", PREVIOUS / "source.csv", PREVIOUS / "report/recommendation.json"]}
    write(OUT / "protocol.json", dict(
        purpose="Progressive uncompression of the existing Z dictionary, retaining accepted E functions",
        target_points=147, all_target_labels_train=True, independent_target_test=False,
        intermediate_target_truth=False, source_z_e_shapes_frozen=True,
        shared_energy_functions=["1", "E/14", "exp(-0.9967608128274376*E)"],
        no_new_functions=True, no_output_square=True, no_clipping_or_normalization=True,
        scan_complete_atom_blocks=4, maximum_target_weights=42, smoothing=1e-6,
        screening=dict(minimum_at_least=base_metrics["min_yield"]-1e-8,
            oscillatory_rms_positive_variation_at_most=1e-7, total_absolute_error_at_most=1e-3,
            integer_Z_domain=[23,71], energy_domain=[0,14], screening_energy_samples=561),
        selection_rule="Among screened candidates improving the 30-weight pilot, select the smallest number of target weights within 5 percent of the best screened RMSE; then lowest RMSE at that weight count. If none improve, retain pilot.",
        selection_is_target_training_and_shape_diagnostics=True, prior_results_known=True,
        continuous_minimum_method="Endpoints and analytic stationary E for a+b*E/14+c*exp(-kE)",
        tracked_sha256=tracked, baseline_metrics=base_metrics, pilot_metrics=pilot_metrics))
    shutil.copy2(PREVIOUS / "target.csv", OUT / "target.csv")
    rows, mappings, seen = [], [], {}
    blocks, offset = {}, 0
    for i, atom in enumerate(spec["z"]):
        blocks[i] = list(range(offset, offset + len(atom["trees"])))
        offset += len(atom["trees"])

    def fit(name, bank, atoms):
        model, info = m.fit_target(spec, bank, ze, y, dense, smooth=1e-6)
        assert model["source"] == spec and digest(spec) == model["source_digest"]
        assert info["invisible"] == 0 and info["nominal_weights"] == info["target_rank"]
        assert info["success"] and info["kkt_stationarity_max"] < 1e-8
        info.update(case=name, released_atom_blocks=list(atoms), **metrics(model, ze, y, z))
        info["screen_pass"] = bool(info["min_yield"] >= base_metrics["min_yield"]-1e-8
            and info["osc_positive_variation"] <= 1e-7
            and max(abs(info["total_min"]-200), abs(info["total_max"]-200)) <= 1e-3)
        write(OUT / "models" / name / "model.json", model)
        write(OUT / "models" / name / "fit_info.json", info)
        rows.append(info)
        return info

    for count in range(5):
        for atoms in itertools.combinations(range(1, len(spec["z"])), count):
            bank = [b.copy() for b in banks]
            for group in range(2):
                columns = [c for a in atoms if int(a in spec["oscillatory_terms"]) == group for c in blocks[a]]
                if columns:
                    bank[group] = np.column_stack([bank[group], eye[:, columns]])
                bank[group] = bank[group] @ condition_columns(phi @ bank[group])
            weights = 3 * sum(b.shape[1] for b in bank)
            if weights > 42:
                mappings.append(dict(atoms=list(atoms), status="over_weight_cap", weights=weights))
                continue
            # Equivalent spans can occur once a group reaches its full rank.
            projectors = []
            for b in bank:
                f = phi @ b
                projectors.append(f @ np.linalg.pinv(f, rcond=1e-10))
            signature = hashlib.sha256(np.round(projectors, 8).tobytes()).hexdigest()
            name = "release_" + ("_".join(f"{i:02}" for i in atoms) or "none")
            if signature in seen:
                mappings.append(dict(atoms=list(atoms), status="equivalent_span", equivalent_to=seen[signature], weights=weights))
                continue
            seen[signature] = name
            info = fit(name, bank, atoms)
            mappings.append(dict(atoms=list(atoms), status="fit", case=name, weights=weights))
        eligible = [r for r in rows if r["screen_pass"]]
        print(json.dumps(dict(block_count=count, fitted=len(rows), screened=len(eligible),
            best_screened=min(eligible, key=lambda r:r["rmse"]) if eligible else None)), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
        write(OUT / "combination_mapping.json", mappings)

    fit("all_full_66", [eye[:, i] for i in old.groups(spec)], list(range(1,len(spec["z"]))))
    eligible = [r for r in rows if r["screen_pass"] and r["nominal_weights"] <= 42
                and r["rmse"] < pilot_metrics["rmse"]]
    if eligible:
        best = min(eligible, key=lambda r:r["rmse"])
        near = [r for r in eligible if r["rmse"] <= 1.05 * best["rmse"]]
        choice = min(near, key=lambda r:(r["nominal_weights"],r["rmse"]))
    else:
        best = choice = next(r for r in rows if r["case"] == "release_06")
    by_size = []
    for weights in sorted(set(r["nominal_weights"] for r in rows)):
        subset = [r for r in rows if r["nominal_weights"] == weights and r["screen_pass"]]
        if subset: by_size.append(min(subset,key=lambda r:r["rmse"]))
    write(OUT / "selection.json", dict(working_candidate=choice, best_screened=best,
        screened_best_by_weight_count=by_size, old24_metrics=base_metrics, old30_metrics=pilot_metrics,
        source_unchanged=True, all147_training=True, no_intermediate_truth=True,
        note="Prespecified rule for this scan, informed by earlier target diagnostics; not independent validation."))
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
    for path, value in tracked.items():
        assert sha(ROOT / path) == value
    shutil.copy2(Path(__file__), OUT / Path(__file__).name)
    write(OUT / "scan_validation.json", dict(models=len(rows), full_rank=True,
        source_frozen=True, historical_hashes_unchanged=True, complete=True))
    print(json.dumps(dict(status="complete", output=str(OUT), models=len(rows), choice=choice,
        best_screened=best)), flush=True)


if __name__ == "__main__":
    main()
