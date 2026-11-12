"""Observed-support diagnostics for fission-yield prediction tables.

No missing nucleus is filled with zero, no source is pooled with another source,
and no summed yield is asserted to represent a complete fission distribution.
These are output diagnostics; in particular, shell bands are descriptive regions
and cannot establish a shell mechanism in a network.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


MODEL_KEYS = ["model_id", "stage", "family", "seed", "dataset", "source", "split_id"]
SCOPE_KEYS = MODEL_KEYS + ["support_scope", "split", "model_training_split"]
ENERGY_KEYS = SCOPE_KEYS + ["E"]
TABLE_NAMES = (
    "point_metrics", "charge_yields", "mass_yields", "neutron_yields",
    "log_d3", "log_d3_coverage", "odd_even", "energy_deltas", "shell_metrics",
)


def log_third_difference(charges, yields, minimum_yield=0.0):
    """Evaluate four-consecutive-charge log D3 on the observed charge support.

    D3(Z+1.5) = (-1)^Z * [L(Z)-L(Z+3)+3L(Z+2)-3L(Z+1)]/8.
    The result includes every integer window inside [min(Z), max(Z)]. Gaps,
    nonfinite values and yields <= minimum_yield produce NaN and an explicit
    status. Positive yields are required even if minimum_yield is zero. No
    epsilon is added. Duplicate charges are rejected: aggregate nuclei first.
    This is a shape-sensitive diagnostic, not an isolated pairing estimator.
    """
    charges = np.asarray(charges, dtype=float)
    yields = np.asarray(yields, dtype=float)
    if charges.ndim != 1 or yields.shape != charges.shape:
        raise ValueError("charges and yields must be equal-length one-dimensional arrays")
    if not np.isfinite(minimum_yield) or minimum_yield < 0:
        raise ValueError("minimum_yield must be finite and nonnegative")
    if not np.isfinite(charges).all() or not np.allclose(charges, np.round(charges), rtol=0, atol=1e-5):
        raise ValueError("Charge coordinates must be finite integers")
    integer_z = np.round(charges).astype(int)
    if len(np.unique(integer_z)) != len(integer_z):
        raise ValueError("Duplicate charge coordinates; aggregate on matched support first")
    columns = ["Z_start", "Z_mid", "D3", "status", "n_missing", "n_nonpositive", "n_nonfinite"]
    if not len(integer_z):
        return pd.DataFrame(columns=columns)
    lookup = dict(zip(integer_z, yields))
    records = []
    for start in range(int(integer_z.min()), int(integer_z.max()) - 2):
        points = np.arange(start, start + 4)
        missing = sum(int(z) not in lookup for z in points)
        values = np.array([lookup.get(int(z), np.nan) for z in points])
        nonfinite = int(np.sum(~np.isfinite(values))) - missing
        nonpositive = int(np.sum(np.isfinite(values) & (values <= minimum_yield)))
        status = ("missing_charge" if missing else "nonfinite_yield" if nonfinite
                  else "nonpositive_or_below_threshold" if nonpositive else "ok")
        value = np.nan
        if status == "ok":
            logs = np.log(values)
            value = (-1.0) ** start * (logs[0] - logs[3] + 3 * logs[2] - 3 * logs[1]) / 8
        records.append(dict(Z_start=start, Z_mid=start + 1.5, D3=value,
                            status=status, n_missing=missing, n_nonpositive=nonpositive,
                            n_nonfinite=nonfinite))
    return pd.DataFrame.from_records(records, columns=columns)


def _groups(frame, keys):
    for values, group in frame.groupby(keys, dropna=False, sort=True):
        if not isinstance(values, tuple):
            values = (values,)
        yield dict(zip(keys, values)), group


def _flag(frame, name):
    if name not in frame:
        return pd.Series(False, index=frame.index)
    values = frame[name].fillna(False)
    if not values.isin([True, False, 0, 1]).all():
        raise ValueError(f"{name} must contain boolean flags")
    return values.astype(bool)


def _prepare(frame, prediction_column, include_flagged_invalid):
    required = {"model_id", "dataset", "source", "split", "Z", "N", "A", "E", "Yield_ref", prediction_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction table is missing columns: {sorted(missing)}")
    result = frame.copy(deep=True).reset_index(drop=True)
    for key in ("stage", "family", "seed", "split_id", "model_training_split"):
        if key not in result:
            result[key] = "unknown"
    for key in ("Z", "N", "A"):
        values = pd.to_numeric(result[key], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.allclose(values, np.round(values), rtol=0, atol=1e-5):
            raise ValueError(f"{key} must contain finite integer coordinates")
        result[key] = np.round(values).astype(int)
    if not np.array_equal(result["N"].to_numpy(), (result["A"] - result["Z"]).to_numpy()):
        raise ValueError("N must equal A - Z")
    if ((result["Z"] < 0) | (result["N"] < 0) | (result["A"] <= 0)).any():
        raise ValueError("Invalid nucleus coordinates")
    result["E"] = pd.to_numeric(result["E"], errors="raise").astype(float)
    if not np.isfinite(result["E"]).all():
        raise ValueError("E must contain finite incident-neutron energy coordinates")
    result["_ref"] = pd.to_numeric(result["Yield_ref"], errors="raise").astype(float)
    result["_pred"] = pd.to_numeric(result[prediction_column], errors="raise").astype(float)
    result["_error"] = pd.to_numeric(result.get("Error_ref", pd.Series(np.nan, index=result.index)), errors="raise").astype(float)
    result["_invalid"] = _flag(result, "invalid")
    result["_clipped"] = _flag(result, "clipped")
    result["_valid"] = np.isfinite(result["_ref"]) & np.isfinite(result["_pred"])
    if not include_flagged_invalid:
        result["_valid"] &= ~result["_invalid"]
    result["parity"] = np.where(result["Z"] % 2 == 0, "e", "o") + np.where(result["N"] % 2 == 0, "e", "o")
    if "coordinate_in_train" in result:
        result["coordinate_in_train"] = _flag(result, "coordinate_in_train")
    else:
        result["coordinate_in_train"] = "unknown"
    return result


def _metrics(group):
    valid = group["_valid"].to_numpy(bool)
    ref = group.loc[valid, "_ref"].to_numpy(float)
    pred = group.loc[valid, "_pred"].to_numpy(float)
    delta = pred - ref
    positive = (ref > 0) & (pred > 0)
    error = group.loc[valid, "_error"].to_numpy(float)
    uncertainty_valid = np.isfinite(error) & (error > 0)
    return dict(n_rows=len(group), n_valid=int(valid.sum()),
                n_invalid=int(group["_invalid"].sum()), n_clipped=int(group["_clipped"].sum()),
                valid_fraction=float(valid.mean()) if len(group) else np.nan,
                rmse=float(np.sqrt(np.mean(delta ** 2))) if len(delta) else np.nan,
                mae=float(np.mean(np.abs(delta))) if len(delta) else np.nan,
                bias=float(np.mean(delta)) if len(delta) else np.nan,
                n_positive_pairs=int(positive.sum()),
                log_rmse=float(np.sqrt(np.mean((np.log(pred[positive]) - np.log(ref[positive])) ** 2))) if positive.any() else np.nan,
                n_reported_uncertainty=int(uncertainty_valid.sum()),
                standardized_residual_rms=float(np.sqrt(np.mean((delta[uncertainty_valid] / error[uncertainty_valid]) ** 2))) if uncertainty_valid.any() else np.nan)


def _scopes(frame):
    """All rows and each original split are separate, explicitly named views."""
    by_split = frame.copy()
    by_split["support_scope"] = "by_split"
    # Evaluation splits stay fixed when a control omits training rows. Keep
    # actual row membership in prediction tables, but aggregate one evaluation
    # support here instead of creating duplicate coordinates per membership.
    by_split["model_training_split"] = by_split.groupby(MODEL_KEYS + ['split'], dropna=False)["model_training_split"].transform(
        lambda values: values.iloc[0] if values.nunique(dropna=False) == 1 else "pooled_training_membership")
    all_rows = frame.copy()
    all_rows["support_scope"] = "all_rows"
    all_rows["split"] = "all_rows"
    all_rows["model_training_split"] = all_rows.groupby(MODEL_KEYS, dropna=False)["model_training_split"].transform(
        lambda values: values.iloc[0] if values.nunique(dropna=False) == 1 else "pooled_training_membership")
    return pd.concat([by_split, all_rows], ignore_index=True)


def _coordinate_means(scoped):
    paired = scoped.assign(_paired_ref=scoped["_ref"].where(scoped["_valid"]),
                           _paired_pred=scoped["_pred"].where(scoped["_valid"]))
    result = paired.groupby(ENERGY_KEYS + ["Z", "N", "A"], dropna=False, sort=True, as_index=False).agg(
        ref=("_paired_ref", "mean"), pred=("_paired_pred", "mean"),
        n_records=("_valid", "size"), n_valid_records=("_valid", "sum"),
        n_clipped_records=("_clipped", "sum"), n_invalid_records=("_invalid", "sum"))
    result["pair_valid"] = result["n_valid_records"] > 0
    return result


def _yield_sums(coordinates, axis):
    result = coordinates.groupby(ENERGY_KEYS + [axis], dropna=False, sort=True, as_index=False).agg(
        Yield_ref=("ref", "sum"), Yield_pred=("pred", "sum"),
        n_nuclei_observed=("pair_valid", "size"), n_nuclei_paired=("pair_valid", "sum"),
        n_records=("n_records", "sum"), n_invalid_records=("n_invalid_records", "sum"),
        n_clipped_records=("n_clipped_records", "sum"))
    result["n_duplicate_records"] = result["n_records"] - result["n_nuclei_observed"]
    no_pairs = result["n_nuclei_paired"] == 0
    result.loc[no_pairs, ["Yield_ref", "Yield_pred"]] = np.nan
    result["status"] = np.where(no_pairs, "no_valid_pairs", np.where(
        result["n_nuclei_observed"] == result["n_nuclei_paired"], "ok", "partial_pair_support"))
    result["support"] = "observed_nuclei_only"
    result["duplicate_rule"] = "coordinate_mean_within_source_and_scope"
    return result


def _d3_tables(charge_yields, minimum_yield):
    values, coverage = [], []
    for metadata, group in _groups(charge_yields, ENERGY_KEYS):
        ref = log_third_difference(group["Z"], group["Yield_ref"], minimum_yield)
        pred = log_third_difference(group["Z"], group["Yield_pred"], minimum_yield)
        complete = dict(zip(group["Z"], group["status"] == "ok"))
        statuses = []
        for reference, prediction in zip(ref.to_dict("records"), pred.to_dict("records")):
            start = reference["Z_start"]
            incomplete = any(z in complete and not complete[z] for z in range(start, start + 4))
            status = ("missing_charge" if reference["n_missing"] else "incomplete_pair_support" if incomplete
                      else "ok" if reference["status"] == prediction["status"] == "ok" else "invalid_yield")
            statuses.append(status)
            ref_value = reference["D3"] if status == "ok" else np.nan
            pred_value = prediction["D3"] if status == "ok" else np.nan
            values.append(dict(**metadata, Z_start=start, Z_mid=reference["Z_mid"], D3_ref=ref_value,
                               D3_pred=pred_value, D3_error=pred_value-ref_value, status=status,
                               ref_status=reference["status"], pred_status=prediction["status"],
                               minimum_yield=minimum_yield, n_missing_charges=reference["n_missing"],
                               support="observed_nuclei_only"))
        coverage.append(dict(**metadata, n_observed_charges=len(group), n_candidate_windows=len(statuses),
                             n_valid_windows=statuses.count("ok"), n_missing_charge_windows=statuses.count("missing_charge"),
                             n_incomplete_pair_windows=statuses.count("incomplete_pair_support"),
                             n_invalid_yield_windows=statuses.count("invalid_yield"),
                             valid_window_fraction=statuses.count("ok")/len(statuses) if statuses else np.nan,
                             status="evaluated" if statuses else "insufficient_charge_span", minimum_yield=minimum_yield))
    value_columns = ENERGY_KEYS + ["Z_start", "Z_mid", "D3_ref", "D3_pred", "D3_error", "status",
                                  "ref_status", "pred_status", "minimum_yield", "n_missing_charges", "support"]
    return pd.DataFrame.from_records(values, columns=value_columns), pd.DataFrame.from_records(coverage)


def _odd_even(yields, axis):
    records = []
    for metadata, group in _groups(yields, ENERGY_KEYS):
        paired = group.loc[np.isfinite(group["Yield_ref"]) & np.isfinite(group["Yield_pred"])].copy()
        even = paired[axis] % 2 == 0
        ref_total, pred_total = paired["Yield_ref"].sum(), paired["Yield_pred"].sum()
        has_both = bool(even.any() and (~even).any())
        nonnegative = bool((paired[["Yield_ref", "Yield_pred"]] >= 0).all().all())
        valid = has_both and nonnegative and ref_total > 0 and pred_total > 0
        complete = bool((group["status"] == "ok").all())
        status = ("missing_parity_class" if not has_both else "invalid_yield" if not valid
                  else "ok" if complete else "partial_pair_support")
        ref_asymmetry = (paired.loc[even, "Yield_ref"].sum() - paired.loc[~even, "Yield_ref"].sum())/ref_total if valid else np.nan
        pred_asymmetry = (paired.loc[even, "Yield_pred"].sum() - paired.loc[~even, "Yield_pred"].sum())/pred_total if valid else np.nan
        records.append(dict(**metadata, axis=axis, asymmetry_ref=ref_asymmetry, asymmetry_pred=pred_asymmetry,
                            asymmetry_error=pred_asymmetry-ref_asymmetry, n_even_coordinates=int(even.sum()),
                            n_odd_coordinates=int((~even).sum()), n_nuclei_observed=int(group["n_nuclei_observed"].sum()),
                            n_nuclei_paired=int(group["n_nuclei_paired"].sum()), status=status,
                            support="observed_nuclei_only", formula="(even_sum-odd_sum)/(even_sum+odd_sum)"))
    return pd.DataFrame.from_records(records)


def _energy_deltas(coordinates, energy_unit):
    keys = SCOPE_KEYS + ["Z", "N", "A"]
    points = coordinates.sort_values(keys + ["E"]).reset_index(drop=True)
    previous = points.groupby(keys, dropna=False)[["E", "ref", "pred", "pair_valid", "n_records"]].shift(1)
    available = previous["E"].notna()
    high, low = points.loc[available], previous.loc[available]
    valid = high["pair_valid"].to_numpy(bool) & low["pair_valid"].to_numpy(bool)
    result = high[keys].copy()
    result["E_low"], result["E_high"] = low["E"], high["E"]
    result["delta_E"] = result["E_high"] - result["E_low"]
    result["delta_Yield_ref"] = (high["ref"] - low["ref"]).where(valid)
    result["delta_Yield_pred"] = (high["pred"] - low["pred"]).where(valid)
    result["delta_error"] = result["delta_Yield_pred"] - result["delta_Yield_ref"]
    result["slope_ref"] = result["delta_Yield_ref"] / result["delta_E"]
    result["slope_pred"] = result["delta_Yield_pred"] / result["delta_E"]
    result["slope_error"] = result["delta_error"] / result["delta_E"]
    result["status"] = np.where(valid, "ok", "invalid_endpoint")
    result["energy_unit"] = energy_unit
    result["adjacency"] = "adjacent_available_energies_within_source_and_scope"
    result["n_records_low"] = low["n_records"].astype(int)
    result["n_records_high"] = high["n_records"]
    return result.reset_index(drop=True)


def _shell_metrics(scoped, regions):
    records = []
    for region in regions:
        axis = region.get("axis", "")
        if axis not in ("Z", "N"):
            raise ValueError("Shell-region axis must be Z or N")
        center = float(region["center"])
        width = float(region.get("half_width", 2))
        gap = float(region.get("control_gap", 1))
        control_width = float(region.get("control_width", 2))
        if not np.isfinite([center, width, gap, control_width]).all() or min(width, gap) < 0 or control_width <= 0:
            raise ValueError("Invalid shell-region center or band widths")
        name = region.get("name", f"{axis}{center:g}")
        for metadata, group in _groups(scoped, ENERGY_KEYS):
            distance = np.abs(group[axis] - center)
            roles = [("candidate_band", distance <= width),
                     ("adjacent_band_unmatched", (distance > width + gap) & (distance <= width + gap + control_width))]
            for role, selected in roles:
                records.append(dict(**metadata, region=name, axis=axis, center=center, half_width=width,
                                    control_gap=gap, control_width=control_width, region_role=role,
                                    interpretation="descriptive_region_error_not_causal_shell_evidence",
                                    weighting="observation_rows", **_metrics(group.loc[selected])))
    return pd.DataFrame.from_records(records)


def compute_observables(frame, options=None):
    """Return nine auditable diagnostic DataFrames from the prediction contract.

    Expected input is the pipeline prediction table (model/stage/family/seed,
    dataset/source/row_id/split/split_id/model_training_split/group_id, Z/N/A/E/parity, Yield_ref/Error_ref,
    pred_norm/target_inverse/Yield_physical/Yield_post, clipped/invalid and
    coordinate_in_train). Critical fields are validated; absent optional flags
    default false and absent stage/family/seed default 'unknown'. Parity is
    recomputed as Z-parity followed by N-parity.

    Options: prediction_column (default Yield_physical); include_flagged_invalid
    (default false, or true for Yield_post, whose clipping effects remain
    labelled); minimum_yield (D3 threshold, default 0); energy_unit (default
    'scaler_inverse_units_unverified'); include_all_rows (default true);
    shell_regions (list of name/axis/center/half_width/control_gap/control_width).

    point_metrics and shell_metrics treat reference rows as observations and do
    not assert their independence. All distribution/energy diagnostics first
    average duplicate coordinates *within each source and split scope*, using
    exactly the same valid prediction/reference pairs. Aggregate counts disclose
    reduced support; an invalid nucleus is never silently changed to zero. The
    all_rows scope is separate from by_split; it includes training observations
    and is not a test set. E is incident-neutron energy, and finite differences
    connect adjacent available reference energies only. Error_ref is used for a
    descriptive standardized residual, never a calibrated goodness-of-fit claim.
    """
    options = dict(options or {})
    prediction_column = options.get("prediction_column", "Yield_physical")
    include_invalid = options.get("include_flagged_invalid", prediction_column == "Yield_post")
    minimum_yield = float(options.get("minimum_yield", 0.0))
    if not np.isfinite(minimum_yield) or minimum_yield < 0:
        raise ValueError("minimum_yield must be finite and nonnegative")
    prepared = _prepare(frame, prediction_column, include_invalid)
    if prepared.empty:
        return {name: pd.DataFrame() for name in TABLE_NAMES}
    scoped = _scopes(prepared)
    if not options.get("include_all_rows", True):
        scoped = scoped.loc[scoped["support_scope"] == "by_split"]
    point_rows = []
    strata = [("all", []), ("energy", ["E"]), ("parity", ["parity"]),
              ("coordinate_overlap", ["coordinate_in_train"]),
              ("energy_parity", ["E", "parity"]),
              ("energy_coordinate_overlap", ["E", "coordinate_in_train"])]
    for stratum, keys in strata:
        for metadata, group in _groups(scoped, SCOPE_KEYS + keys):
            point_rows.append(dict(**metadata, stratum=stratum, weighting="observation_rows", **_metrics(group)))
    coordinates = _coordinate_means(scoped)
    charge = _yield_sums(coordinates, "Z")
    mass = _yield_sums(coordinates, "A")
    neutron = _yield_sums(coordinates, "N")
    log_d3, coverage = _d3_tables(charge, minimum_yield)
    regions = options.get("shell_regions", [dict(name="Z50", axis="Z", center=50, half_width=2),
                                           dict(name="N82", axis="N", center=82, half_width=2)])
    outputs = dict(point_metrics=pd.DataFrame.from_records(point_rows), charge_yields=charge,
                   mass_yields=mass, neutron_yields=neutron, log_d3=log_d3,
                   log_d3_coverage=coverage,
                   odd_even=pd.concat([_odd_even(charge, "Z"), _odd_even(neutron, "N")], ignore_index=True),
                   energy_deltas=_energy_deltas(coordinates, options.get("energy_unit", "scaler_inverse_units_unverified")),
                   shell_metrics=_shell_metrics(scoped, regions))
    for output in outputs.values():
        output["prediction_column"] = prediction_column
        output["flagged_invalid_included"] = bool(include_invalid)
    return outputs
