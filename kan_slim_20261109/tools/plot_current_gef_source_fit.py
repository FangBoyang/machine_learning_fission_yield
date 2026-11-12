"""Plot the actual GEF source checkpoints used by the current repair.

Read-only model evaluation. Four energy-slice figures: ensemble and three
individual seeds. Every figure uses the same 0,2,...,14 MeV lines and GEF
reference markers; source labels at 0.6 MeV remain in the fit metrics.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT / "pipeline/src"))
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from interpretability.two_input_edges import PriorSource, FixedModel, numpy_core, tensor

SOURCE = ROOT / "pipeline/output/interpretability/two_input_compositional_20261020_01"
REPAIR = ROOT / "pipeline/output/interpretability/frozen_energy_repair_20261020_01"
OUT = ROOT / "pipeline/output/interpretability/current_gef_source_fit_20261020_01"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    gef = pd.read_csv(SOURCE / "source.csv")
    assert len(gef) == 441 and gef.groupby("E").size().eq(49).all()
    z = np.arange(23, 72)
    energies = np.arange(0., 15., 2.)
    ez, zz = np.meshgrid(energies, z, indexing="ij")
    slices = pd.DataFrame({"E": ez.ravel(), "Z": zz.ravel()})
    dense = pd.read_csv(SOURCE / "seed1/source/dense_predictions.csv")[["E", "Z"]]
    prediction_frames, slice_frames, rows, audits = [], [], [], []
    energy_edges, formula_lines = [], []
    per_energy = []
    source_hash = sha(SOURCE / "source.csv")
    for seed in [1, 2, 3]:
        folder = SOURCE / f"seed{seed}/source"
        before = sha(folder / "selected.pth")
        saved = torch.load(folder / "selected.pth", map_location="cpu", weights_only=False)
        model = PriorSource(**saved["config"])
        model.load_state_dict(saved["state"], strict=True)
        model.eval()
        with torch.no_grad():
            yp = model(tensor(gef[["Z", "E"]].to_numpy())).numpy()
            ys = model(tensor(slices[["Z", "E"]].to_numpy())).numpy()
            yd = model(tensor(dense[["Z", "E"]].to_numpy())).numpy()
        archived = pd.read_csv(folder / "dense_predictions.csv")
        np.testing.assert_allclose(yd, archived.prediction, atol=1e-10, rtol=1e-10)
        selected = json.loads((folder / "selected_edges.json").read_text())
        assert selected["format"] == "exact_piecewise_silu_v1"
        compiled = FixedModel("modified", "modified", seed, formula=selected)
        # The original E spline has a single interval on [-1,1]. Report its
        # actual cubic+SiLU representation, not a new symbolic approximation.
        probes = np.linspace(-1., 1., 401)
        with torch.no_grad():
            edge_values = compiled.energy.layers[0].edge_values(
                tensor(np.column_stack([np.zeros_like(probes), probes]))).numpy()
        for j in range(4):
            alpha = float(selected["layers"][0]["base"][j][1])
            residual = edge_values[:, j, 1] - alpha*probes/(1+np.exp(-probes))
            coefficients = np.polynomial.polynomial.polyfit(probes, residual, 3)
            reconstruction = np.polynomial.polynomial.polyval(probes, coefficients)
            error = float(np.abs(reconstruction-residual).max())
            assert error < 1e-10
            energy_edges.append(dict(seed=seed, edge=f"L0_E_O{j}", input="x=(E-7)/7",
                                     domain=[-1., 1.], cubic_coefficients_ascending=coefficients.tolist(),
                                     silu_coefficient=alpha, max_error=error))
            poly = " ".join(f"{c:+.10g}*x^{k}" for k, c in enumerate(coefficients))
            formula_lines.append(f"seed={seed}, L0_E_O{j}: {poly} {alpha:+.10g}*x/(1+exp(-x))")
        independent = 20 * np.logaddexp(0, numpy_core(compiled.energy.export(), dense[["Z", "E"]]))
        np.testing.assert_allclose(independent, yd, atol=1e-8, rtol=1e-10)
        # Both repair variants must use this source's exact frozen energy branch.
        for variant in ["fixed_energy_raw", "fixed_energy_normalized"]:
            formula = json.loads((REPAIR / f"seed{seed}" / variant / "formula.json").read_text())
            assert formula["energy"] == compiled.energy.export()
        rmse = float(np.sqrt(np.mean((yp - gef.Yield.to_numpy()) ** 2)))
        metrics = json.loads((folder / "metrics.json").read_text())
        np.testing.assert_allclose(rmse, metrics["fit_rmse"], atol=1e-12, rtol=1e-10)
        totals = yd.reshape(-1, 49).sum(axis=1)
        rows.append(dict(seed=str(seed), rmse=rmse,
                         mae=float(np.abs(yp - gef.Yield.to_numpy()).mean()),
                         dense_total_min=float(totals.min()), dense_total_max=float(totals.max())))
        f = gef.assign(seed=seed, prediction=yp, residual=yp-gef.Yield)
        prediction_frames.append(f)
        slice_frames.append(slices.assign(seed=seed, prediction=ys))
        for e, g in f.groupby("E"):
            per_energy.append(dict(seed=seed, E=e, rmse=float(np.sqrt(np.mean(g.residual**2))),
                                   max_abs_error=float(g.residual.abs().max())))
        assert sha(folder / "selected.pth") == before
        audits.append(dict(seed=seed, source_checkpoint_sha256=before,
                           frozen_repair_energy_matches_source=True,
                           dense_reload_max_error=float(np.abs(yd-archived.prediction).max()),
                           independent_formula_max_error=float(np.abs(yd-independent).max())))
    p = pd.concat(prediction_frames, ignore_index=True)
    q = pd.concat(slice_frames, ignore_index=True)
    mean_fit = p.groupby(["E", "Z"]).agg(
        Yield=("Yield", "first"), prediction=("prediction", "mean")).reset_index()
    ensemble_rmse = float(np.sqrt(np.mean((mean_fit.prediction-mean_fit.Yield)**2)))
    p.to_csv(OUT / "gef_fit_predictions.csv", index=False)
    q.to_csv(OUT / "energy_slices.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "source_fit_metrics.csv", index=False)
    pd.DataFrame(per_energy).to_csv(OUT / "source_fit_by_energy.csv", index=False)
    (OUT / "first_layer_energy_edges.json").write_text(
        json.dumps(energy_edges, indent=2), encoding="utf-8")
    (OUT / "first_layer_energy_edges.txt").write_text(
        "Exact source-edge representation on 0<=E<=14 MeV; x=(E-7)/7.\n"
        "Node biases are separate; this is not the complete yield formula.\n\n"
        + "\n".join(formula_lines), encoding="utf-8")

    font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=str(font)).get_name(),
        "font.size": 11, "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False})
    palette = plt.colormaps["turbo"](np.linspace(.06, .94, 8))
    ymax = max(gef.Yield.max(), q.prediction.max()) * 1.07
    valleymax = max(gef.loc[gef.Z.between(43, 49), "Yield"].max(),
                    q.loc[q.Z.between(43, 49), "prediction"].max()) * 1.12
    selections = [("mean", None)] + [(f"seed{seed}", seed) for seed in [1, 2, 3]]
    for name, seed in selections:
        frame = q if seed is None else q[q.seed == seed]
        score = ensemble_rmse if seed is None else rows[seed-1]["rmse"]
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.0),
                                 gridspec_kw={"width_ratios": [3.15, 1]})
        for e, color in zip(energies, palette):
            pred = frame[np.isclose(frame.E, e)].groupby("Z").prediction.agg(["mean", "min", "max"])
            actual_e = float(gef.E.min()) if e == 0 else e
            truth = gef[np.isclose(gef.E, actual_e, atol=1e-12)].sort_values("Z")
            assert len(truth) == 49
            label = f"{e:g} MeV" + ("（近似热中子）" if e == 0 else "")
            for ax in axes:
                ax.plot(pred.index, pred["mean"], color=color, lw=1.7,
                        ls="--" if e in [0, 14] else "-", label=label)
                if seed is None:
                    ax.fill_between(pred.index, pred["min"], pred["max"], color=color, alpha=.14)
                ax.scatter(truth.Z, truth.Yield, edgecolors=color, facecolors="none",
                           s=15, linewidths=.8, zorder=4)
        axes[0].set(xlim=(23, 71), ylim=(0, ymax), xlabel="电荷数 Z",
                    ylabel="电荷产额（恢复上游单位）")
        axes[1].set(xlim=(43, 49), ylim=(0, valleymax), xlabel="电荷数 Z", title="谷区放大")
        for ax in axes:
            ax.grid(alpha=.13)
        title = "三种子均值" if seed is None else f"种子 {seed}"
        fig.suptitle(f"GEF 一阶段拟合｜{title}｜每隔 2 MeV", x=.065, ha="left", fontsize=18, y=.97)
        fig.text(.065, .915, f"线：源 KAN 预测；空心点：GEF 标签；全 441 点拟合 RMSE = {score:.5f}。"
                 + ("阴影：种子最小—最大范围。" if seed is None else ""), fontsize=11)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(.5, .87), ncol=4, frameon=False)
        fig.subplots_adjust(left=.07, right=.98, bottom=.18, top=.72, wspace=.22)
        fig.text(.065, .095, "全部 9 个 GEF 能量参与最终训练，共 441 点；本图显示 0、2、…、14 MeV，0.6 MeV 计入指标但未画线。", fontsize=10)
        fig.text(.065, .055, "这是 GEF 源数据拟合，未使用二阶段目标标签；0 MeV 为近热中子近似，未作产额归一化。", fontsize=10)
        path = OUT / f"gef_source_{name}.png"
        fig.savefig(path, dpi=165)
        plt.close(fig)
    assert sha(SOURCE / "source.csv") == source_hash
    selection = json.loads((SOURCE / "source_selection.json").read_text())
    audit = dict(
        status="complete", training_performed=False, source_labels=441,
        source_energy_MeV=sorted(gef.E.unique().tolist()), plotted_energy_MeV=energies.tolist(),
        source_labels_sha256=source_hash, model_audits=audits,
        seed_mean_fit_rmse=float(np.mean([r["rmse"] for r in rows])),
        ensemble_fit_rmse=ensemble_rmse, source_selection=selection,
        figures=[f"gef_source_{name}.png" for name, _ in selections],
        figure_meaning="final full-GEF source fit; four figures are ensemble plus three seeds, not four model families",
        notes="source selection models were evaluated at 4/10 MeV before full-GEF refit; final plotted models include those energies in training",
    )
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(output=str(OUT), metrics=rows, ensemble_rmse=ensemble_rmse,
                          seed_mean_rmse=audit["seed_mean_fit_rmse"], plots=audit["figures"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
