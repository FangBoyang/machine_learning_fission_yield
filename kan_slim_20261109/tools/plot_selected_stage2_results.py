"""Render the preferred shallow stage-two candidate without refitting it."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT / "pipeline/src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from interpretability.grouped_product_transfer import GroupedReadout

BASE = ROOT / "pipeline/output/interpretability"
RUN = BASE / "separable_exploration_20261021_01"
SELECTED = RUN / "target/depth/free8_s1e-05/atoms/s0/seed0"
OLD = BASE / "grouped_product_transfer_20261020_01/grouped/smooth_1e-06/start2/model.json"
OUT = BASE / "selected_stage2_plots_20261021_01"
BLUE = "#176F99"
ORANGE = "#D37822"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_formula(path):
    spec = importlib.util.spec_from_file_location("selected_stage2_formula", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(fig, name):
    for suffix in ["png", "svg"]:
        fig.savefig(OUT / f"{name}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    inputs = [SELECTED / "model.json", SELECTED / "formula_numpy.py", OLD,
              RUN / "target.csv", RUN / "report/best_per_setting.csv"]
    before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    model = load_formula(SELECTED / "formula_numpy.py")
    old = GroupedReadout.from_export(read(OLD))
    target = pd.read_csv(RUN / "target.csv", float_precision="round_trip").sort_values(["E", "Z"])
    assert len(target) == 147 and target.groupby("E").size().eq(49).all()
    z = np.arange(23, 72)
    anchors = np.sort(target.E.unique())
    truth = target.Yield.to_numpy().reshape(3, 49)
    fitted = model.yield_ze(target.Z.to_numpy(), target.E.to_numpy()).reshape(3, 49)
    previous = old(target[["Z", "E"]].to_numpy()).reshape(3, 49)
    energy = np.linspace(0, 14, 281)
    values = model.yield_ze(z[None, :], energy[:, None])
    assert np.isfinite(values).all() and np.all(values >= 0)
    score = float(np.sqrt(np.mean((fitted-truth)**2)))
    by_energy = np.sqrt(np.mean((fitted-truth)**2, axis=1))
    totals = values.sum(axis=1)
    saved = pd.read_csv(RUN / "report/best_per_setting.csv")
    row = saved.loc[(saved.source == "free8_s1e-05") & (saved["mode"] == "atoms") & (saved.smooth == 0)].iloc[0]
    assert row.seed == 0 and not row.source_qualified
    np.testing.assert_allclose([score, *by_energy, totals.min(), totals.max()],
        [row.rmse, row.rmse_thermal, row.rmse_half, row.rmse_fourteen, row.total_min, row.total_max],
        rtol=1e-10, atol=1e-10)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "path"})

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.4), sharex="col",
                             gridspec_kw={"height_ratios": [2.4, 1]}, sharey="row")
    for j, label in enumerate(["热能", "0.5 MeV", "14 MeV"]):
        axes[0, j].plot(z, fitted[j], color=BLUE, lw=1.8, label="当前浅层候选（目标不加平滑）")
        axes[0, j].plot(z, previous[j], color="#969696", ls="--", lw=1.2,
                        label="原分组模型（目标弱平滑）")
        axes[0, j].scatter(z, truth[j], s=22, facecolor="white", edgecolor="#252525",
                          lw=.9, zorder=5, label="目标数据")
        axes[0, j].set_title(f"{label}   |   RMSE {by_energy[j]:.4f}", fontsize=12)
        axes[0, j].set_ylim(bottom=0)
        axes[1, j].plot(z, fitted[j]-truth[j], color=BLUE, lw=1.4, marker=".", ms=3)
        axes[1, j].plot(z, previous[j]-truth[j], color="#969696", ls="--", lw=1)
        axes[1, j].axhline(0, color="#777", lw=.7)
        axes[1, j].set_xlabel("电荷数 Z")
        for ax in axes[:, j]:
            ax.set_xlim(23, 71)
            ax.set_xticks([25, 35, 45, 55, 65])
            ax.grid(alpha=.15)
    axes[0, 0].set_ylabel("产额 Y")
    axes[1, 0].set_ylabel("预测 − 目标")
    fig.suptitle("二阶段：三个目标能量的拟合", x=.065, ha="left", fontsize=20, fontweight="bold")
    h, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper left", bbox_to_anchor=(.055, .93), ncol=3, frameon=False, fontsize=10)
    fig.text(.065, .025, f"当前：E 网络 1→8→3，21 个 Z 基函数；全部 147 点参与训练；总体 RMSE={score:.5f}。", color="#555")
    fig.subplots_adjust(left=.065, right=.985, top=.79, bottom=.12, wspace=.13, hspace=.15)
    save(fig, "01_target_fit")

    slices_e = np.arange(0., 15., 2.)
    slices = model.yield_ze(z[None, :], slices_e[:, None])
    colors = plt.colormaps["viridis"](np.linspace(.05, .90, len(slices_e)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.1), gridspec_kw={"width_ratios": [1.65, 1, 1]})
    for e, y, color in zip(slices_e, slices, colors):
        for ax in axes:
            ax.plot(z, y, color=color, lw=1.7, marker=".", ms=3, label=f"{e:g} MeV")
    for ax, limits, title in zip(axes, [(23, 71), (34, 43), (50, 59)],
                                ["完整电荷分布", "低 Z 峰局部", "高 Z 峰局部"]):
        ax.set_xlim(*limits)
        ax.set_ylim(bottom=0)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("电荷数 Z")
        ax.grid(alpha=.15)
    for ax in axes[1:]:
        ax.set_xticks(np.arange(int(ax.get_xlim()[0]), int(ax.get_xlim()[1])+1, 2))
    axes[0].set_ylabel("产额 Y")
    fig.suptitle("二阶段：0—14 MeV 的预测分布", x=.06, ha="left", fontsize=20, fontweight="bold")
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper left", bbox_to_anchor=(.05, .93), ncol=8, frameon=False, fontsize=10)
    fig.text(.06, .035, "每 2 MeV 一条曲线；仅在整数 Z 求值并连线。0 MeV 与热能近似相同；中间能量为模型预测。", color="#555")
    fig.subplots_adjust(left=.06, right=.985, top=.77, bottom=.16, wspace=.23)
    save(fig, "02_energy_slices")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.1))
    for ax, pair in zip(axes.flat, [(38, 39), (40, 41), (46, 47), (50, 51), (54, 55)]):
        for charge, color, style in zip(pair, [BLUE, ORANGE], ["-", "--"]):
            ax.plot(energy, values[:, charge-23], color=color, ls=style, lw=1.8, label=f"Z={charge}")
            pts = target.loc[target.Z == charge]
            ax.scatter(pts.E, pts.Yield, s=32, facecolor="white", edgecolor=color, lw=1.3, zorder=5)
        ax.set_title(f"相邻电荷 Z={pair[0]} / {pair[1]}", fontsize=12)
        ax.set_ylabel("产额 Y")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=10)
    ax = axes.flat[-1]
    ax.plot(energy, totals, color=BLUE, lw=1.8)
    ax.scatter(anchors, truth.sum(axis=1), s=32, facecolor="white", edgecolor="#252525", zorder=5)
    ax.axhline(200, color="#888", ls=":", lw=1, label="200 参考线")
    ax.set_title(f"总产额：{totals.min():.2f}—{totals.max():.2f}", fontsize=12)
    ax.set_ylabel("Z=23…71 的产额之和")
    ax.legend(frameon=False, fontsize=10)
    for ax in axes.flat:
        ax.set_xlim(-.15, 14.15)
        ax.set_xticks(np.arange(0, 15, 2))
        ax.set_xlabel("能量 E / MeV")
        ax.grid(alpha=.15)
    fig.suptitle("二阶段：相邻奇偶 Z 的能量演化", x=.065, ha="left", fontsize=20, fontweight="bold")
    fig.text(.065, .91, "实线：偶 Z；虚线：奇 Z；空心点：三个能量的目标数据。各面板纵轴范围不同。", color="#555")
    fig.text(.065, .025, "相邻电荷曲线用于观察局部演化，并非独立的奇偶强度指标。中间能量无目标真值；未归一化或设置硬截止。", color="#555", fontsize=10)
    fig.subplots_adjust(left=.065, right=.985, top=.82, bottom=.12, hspace=.39, wspace=.27)
    save(fig, "03_energy_evolution")

    assert before == {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    summary = dict(candidate="free8_s1e-05/atoms/s0/seed0", source_qualified=False,
        source_stability=1e-5, target_smoothing=0, target_rmse=score,
        target_rmse_by_energy=dict(zip([str(e) for e in anchors], by_energy.tolist())),
        total_min=float(totals.min()), total_max=float(totals.max()),
        total_grid="E=0:0.05:14; integer Z=23..71", source_files_unchanged=True,
        source_sha256=before, figures=["01_target_fit", "02_energy_slices", "03_energy_evolution"])
    (OUT / "plot_provenance.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(output=str(OUT), **summary), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
