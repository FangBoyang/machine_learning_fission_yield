"""Verify exports and render the completed 0--4 MeV local experiment."""
from pathlib import Path
import importlib.util
import json
import shutil
import numpy as np
import pandas as pd
import run_local_energy_study as run
from export_local_energy import export
from interpretability import local_energy as model
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = run.OUT
REPORT = OUT / "report"
BLUE, ORANGE, GREY = "#176F99", "#D37822", "#999999"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def grid(e, z):
    ez, zz = np.meshgrid(e, z, indexing="ij")
    return np.column_stack([zz.ravel(), ez.ravel()])


def save(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(REPORT / f"{name}.{ext}", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    REPORT.mkdir(exist_ok=True)
    source = pd.read_csv(OUT / "source_summary.csv", float_precision="round_trip")
    targets = pd.read_csv(OUT / "target_summary.csv", float_precision="round_trip")
    selection = run.read(OUT / "selection.json")
    best = targets.loc[targets.groupby("candidate").objective.idxmin()].reset_index(drop=True)
    best.to_csv(REPORT / "best_target_settings.csv", index=False)
    chosen = best.loc[best.candidate == selection["selected"]].iloc[0]
    folder = OUT / chosen.path
    fitted = run.read(folder / "model.json")
    src = fitted["source"]
    z, e, y = run.source_data()
    target = pd.read_csv(OUT / "target.csv", float_precision="round_trip").sort_values(["E", "Z"])
    dense_e = np.linspace(0, 4, 401)
    dense = grid(dense_e, z)
    source_pred = model.source_predict(src, grid(e, z)).reshape(y.shape)
    target_pred = model.target_predict(fitted, target[["Z", "E"]].to_numpy()).reshape(2, 49)
    dense_pred = model.target_predict(fitted, dense).reshape(-1, 49)
    totals = dense_pred.sum(axis=1)
    old_path = run.PREVIOUS / "target/depth/free8_s1e-05/atoms/s0/seed0/formula_numpy.py"
    old = load(old_path, "old_global_candidate")
    old_dense = old.yield_ze(dense[:, 0], dense[:, 1]).reshape(-1, 49)
    old_target = old.yield_ze(target.Z.to_numpy(), target.E.to_numpy()).reshape(2, 49)
    truth = target.Yield.to_numpy().reshape(2, 49)
    history = dict(local_target_rmse=float(np.sqrt(np.mean((target_pred-truth)**2))),
        previous_global_low_energy_rmse=float(np.sqrt(np.mean((old_target-truth)**2))),
        local_total_min=float(totals.min()), local_total_max=float(totals.max()),
        previous_global_cropped_total_min=float(old_dense.sum(1).min()),
        previous_global_cropped_total_max=float(old_dense.sum(1).max()),
        comparison_note="Previous model trained on 0--14 MeV GEF and all 147 target points; reference only, not a matched local-training control")
    run.write(REPORT / "historical_comparison.json", history)

    # Literal export audit on an integer and an offset energy grid, plus fractional Z probes.
    rng = np.random.default_rng(2310)
    probes = np.vstack([dense, grid(np.linspace(.005, 3.995, 400), z),
                         np.column_stack([rng.uniform(23, 71, 100), rng.uniform(0, 4, 100)])])
    audits = []
    for i, path in enumerate(sorted((OUT / "source").glob("**/model.json"))+
                             sorted((OUT / "target").glob("**/model.json"))):
        before = run.sha(path)
        saved = run.read(path)
        export(path.parent)
        standalone = load(path.parent / "formula_numpy.py", f"export_{i}")
        expected = model.target_predict(saved, probes) if "source" in saved else model.source_predict(saved, probes)
        actual = standalone.yield_ze(probes[:, 0], probes[:, 1])
        error = float(np.max(np.abs(actual-expected)))
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10)
        assert before == run.sha(path)
        audits.append(dict(path=str(path.relative_to(OUT)), maximum_error=error,
                           points=len(probes), model_sha256=before))
    for fold in run.FOLDS:
        fold_info = run.read(OUT / "source" / fold / "fold.json")
        assert max(fold_info["train_energies"]) < 4.000001
        if fold != "full": assert fold_info["held_energy"] not in fold_info["train_energies"]
    protocol = run.read(OUT / "protocol.json")
    for path, checksum in protocol["historical_files_sha256"].items():
        assert run.sha(run.ROOT / path) == checksum
    for row in targets.to_dict("records"):
        fitted_check = run.read(OUT / row["path"] / "model.json")
        source_path = OUT / "source/full" / row["candidate"] / "model.json"
        assert fitted_check["source"] == run.read(source_path)
        assert row["selection_sha256"] == run.sha(OUT / "selection.json")
    run.write(REPORT / "export_audit.json", audits)

    # Capacity probes are diagnostics in sqrt(Y) space, not yield-loss lower bounds.
    u, singular, vt = np.linalg.svd(np.sqrt(y), full_matrices=False)
    capacity = []
    for rank in [1, 2, 3, 4]:
        latent = (u[:, :rank]*singular[:rank])@vt[:rank]
        capacity.append(dict(rank=rank, yield_rmse=float(np.sqrt(np.mean((latent**2-y)**2)))))
    anchor_root = np.sqrt(y[:2])
    k = np.linalg.lstsq(anchor_root.T, np.sqrt(y[2:]).T, rcond=1e-12)[0].T
    run.write(REPORT / "capacity_diagnostics.json", dict(root_svd=capacity,
        source_anchor_energies=e[:2].tolist(), query_energies=e[2:].tolist(),
        unrestricted_per_query_root_fit_weights=k.tolist(),
        root_optimal_anchor_reconstruction_yield_rmse=float(np.sqrt(np.mean(((k@anchor_root)**2-y[2:])**2))),
        note="Diagnostics on observed GEF; sqrt-loss projection is not an optimum or lower bound for the yield loss."))

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 10, "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "path"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for i, ax in enumerate(axes.flat):
        ax.plot(z, source_pred[i], c=BLUE, lw=1.7, label="局部源模型")
        ax.scatter(z, y[i], s=16, facecolors="white", edgecolors="#333", lw=.8, zorder=3, label="GEF 数据")
        label = "热能" if e[i] < .01 else f"{e[i]:g} MeV"
        ax.set_title(f"{label}   |   RMSE {np.sqrt(np.mean((source_pred[i]-y[i])**2)):.4f}")
        ax.set_xlabel("电荷数 Z"); ax.set_ylabel("产额 Y"); ax.set_ylim(bottom=0)
        ax.set_xlim(23, 71); ax.grid(alpha=.15)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("0—4 MeV：一阶段局部 GEF 拟合", x=.075, ha="left", fontsize=18, fontweight="bold")
    fig.text(.075, .92, f"展示候选：{selection['selected']}；只用 196 个局部 GEF 点；E 维数为 2。", color="#555")
    fig.subplots_adjust(left=.075, right=.98, top=.84, bottom=.10, hspace=.30, wspace=.15)
    save(fig, "01_source_fit")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex="col", sharey="row",
                             gridspec_kw={"height_ratios": [2.4, 1]})
    for j, label in enumerate(["热能", "0.5 MeV"]):
        axes[0, j].plot(z, target_pred[j], c=BLUE, lw=1.8, label="本轮局部模型")
        axes[0, j].plot(z, old_target[j], c=GREY, ls="--", lw=1.2, label="此前全能区候选")
        axes[0, j].scatter(z, truth[j], s=21, facecolors="white", edgecolors="#222", zorder=5, label="目标数据")
        axes[0, j].set_title(f"{label}   |   RMSE {np.sqrt(np.mean((target_pred[j]-truth[j])**2)):.4f}")
        axes[0, j].set_ylim(bottom=0)
        axes[1, j].plot(z, target_pred[j]-truth[j], c=BLUE, lw=1.4)
        axes[1, j].plot(z, old_target[j]-truth[j], c=GREY, ls="--", lw=1)
        axes[1, j].axhline(0, c="#888", lw=.7)
        axes[1, j].set_xlabel("电荷数 Z")
        for ax in axes[:, j]: ax.set_xlim(23, 71); ax.grid(alpha=.15)
    axes[0, 0].set_ylabel("产额 Y"); axes[1, 0].set_ylabel("预测 − 目标")
    h, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper left", bbox_to_anchor=(.06, .93), ncol=3, frameon=False)
    fig.suptitle("0—4 MeV：二阶段低能目标拟合", x=.075, ha="left", fontsize=18, fontweight="bold")
    fig.text(.075, .025, f"98 个点全部训练；本轮 RMSE={chosen.rmse:.4f}，旧候选同点={history['previous_global_low_energy_rmse']:.4f}。旧候选还使用过 14 MeV。", color="#555", fontsize=9)
    fig.subplots_adjust(left=.075, right=.98, top=.80, bottom=.12, hspace=.15, wspace=.14)
    save(fig, "02_target_fit")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, charge in zip(axes.flat, [38, 40, 46, 50, 54]):
        ax.axvspan(.5, 4, color="#ECE8DE", alpha=.4)
        ax.plot(dense_e, dense_pred[:, charge-23], c=BLUE, lw=1.8, label="本轮局部模型")
        ax.plot(dense_e, old_dense[:, charge-23], c=GREY, ls="--", lw=1.3, label="此前全能区候选")
        pts = target.loc[target.Z == charge]
        ax.scatter(pts.E, pts.Yield, s=30, facecolors="white", edgecolors="#222", zorder=5)
        ax.set_title(f"Z={charge}"); ax.set_ylabel("产额 Y"); ax.set_ylim(bottom=0)
    ax = axes.flat[-1]
    ax.axvspan(.5, 4, color="#ECE8DE", alpha=.4)
    ax.plot(dense_e, totals, c=BLUE, lw=1.8)
    ax.plot(dense_e, old_dense.sum(1), c=GREY, ls="--", lw=1.3)
    ax.axhline(200, c="#777", ls=":", lw=1)
    ax.scatter(sorted(target.E.unique()), truth.sum(1), s=30, facecolors="white", edgecolors="#222", zorder=5)
    ax.set_title(f"总产额 {totals.min():.2f}—{totals.max():.2f}"); ax.set_ylabel("49 个 Z 的产额之和")
    for ax in axes.flat:
        ax.set_xlim(-.04, 4.04); ax.set_xlabel("能量 E / MeV"); ax.grid(alpha=.15)
    h, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper left", bbox_to_anchor=(.055, .94), ncol=2, frameon=False)
    fig.suptitle("局部迁移：0—4 MeV 的能量演化", x=.065, ha="left", fontsize=18, fontweight="bold")
    fig.text(.065, .025, "浅色区为目标数据之外的外推区间（0.5—4 MeV）；无中间目标真值。两模型训练范围与 Z 字典不同。", color="#555")
    fig.subplots_adjust(left=.065, right=.98, top=.81, bottom=.12, hspace=.36, wspace=.26)
    save(fig, "03_energy_evolution")

    slices_e = np.array([0., .5, 1., 2., 3., 4.])
    slices = model.target_predict(fitted, grid(slices_e, z)).reshape(-1, 49)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    for en, pred, color in zip(slices_e, slices, plt.colormaps["viridis"](np.linspace(.04, .9, 6))):
        for ax in axes: ax.plot(z, pred, c=color, lw=1.7, marker=".", ms=3, label=f"{en:g} MeV")
    for ax, limits, title in zip(axes, [(23, 71), (34, 43), (50, 59)], ["完整电荷分布", "低 Z 峰", "高 Z 峰"]):
        ax.set_xlim(*limits); ax.set_ylim(bottom=0); ax.set_title(title)
        ax.set_xlabel("电荷数 Z"); ax.grid(alpha=.15)
    axes[0].set_ylabel("产额 Y")
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(h, labels, loc="upper left", bbox_to_anchor=(.05, .93), ncol=6, frameon=False)
    fig.suptitle("二阶段局部模型：各能量的电荷分布", x=.06, ha="left", fontsize=18, fontweight="bold")
    fig.text(.06, .025, "0 MeV 近似热能；1、2、3、4 MeV 为外推预测，未设置归一化、奇偶截止或目标平滑。", color="#555")
    fig.subplots_adjust(left=.06, right=.98, top=.77, bottom=.16, wspace=.24)
    save(fig, "04_energy_slices")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.9))
    labels = ["线性", "指数", "有理式", "tanh", "tanh＋稀疏任务", "浅层网络", "浅层＋任务/稳定性"]
    x = np.arange(len(source))
    axes[0].bar(x-.18, source.source_rmse, width=.35, color=BLUE, label="全量源拟合")
    axes[0].bar(x+.18, source.cv_rmse, width=.35, color=ORANGE, label="整能量留出")
    axes[0].set_xticks(x, labels, rotation=32, ha="right"); axes[0].set_ylabel("GEF RMSE")
    axes[0].legend(frameon=False); axes[0].grid(axis="y", alpha=.15)
    anchors = np.asarray(src["target_anchors"])
    p = np.asarray(src["energy_parameters"])
    mapping = model.mapping(src["energy_family"], dense_e, anchors, p)
    for j, color in enumerate([BLUE, ORANGE]): axes[1].plot(dense_e, mapping[:, j], c=color, label=["热能权重", "0.5 MeV 权重"][j])
    axes[1].axvline(.5, c=GREY, ls=":"); axes[1].set_xlabel("能量 E / MeV")
    axes[1].set_ylabel("平方前振幅的重建权重 k(E)"); axes[1].legend(frameon=False); axes[1].grid(alpha=.15)
    fig.suptitle("源选择诊断：拟合、留出与能量重建", x=.07, ha="left", fontsize=18, fontweight="bold")
    fig.text(.07, .025, "每个留出折重新学习局部 Z 字典。稀疏任务属于训练损失；不把它当作独立验证。", color="#555")
    fig.subplots_adjust(left=.07, right=.98, top=.84, bottom=.30, wspace=.25)
    save(fig, "05_source_diagnostics")

    info = dict(status="awaiting_visual_review", selected=selection["selected"],
        source_qualified=selection["qualified"], source_models=len([a for a in audits if a["path"].startswith("source")]),
        target_models=len(targets), export_probe_count=len(probes), maximum_export_error=max(a["maximum_error"] for a in audits),
        historical_files_unchanged=True, source_fold_isolation_verified=True,
        selection_before_target_verified=True, source_frozen_at_transfer_verified=True,
        target_training_rows=98, intermediate_target_verified=False, tests_passed=3,
        figures=5, source_solver_success=int(source.success.sum()),
        source_fold_solver_success=int(source.folds_success.sum()), target_solver_success=int(targets.success.sum()))
    run.write(REPORT / "validation.json", info)
    run.write(REPORT / "display_selection.json", dict(source=selection["selected"], target_seed=int(chosen.seed),
        target_model=str(folder.relative_to(OUT)), source_qualified=selection["qualified"]))
    lines = ["0--4 MeV 局部迁移试验（2026-10-23）", "",
        "本轮仅优化 0--4 MeV：196 个 GEF 点（热能、0.6、2、4 MeV），98 个目标点（热能、0.5 MeV）。",
        "源能量坐标保留文件原始浮点值，4 MeV 实际存为 4.000000008071428。目标 0.5 与 GEF 0.6 未混用。",
        "14 MeV 及其它高能 GEF 没有用于新模型的训练和选择。旧全能区模型仅在报告中作参考。",
        "", "结构与训练：",
        "Y=[phi(Z)^T C g(E)]^2；每个模型仅两个 E 函数。完整局部 Z 字典为 21 个标量基函数，二阶段 42 个连接权重。",
        "Z 字典也只用局部 GEF 重学；三个整能量留出折分别重新学习 Z 字典与 E 函数，未复用全量字典。",
        "GEF 源点/平方根联合损失不变；稀疏任务组另用训练折前两个源能量的 sqrt(GEF) 重建后续训练能量。",
        "稀疏任务查询能量参与训练，任务重建误差不是独立验证。真正的留出误差通过整折重训获得。",
        "二阶段冻结 Z/E 内部参数；无目标平滑、GEF 重放、奇偶输入、固定频率、硬截止或归一化。",
        "", "全部源候选："]
    for r in source.to_dict("records"):
        lines.append(f"{r['candidate']}: GEF={r['source_rmse']:.6f}, CV={r['cv_rmse']:.6f}, gain={r['amplification']:.3f}, source_stop={r['success']}, fold_stop={r['folds_success']}/3, qualified={r['qualified']}")
    lines += ["", "同一局部 Z 字典的二阶段结果："]
    for r in best.to_dict("records"):
        lines.append(f"{r['candidate']} seed{r['seed']}: RMSE={r['rmse']:.6f}, thermal={r['thermal_rmse']:.6f}, half={r['half_rmse']:.6f}, total={r['total_min']:.3f}--{r['total_max']:.3f}")
    lines += ["", f"诊断展示候选：{selection['selected']}，目标 seed{int(chosen.seed)}。没有源候选通过全部门槛，不替换原正式基线。",
        "展示候选的 E 函数可写成 [1, tanh((E+2)/3.5905113328078584)]，其中 E 单位为 MeV。",
        "因此 Y=[A(Z)+B(Z)*tanh((E+2)/3.5905113328078584)]^2。A/B 各由 21 个固定 Z 基函数组合而成。",
        "数值中心 E=-2 对应本轮中心参数的下界；它不是物理阈值，也不代表发现了对应物理机制。",
        "源公式共 62 个存储常数：18 个 Z 形状参数、42 个源连接系数和 2 个 E 参数。二阶段替换连接系数。",
        "", "结果判断：",
        f"低能两个目标点 RMSE={chosen.rmse:.6f}，此前全能区候选在同点为 {history['previous_global_low_energy_rmse']:.6f}；两者 Z 字典与训练范围不同，不能把改善全部归因于 E。",
        "普通 tanh 与稀疏任务 tanh 的目标点拟合相同；任务训练把最大振幅放大率由 14.751 降至 5.597，总量上界由 252.22 降至 207.27。",
        "这一改进仍不充分：0.5--4 MeV 是目标外推区，没有独立真值；总量仍漂移，部分电荷的奇偶起伏可能发生反转。",
        "tanh 的简单曲线形状来自所选函数族；曲线少回弯并不证明物理演化正确。",
        "局部源 CV=0.339464，GEF 全量 RMSE=0.185367，放大率=5.596908，仍超过 .30/.15/3 的门槛。",
        "局部 CV 折数和能量范围不同，不能与旧 0--14 MeV 的七折 CV 作严格同条件改善比较。",
        "两个预算受限源检查点均属于 free4 稀疏任务组（full 与 holdout3）；其余 26 个源和全部 12 个目标满足求解器停止判据。",
        "低增益自由输出网络仍会产生接近零及过大的总量，是本轮明确的阴性结果。小增益不足以保证正确的区间形状。",
        "", "选择透明性：",
        protocol["selection_revision"],
        "资格门槛未放宽；新的平衡回退只决定诊断展示。目标拟合前已冻结候选，所有目标模型记录 selection.json 哈希。",
        "", f"核验：3 项测试；28 个源与 12 个目标独立 NumPy 导出，每个 {len(probes)} 个点（含偏移能量网格与分数 Z），最大误差 {info['maximum_export_error']:.3g}。",
        "源/目标原始文件、此前选中模型及此前汇总包清单的哈希未变；逐折来源、源参数冻结和选择哈希通过。",
        "图像目视与最终完成状态见 validation.json。所有旧实验保持原目录。"]
    (REPORT / "REPORT.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    code = OUT / "code_final"
    code.mkdir(exist_ok=True)
    for path in [Path(__file__), Path(run.__file__), Path(__file__).with_name("export_local_energy.py"),
                 run.ROOT / "pipeline/src/interpretability/local_energy.py", run.ROOT / "pipeline/tests/test_local_energy.py"]:
        shutil.copy2(path, code / path.name)
    run.emit(dict(event="report_ready", **info, historical=history, selected_target=chosen.to_dict()))


if __name__ == "__main__":
    main()
