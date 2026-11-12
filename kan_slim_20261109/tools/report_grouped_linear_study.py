"""Audit and compare the restored grouped formula with identity output."""
from pathlib import Path
import importlib.util
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[name] = "1"
sys.path.insert(0, str(ROOT / "pipeline/src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run_grouped_linear_study as run
from interpretability.grouped_linear_transfer import LinearGroupedReadout
from interpretability.grouped_product_transfer import GroupedReadout, grid, design
from interpretability.product_symbolic import matrix
from interpretability.frozen_product_transfer import digest

BASE = run.BASE
FROZEN = BASE / "grouped_linear_transfer_20261023_01"
REFIT = BASE / "grouped_linear_recalibrated_20261023_01"
REPORT = BASE / "grouped_linear_summary_20261023_01"
KEY = "grouped/smooth_1e-06"
BLUE, ORANGE, GREY, TEAL = "#176F99", "#D37822", "#777F88", "#299486"
CASES = [("old", "旧版：外层平方", GREY, "--"),
         ("frozen", "直接去平方", ORANGE, ":"),
         ("refit", "重拟合源组合后直接相加", BLUE, "-")]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(fig, name):
    for extension in ["png", "svg"]:
        fig.savefig(REPORT / f"{name}.{extension}", dpi=160, facecolor="white")
    plt.close(fig)


def finish(fig, title, caption, legend_ax=None, top=.79, bottom=.12):
    fig.suptitle(title, x=.07, ha="left", fontsize=19, fontweight="bold")
    if legend_ax is not None:
        handles, labels = legend_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.065, .935),
                   ncol=4, frameon=False, fontsize=10)
    fig.text(.07, .025, caption, color="#555", fontsize=10)
    fig.subplots_adjust(top=top, bottom=bottom, left=.07, right=.98, hspace=.4, wspace=.25)


def main():
    REPORT.mkdir(exist_ok=True)
    target = pd.read_csv(REFIT / "target.csv", float_precision="round_trip").sort_values(["E", "Z"])
    source = pd.read_csv(REFIT / "source.csv", float_precision="round_trip").sort_values(["E", "Z"])
    ze, y = target[["Z", "E"]].to_numpy(), target.Yield.to_numpy()
    z, energies = np.arange(23, 72), np.linspace(0, 14, 561)
    dense = grid(energies, z)
    old_path = run.OLD / "grouped/smooth_1e-06/start2/model.json"
    old_saved = run.read(old_path)
    models = {"old": GroupedReadout.from_export(old_saved),
              "frozen": LinearGroupedReadout.from_export(run.read(FROZEN / KEY / "model.json")),
              "refit": LinearGroupedReadout.from_export(run.read(REFIT / KEY / "model.json"))}
    predictions = {k: m(ze) for k, m in models.items()}
    curves = {k: m(dense).reshape(-1, 49) for k, m in models.items()}
    comparison = []
    for key, label, _, _ in CASES:
        values, prediction = curves[key], predictions[key]
        row = dict(case=key, label=label, rmse=float(np.sqrt(np.mean((prediction-y)**2))),
                   total_min=float(values.sum(1).min()), total_max=float(values.sum(1).max()),
                   minimum_yield=float(values.min()), negative_points=int((values < -1e-8).sum()),
                   evaluated_integer_points=values.size)
        for en, name in zip(sorted(target.E.unique()), ["thermal", "half", "fourteen"]):
            mask = target.E.to_numpy() == en
            row["rmse_"+name] = float(np.sqrt(np.mean((prediction[mask]-y[mask])**2)))
        comparison.append(row)
    pd.DataFrame(comparison).to_csv(REPORT / "comparison.csv", index=False)
    scores = pd.concat([pd.read_csv(folder / "scores.csv").assign(source_variant=name)
                        for name, folder in [("frozen", FROZEN), ("refit", REFIT)]], ignore_index=True)
    scores.to_csv(REPORT / "all_12_targets.csv", index=False)

    # Check all 12 target fits and all four GEF capacity probes independently.
    rng = np.random.default_rng(20261023)
    probes = np.vstack([dense, np.column_stack([rng.uniform(23, 71, 200), rng.uniform(0, 14, 200)])])
    audits, normal_residuals = [], []
    for folder in [FROZEN, REFIT]:
        protocol = run.read(folder / "protocol.json")
        for path, checksum in protocol["historical_sha256"].items():
            assert run.sha(ROOT / path) == checksum
        for i, path in enumerate(sorted(folder.glob("**/model.json"))):
            checksum = run.sha(path)
            saved = run.read(path)
            fitted = LinearGroupedReadout.from_export(saved)
            assert digest(fitted.spec) == protocol["source_digest"]
            module = load(path.with_name("formula_numpy.py"), f"audit_{folder.name}_{i}")
            expected = fitted(probes)
            actual = module.yield_ze(probes[:, 0], probes[:, 1])
            rest, osc = module.components_ze(probes[:, 0], probes[:, 1])
            np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-10)
            np.testing.assert_allclose(rest+osc, expected, atol=1e-9, rtol=1e-10)
            assert checksum == run.sha(path) and np.isfinite(expected).all()
            info = run.read(path.with_name("fit_info.json"))
            normal_residuals.append(info["normal_equation_max_abs"])
            audits.append(dict(path=str(path.relative_to(BASE)), points=len(probes),
                               export_max_error=float(np.abs(actual-expected).max()),
                               component_sum_max_error=float(np.abs(rest+osc-expected).max()),
                               model_sha256=checksum, source_digest_unchanged=True))
    run.write(REPORT / "export_audit.json", audits)
    original = run.read(REFIT / "original_source.json")
    calibrated = run.read(REFIT / "frozen_source.json")
    assert original == old_saved["source_formula"]
    assert original["z"] == calibrated["z"] and original["e"] == calibrated["e"]
    preserved_count = run.preserved(run.read(BASE / "stage1_product_preserved_20261020_01/archive_manifest.json"))

    # Source capacity diagnostics distinguish fixed-atom mismatch from rank budget.
    table = source.pivot(index="E", columns="Z", values="Yield").sort_index()
    source_y = table.to_numpy()
    phi = matrix(original["z"], (z-47)/24)
    uz, sz, _ = np.linalg.svd(phi, full_matrices=False)
    uz = uz[:, sz > sz[0]*1e-11]
    z_projection = (uz@uz.T@source_y.T).T
    u, singular, vt = np.linalg.svd(source_y, full_matrices=False)
    unrestricted = (u[:, :4]*singular[:4])@vt[:4]
    old_source = GroupedReadout(original)
    direct_source = LinearGroupedReadout(calibrated, np.vstack([np.eye(4), np.eye(4)]))
    source_ze = source[["Z", "E"]].to_numpy()
    old_source_rmse = float(np.sqrt(np.mean((old_source(source_ze)-source.Yield.to_numpy())**2)))
    calibration = run.read(REFIT / "source_calibration.json")
    diagnostic = dict(original_squared_source_rmse=old_source_rmse,
        direct_source_rmse=calibration["source_rmse"],
        fixed_z_atom_full_rank_projection_rmse=float(np.sqrt(np.mean((z_projection-source_y)**2))),
        unrestricted_direct_rank4_rmse=float(np.sqrt(np.mean((unrestricted-source_y)**2))),
        note="Projection is a yield-space lower bound when original Z atom shapes stay fixed, even allowing arbitrary energy coefficients. Rank-4 SVD is a separate unrestricted sampled-matrix diagnostic, not a transferable formula.")
    run.write(REPORT / "source_capacity_diagnostics.json", diagnostic)
    null_info = run.read(REFIT / KEY / "null_probe.json")
    null = np.asarray(null_info["weights"]).ravel()
    null_dense = design(calibrated, dense, (4, 6, 12), "grouped")@null
    null_anchor = design(calibrated, ze, (4, 6, 12), "grouped")@null
    assert np.abs(null_anchor).max() < 1e-8
    run.write(REPORT / "null_diagnostic.json", dict(anchor_max_abs=float(np.abs(null_anchor).max()),
        domain_rms_561=float(np.sqrt(np.mean(null_dense**2))),
        target_invisible_directions=8, meaning="Exact anchor invisibility, nonzero interior; sensitivity direction, not a confidence interval"))

    rest, osc = models["refit"].components(dense)
    rest, osc = rest.reshape(-1, 49), osc.reshape(-1, 49)
    osc_rms = np.sqrt(np.mean(osc**2, axis=1))
    pd.DataFrame(dict(E=energies, total=curves["refit"].sum(1),
                     other_rms=np.sqrt(np.mean(rest**2, axis=1)), odd_even_candidate_rms=osc_rms,
                     minimum_yield=curves["refit"].min(1))).to_csv(REPORT / "component_energy.csv", index=False)
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 10, "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "path"})

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="col", gridspec_kw={"height_ratios": [2.2, 1]})
    for j, energy in enumerate(sorted(target.E.unique())):
        mask = target.E.to_numpy() == energy
        for key, label, color, style in CASES:
            axes[0, j].plot(z, predictions[key][mask], c=color, ls=style, lw=1.6, label=label)
            axes[1, j].plot(z, predictions[key][mask]-y[mask], c=color, ls=style, lw=1.3)
        axes[0, j].scatter(z, y[mask], s=19, facecolors="white", edgecolors="#222", lw=.8, zorder=5, label="目标数据")
        axes[0, j].set_title("热中子" if energy < .01 else f"{energy:g} MeV")
        axes[0, j].set_ylim(-2.6, 22)
        axes[1, j].axhline(0, c="#999", lw=.7)
        axes[1, j].set_xlabel("电荷数 Z")
        for ax in axes[:, j]:
            ax.set_xlim(23, 71); ax.grid(alpha=.15)
    axes[0, 0].set_ylabel("电荷产额 Y"); axes[1, 0].set_ylabel("预测 − 目标")
    finish(fig, "恢复旧版分组结构：去掉外层平方后的目标点拟合",
           "三组均展示 λ=1e-6；147 点全部参与训练。总体 RMSE：旧版 0.4644 / 直接去平方 1.1418 / 重拟合源组合 0.6834。", axes[0, 0])
    save(fig, "01_target_fit")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, charge in zip(axes.flat, [38, 40, 46, 50, 54, 56]):
        for key, label, color, style in CASES:
            ax.plot(energies, curves[key][:, charge-23], c=color, ls=style, lw=1.7, label=label)
        points = target.loc[target.Z == charge]
        ax.scatter(points.E, points.Yield, s=25, facecolors="white", edgecolors="#222", zorder=5, label="目标数据")
        ax.axhline(0, c="#bbb", lw=.6)
        ax.set_title(f"Z = {charge}"); ax.set_xlabel("能量 E / MeV"); ax.set_ylabel("电荷产额 Y")
        ax.set_xlim(-.2, 14.2); ax.grid(alpha=.15)
    finish(fig, "0—14 MeV 能量演化：源组合重拟合仍有明显漂移",
           "仅三个目标能量点有标签；中间曲线是模型预测。图中保留所有负值，未裁剪或归一化。", axes.flat[0])
    save(fig, "02_energy_evolution")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    slices = [0., .5, 2., 6., 10., 14.]
    for ax, energy in zip(axes.flat, slices):
        index = int(round(energy/.025))
        ax.plot(z, rest[index], c=TEAL, lw=1.6, label="其他项贡献")
        ax.plot(z, osc[index], c=ORANGE, lw=1.6, label="奇偶候选组贡献")
        ax.plot(z, curves["refit"][index], c=BLUE, lw=1.6, label="两组相加：总产额")
        ax.axhline(0, c="#888", lw=.7)
        ax.set_title(f"E = {energy:g} MeV"); ax.set_xlabel("电荷数 Z"); ax.set_ylabel("有符号产额贡献")
        ax.set_xlim(23, 71); ax.grid(alpha=.15)
    finish(fig, "直接相加模型：奇偶候选组与其他项分开加权",
           "展示重拟合源组合后的模型；两组可正可负，精确相加。候选组为旧版 z4/z6/z12，并非唯一的物理奇偶分解。", axes.flat[0])
    save(fig, "03_components")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for key, label, color, style in CASES:
        axes[0, 0].plot(energies, curves[key].sum(1), c=color, ls=style, lw=1.7, label=label)
        axes[0, 1].plot(energies, curves[key].min(1), c=color, ls=style, lw=1.7)
    axes[0, 0].axhline(200, c="#999", lw=.8, ls=":")
    axes[0, 0].set_title("总产额：未施加归一化"); axes[0, 0].set_ylabel("49 个 Z 的产额之和")
    axes[0, 1].axhline(0, c="#999", lw=.8); axes[0, 1].set_title("每个能量的最小产额")
    axes[0, 1].set_ylabel("min_Z Y")
    axes[1, 0].plot(energies, osc_rms, c=ORANGE, lw=2)
    axes[1, 0].set_title("重拟合模型：奇偶候选组 RMS"); axes[1, 0].set_ylabel("产额贡献 RMS")
    for smoothing, style in [(0., ":"), (1e-6, "-"), (1e-5, "--")]:
        fitted = LinearGroupedReadout.from_export(run.read(REFIT / f"grouped/smooth_{smoothing:g}/model.json"))
        axes[1, 1].plot(energies, fitted(dense).reshape(-1, 49).sum(1), ls=style, lw=1.7, label=f"λ = {smoothing:g}")
    axes[1, 1].set_title("重拟合模型：平滑强度敏感性"); axes[1, 1].set_ylabel("总产额")
    axes[1, 1].legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.set_xlabel("能量 E / MeV"); ax.set_xlim(0, 14); ax.grid(alpha=.15)
    finish(fig, "点拟合以外的检查：负产额、总量和候选组演化",
           "候选组 RMS 不是奇偶效应的唯一物理度量。即使加平滑，原有 8 个标签不可见方向仍只能由先验决定。", axes[0, 0])
    save(fig, "04_diagnostics")

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, sharey=True)
    source_e = table.index.to_numpy()
    sp = old_source(grid(source_e)).reshape(-1, 49)
    rp = direct_source(grid(source_e)).reshape(-1, 49)
    for i, ax in enumerate(axes.flat):
        ax.plot(z, sp[i], c=GREY, ls="--", lw=1.4, label="原一阶段：平方输出")
        ax.plot(z, rp[i], c=BLUE, lw=1.5, label="只重拟合组合：直接产额")
        ax.scatter(z, source_y[i], s=14, facecolors="white", edgecolors="#333", lw=.7, label="GEF 数据")
        ax.set_title("热能" if source_e[i] < .01 else f"{source_e[i]:g} MeV")
        ax.axhline(0, c="#aaa", lw=.6); ax.set_xlim(23, 71); ax.set_ylim(-1.8, 22)
        ax.set_xlabel("电荷数 Z"); ax.set_ylabel("产额 Y"); ax.grid(alpha=.15)
    finish(fig, "一阶段对照：保留原子形状，仅重拟合组合系数",
           f"441 个 GEF 点：原模型 RMSE {old_source_rmse:.4f}，直接产额 {calibration['source_rmse']:.4f}。此处未重新搜索或优化原子形状。", axes.flat[0], top=.84, bottom=.09)
    save(fig, "05_source_fit")

    lines = ["恢复 0—14 MeV 分组 Z/E 结构，去掉外层平方｜2026-10-23", "",
        "用户指定的是旧 grouped_product 版本：Z 25 个、E 11 个标量基础函数，各组合为四维；21 基函数属于后来的简化版本。",
        "原式 Y=[f_rest^T W_rest g + f_osc^T W_osc g]^2。新式 Y=f_rest^T W_rest g + f_osc^T W_osc g。",
        "去掉的是输出外层平方及 sqrt(Y) 拟合分支，数据误差仍用普通 MSE。两组均为 4x4 权重，32 个目标参数。",
        "奇偶候选组沿用 z4/z6/z12 的完整 sin/cos 原子对；贡献有符号且可加，不是唯一物理归因。", "",
        "完成两组实验：A 原 187 常数全冻结；B 只在 GEF 上重拟合 144 个组合系数，原 43 个原子形状常数及所有函数类型固定。",
        "B 是 A 结果不足后的诊断对照，并非事先独立选出的合格源模型。未加入基础项、奇偶输入、截止、正性变换、裁剪或归一化。",
        "每组共享/分组 x 平滑 0/1e-6/1e-5，共 12 个目标模型和 4 个源容量探针；线性最小二乘全局求解，无迭代或起点挑选。",
        "全部 147 个目标标签参与训练，没有目标留出和中间目标真值。主图预先沿用旧版弱平滑 1e-6。",
        "旧平方版还含 sqrt(Y) 辅助损失，因此历史对照同时改变了输出映射和训练目标，不能将差异只归因于一个因素。", "",
        "主图设置（RMSE 为训练误差；范围基于 E=0:0.025:14、Z=23:71）："]
    for row in comparison:
        lines.append(f"{row['label']}: RMSE={row['rmse']:.8f}; 热/0.5/14={row['rmse_thermal']:.8f}/{row['rmse_half']:.8f}/{row['rmse_fourteen']:.8f}; 总量={row['total_min']:.6f}--{row['total_max']:.6f}; minY={row['minimum_yield']:.6f}; 负值={row['negative_points']}/{row['evaluated_integer_points']}")
    lines += ["", "源端诊断：", json.dumps(diagnostic, ensure_ascii=False, indent=2),
        f"条件式留一能量重拟合 RMSE={calibration['conditional_mixing_cv_rmse']:.6f}。原子形状继承全 GEF 拟合，因此不是独立的全流程交叉验证。",
        "11 维 E 原字典在 9 个源能量上仍有 2 个不可见方向。源组合重拟合取 281 能量网格最小 RMS 代表，这只是数值约定。",
        "目标仍为四维 E/三个能量，分组目标设计秩 24/32，留下 8 个不可见方向。无平滑取 29 能量网格最小 RMS 解；有平滑由显式曲率先验选解。",
        f"已构造单位网格 RMS 的不可见扰动：目标锚点最大变化 {np.abs(null_anchor).max():.3g}，区间不为零。平滑并没有增加观测信息。", "",
        f"新模型奇偶候选组 RMS: E=0: {osc_rms[0]:.6f}, E=0.5: {osc_rms[20]:.6f}, E=14: {osc_rms[-1]:.6f}。这与旧版平方前振幅单位不同，不能直接横比。",
        "结论：在旧固定基础项内，本轮去平方及只重拟合组合的方案均不足以同时改善点拟合和中间演化；不能替代原基线。",
        "固定形状的产额空间容量不足是本轮限制之一；没有据此证明所有直接产额模型都不可行。重新学习原子形状属于后续另一个实验，本轮未执行。", "",
        "数值核验：4 项测试通过；16 个直接产额模型分别在 27689 点进行独立导出、重载、源摘要、可加分解检查；原87个文件及其备份哈希不变。",
        f"最大正规方程残差={max(normal_residuals):.3g}；求解结束，无在途作业。五幅图待人工视觉核验记录。",
        "完整参数在两个 run 目录的 model.json，独立运行入口 formula_numpy.py，完整12设置见 all_12_targets.csv。"]
    (REPORT / "REPORT.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    validation = dict(tests_passed=4, direct_models=16, target_models=12, source_capacity_probes=4,
        export_points_per_model=len(probes), export_max_error=max(x["export_max_error"] for x in audits),
        component_sum_max_error=max(x["component_sum_max_error"] for x in audits),
        max_normal_equation_residual=max(normal_residuals), preserved_source_files=preserved_count,
        original_and_backup_unchanged=True, atom_shapes_unchanged=True,
        historical_files_unchanged=True, target_design_rank=24, target_parameters=32,
        plots_rendered=5, plots_visually_reviewed=False)
    run.write(REPORT / "validation.json", validation)
    run.write(REPORT / "completion.json", dict(status="awaiting_visual_review", active_jobs=0,
        scientific_goal_achieved=False, baseline_replaced=False,
        main_display=str((REFIT / KEY).relative_to(ROOT))))
    code = REPORT / "code"
    code.mkdir(exist_ok=True)
    for path in [Path(__file__), ROOT / "tools/run_grouped_linear_study.py", ROOT / "tools/export_grouped_linear.py",
                 ROOT / "pipeline/src/interpretability/grouped_linear_transfer.py",
                 ROOT / "pipeline/tests/test_grouped_linear_transfer.py"]:
        shutil.copy2(path, code / path.name)
    run.emit(dict(report=str(REPORT), comparison=comparison, source_diagnostic=diagnostic, validation=validation))


if __name__ == "__main__":
    main()
