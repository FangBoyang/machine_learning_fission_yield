"""Compare all starts without disguising the point-only interpolation failure."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import numpy as np
import pandas as pd

from report_stage2_product_transfer import ROOT, BASE, COLORS, ECURVES, plt, grid
from interpretability.mixed_product_transfer import numpy_predict
from interpretability.frozen_product_transfer import predict_numpy


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def run(args):
    folder, out = BASE/args.run_id, BASE/args.output
    out.mkdir(parents=True, exist_ok=False)
    protocol = read(folder/"protocol.json")
    assert protocol["status"] in ["training_complete", "complete"]
    scores = pd.read_csv(folder/"scores.csv")
    target = pd.read_csv(folder/"target.csv", float_precision="round_trip")
    selected = read(folder/"selected_starts.json")
    dense_frame = pd.read_csv(folder/"dense_predictions.csv", float_precision="round_trip")
    fits_frame = pd.read_csv(folder/"target_predictions.csv", float_precision="round_trip")
    target.to_csv(out/"target.csv", index=False)
    scores.to_csv(out/"all_starts.csv", index=False)
    cases = ["smooth_0", "smooth_1e-06", "smooth_1e-05"]
    labels = ["混合边：仅目标点", "混合边：能量平滑 λ=0.000001", "混合边：能量平滑 λ=0.00001"]
    ze = target[["Z", "E"]].to_numpy()
    dense_e = np.linspace(0, 14, 281)
    dx = grid(dense_e)
    qx = grid(ECURVES)
    z = np.arange(23, 72)
    old_path = BASE/"stage2_product_transfer_regularized_20261020_01/anchor_0.001/seed0/model.json"
    old = read(old_path)
    old_curve = predict_numpy(old["source_formula"], old["external_weights"], qx).reshape(-1, 49)
    old_dense = predict_numpy(old["source_formula"], old["external_weights"], dx).reshape(-1, 49)
    old_fit = predict_numpy(old["source_formula"], old["external_weights"], ze)
    old_free = read(BASE/"stage2_product_transfer_20261020_02/unanchored/seed2/model.json")
    old_free_fit = predict_numpy(old_free["source_formula"], old_free["external_weights"], ze)
    old_free_dense = predict_numpy(old_free["source_formula"], old_free["external_weights"], dx).reshape(-1, 49)
    rows = [
        dict(case="old_unanchored", label="旧固定GEF，无回拉",
             rmse=float(np.sqrt(np.mean((old_free_fit-target.Yield)**2))),
             total_min=float(old_free_dense.sum(1).min()), total_max=float(old_free_dense.sum(1).max())),
        dict(case="old_anchored", label="上一版展示：固定GEF加权重回拉",
             rmse=float(np.sqrt(np.mean((old_fit-target.Yield)**2))),
             total_min=float(old_dense.sum(1).min()), total_max=float(old_dense.sum(1).max()))
    ]
    predictions, bands, curves, curve_bands, fit_values = {}, {}, {}, {}, {}
    restart_rows = []
    for key, label in zip(cases, labels):
        choice = selected[key]
        obj = read(folder/choice/"model.json")
        best = scores.loc[scores.model == choice].iloc[0]
        group = scores.loc[scores.model.str.startswith(key+"/")]
        arr, fc, cc = [], [], []
        for name in group.model:
            dd = dense_frame.loc[dense_frame.model == name].sort_values(["E", "Z"]).prediction.to_numpy().reshape(-1, 49)
            ff = fits_frame.loc[fits_frame.model == name].sort_values(["E", "Z"]).prediction.to_numpy()
            arr.append(dd); fc.append(ff)
            model = read(folder/name/"model.json")
            cc.append(numpy_predict(model["source_formula"], model["parameters"], qx).reshape(-1, 49))
            restart_rows.append(dict(case=key, model=name,
                                     total_min=float(dd.sum(1).min()), total_max=float(dd.sum(1).max()),
                                     rmse=float(np.sqrt(np.mean((ff-target.Yield)**2)))))
        bands[key] = np.stack(arr)
        curve_bands[key] = np.stack(cc)
        predictions[key] = numpy_predict(obj["source_formula"], obj["parameters"], dx).reshape(-1, 49)
        curves[key] = numpy_predict(obj["source_formula"], obj["parameters"], qx).reshape(-1, 49)
        fit_values[key] = numpy_predict(obj["source_formula"], obj["parameters"], ze)
        row = dict(case=key, label=label, selected_model=choice,
                   rmse=float(best.rmse), total_min=float(best.total_min), total_max=float(best.total_max),
                   restart_rmse_min=float(group.rmse.min()), restart_rmse_max=float(group.rmse.max()),
                   all_starts_total_min=float(group.total_min.min()), all_starts_total_max=float(group.total_max.max()),
                   converged_starts=int(group.success.sum()), selected_converged=bool(best.success))
        for energy, ename in zip(sorted(target.E.unique()), ["thermal", "half", "fourteen"]):
            mask = target.E == energy
            row["rmse_"+ename] = float(np.sqrt(np.mean((fit_values[key][mask]-target.Yield[mask])**2)))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/"summary.csv", index=False)
    pd.DataFrame(restart_rows).to_csv(out/"restart_ranges.csv", index=False)
    # Display ordinary-scale results on common axes. The divergent point-only
    # case gets a clearly declared independent full-range axis, with no clipping.
    normal_keys = ["smooth_1e-06", "smooth_1e-05"]
    ymax = max(target.Yield.max(), old_curve.max(), *(curve_bands[k].max() for k in normal_keys))*1.08
    valleymax = max(old_curve[:, 20:27].max(), *(curve_bands[k][:, :, 20:27].max() for k in normal_keys))*1.09
    panels = [("old_anchored", "上一版：固定GEF，加权重回拉", old_curve, None)]
    panels += [(key, label, curves[key], curve_bands[key]) for key, label in zip(cases, labels)]
    for index, (key, label, values, envelope) in enumerate(panels, 1):
        row = summary.loc[summary.case == key].iloc[0]
        fig, axes = plt.subplots(1, 2, figsize=(15, 7.1),
                                gridspec_kw={"width_ratios": [3.2, 1], "wspace": .18})
        for j, (energy, color) in enumerate(zip(ECURVES, COLORS)):
            caption = "0 MeV（近似热中子）" if energy == 0 else f"{energy} MeV"
            for ax in axes:
                if envelope is not None:
                    ax.fill_between(z, envelope[:, j].min(0), envelope[:, j].max(0),
                                    color=color, alpha=.10, lw=0)
                ax.plot(z, values[j], c=color, lw=1.9,
                        ls="--" if energy in [0, 14] else "-", label=caption)
                ax.grid(alpha=.15); ax.set_xlabel("电荷数 Z")
        axes[0].set_xlim(23, 71)
        axes[0].set_ylabel("电荷产额（恢复上游单位）")
        axes[1].set_xlim(43, 49); axes[1].set_title("谷区放大", fontsize=12)
        if key == "smooth_0":
            axes[0].set_ylim(0, envelope.max()*1.08)
            axes[1].set_ylim(0, envelope[:, :, 20:27].max()*1.09)
            axis_note = "中间能量失稳；本图纵轴按完整预测范围展示"
        else:
            axes[0].set_ylim(-.1, ymax); axes[1].set_ylim(-.03, valleymax)
            axis_note = "A、C、D图采用相同纵轴范围"
        fig.suptitle(f"{chr(64+index)}｜{label}", x=.08, ha="left",
                     y=.98, fontsize=19, fontweight="bold")
        fig.text(.08, .91, f"训练 RMSE={row.rmse:.4f}；所示起点全能总量 {row.total_min:.2f}—{row.total_max:.2f}。{axis_note}",
                 color="#555", fontsize=11)
        handles, captions = axes[0].get_legend_handles_labels()
        fig.legend(handles, captions, loc="upper left", bbox_to_anchor=(.075, .89),
                   ncol=4, frameon=False, fontsize=11)
        foot = "实线：训练目标最低的起点；浅带：3个不同起点的范围，并非置信区间。" if envelope is not None else "历史固定GEF试验的原样对照；本轮未重新训练它。"
        fig.text(.08, .058, foot, color="#555")
        fig.text(.08, .024, "训练仅用热中子、0.5、14 MeV共147点；未强制归一化、奇偶截止或能量单调；中间能量无独立真值。", color="#555")
        fig.subplots_adjust(top=.70, bottom=.18, left=.08, right=.98)
        fig.savefig(out/f"0{index}_{key}_every2MeV.png", dpi=160); plt.close(fig)

    illustrated = "smooth_1e-06"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.7), sharey=True)
    for ax, energy in zip(axes, sorted(target.E.unique())):
        mask = target.E == energy
        ax.plot(z, old_fit[mask], c="#d98228", ls="--", lw=1.7, label="上一版展示")
        ax.plot(z, fit_values[illustrated][mask], c="#286bb1", lw=1.9, label="混合边 + 弱能量平滑")
        ax.scatter(z, target.Yield[mask], s=22, facecolor="white", edgecolor="#222",
                   lw=.9, zorder=5, label="目标数据")
        ax.set_title("热中子" if energy < .01 else f"{energy:g} MeV")
        ax.set_xlim(28, 64); ax.set_ylim(-.1, ymax); ax.grid(alpha=.15)
        ax.set_xlabel("电荷数 Z")
    axes[0].set_ylabel("电荷产额（恢复上游单位）")
    fig.suptitle("三个训练能量：目标数据与新旧拟合", x=.06, ha="left", fontsize=20, fontweight="bold")
    handles, labels_fit = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_fit, loc="upper left", bbox_to_anchor=(.055, .91),
               ncol=3, frameon=False)
    fig.text(.06, .03, "蓝线选当前训练目标最低的起点；GEF内部187常数始终冻结，新增tanh与外部组合可学习。", color="#555")
    fig.subplots_adjust(top=.73, bottom=.16, left=.06, right=.98, wspace=.12)
    fig.savefig(out/"05_target_fit.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, charge in zip(axes.flat, [38, 40, 46, 50, 54, 56]):
        j = charge-23
        ax.plot(dense_e, old_dense[:, j], color="#d98228", ls="--", lw=1.7, label="上一版展示")
        ax.plot(dense_e, predictions[illustrated][:, j], color="#286bb1", lw=2, label="混合边：λ=0.000001")
        ax.plot(dense_e, predictions["smooth_1e-05"][:, j], color="#2a9b7c", lw=1.4, ls=":", label="混合边：λ=0.00001")
        ax.fill_between(dense_e, bands[illustrated][:, :, j].min(0), bands[illustrated][:, :, j].max(0),
                        color="#286bb1", alpha=.12, lw=0)
        points = target.loc[target.Z == charge]
        ax.scatter(points.E, points.Yield, marker="D", s=28, facecolors="white", edgecolors="#222",
                   zorder=5, label="目标数据")
        ax.set_title(f"Z={charge}"); ax.set_xlabel("入射中子能量 E / MeV")
        ax.set_ylabel("电荷产额"); ax.grid(alpha=.15); ax.set_xlim(-.25, 14.25)
        ax.set_ylim(bottom=-.03)
    fig.suptitle("能量演化：新模型可偏离GEF固定响应", x=.065, ha="left", fontsize=20, fontweight="bold")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(.06, .94), ncol=4, frameon=False)
    fig.text(.065, .02, "浅带为3个优化起点的范围。平滑性来自显式的通用能量正则，不应归为GEF自动发现的物理规律。", color="#555")
    fig.subplots_adjust(top=.83, bottom=.12, left=.065, right=.98, hspace=.40, wspace=.25)
    fig.savefig(out/"06_energy_curves.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    colors = ["#bd4b38", "#286bb1", "#2a9b7c"]
    for key, color, name in zip(cases, colors, ["仅目标点", "平滑 λ=0.000001", "平滑 λ=0.00001"]):
        for ax in axes:
            if ax is axes[1] and key == "smooth_0":
                continue
            totals = bands[key].sum(2)
            ax.fill_between(dense_e, totals.min(0), totals.max(0), color=color, alpha=.13, lw=0)
            ax.plot(dense_e, predictions[key].sum(1), c=color, lw=1.8, label=name)
    axes[0].set_yscale("log")
    axes[0].set_title("包括失稳结果：总量对数轴")
    axes[1].set_title("稳定结果放大：未强制归一化")
    axes[1].plot(dense_e, old_dense.sum(1), c="#d98228", ls="--", label="上一版展示")
    for ax in axes:
        ax.axhline(200, c="#444", ls=":", lw=1, label="参考总量约200")
        ax.set_xlim(0, 14); ax.set_xlabel("入射中子能量 E / MeV")
        ax.set_ylabel("49电荷产额之和"); ax.grid(alpha=.15); ax.legend(frameon=False, fontsize=9)
    fig.suptitle("总量与不同起点的稳定性", x=.07, ha="left", fontsize=20, fontweight="bold")
    fig.text(.07, .025, "仅目标点时，较低训练误差可以伴随严重中间失稳；浅带为三个起点范围，不是统计置信区间。", color="#555")
    fig.subplots_adjust(top=.80, bottom=.17, left=.07, right=.98, wspace=.24)
    fig.savefig(out/"07_totals.png", dpi=160); plt.close(fig)

    local = {}
    for key in cases:
        local[key] = {str(e): float(predictions[key][int(round(e/.05)), 46-23]) for e in [0,2,4,6,8,10,12,14]}
    write(out/"valley_Z46.json", local)
    # Quantify residual shape at a labeled energy without claiming a pure
    # physical odd-even decomposition: D3 also includes smooth peak curvature.
    mask = target.E == 14.
    true = target.Yield[mask].to_numpy()
    shape = {}
    for key, pred in [("old", old_fit[mask]), *[(key, fit_values[key][mask]) for key in cases]]:
        shape[key] = dict(rmse=float(np.sqrt(np.mean((pred-true)**2))),
                          d3_error_rms=float(np.sqrt(np.mean((np.diff(pred, n=3)-np.diff(true, n=3))**2))))
    write(out/"high_energy_shape.json", dict(
        meaning="Labeled14MeV residual and third-difference error; not an isolated odd-even contribution",
        rows=shape))
    selected_info = read(folder/selected[illustrated]/"fit_info.json")
    table = "\n".join(f"  {r['label']}: RMSE={r['rmse']:.6f}; 总量={r['total_min']:.3f}—{r['total_max']:.3f}"
                      for r in rows)
    status_counts = {key: int(scores.loc[scores.model.str.startswith(key+'/'), 'success'].sum()) for key in cases}
    report = f"""GEF固定函数 + 普通tanh混合边试验（2026-10-20）

已实际执行：一阶段187个常数原样固定，输入仅Z/E，全147目标标签，无数据划分，无贡献分解。
这是对上一版可学习范围的扩展，不再用GEF权重回拉，也不把目标不可见方向锁在GEF值。

模型
x=(Z-47)/24，t=(E-7)/7。
F_i(Z)=a_i*f_i_GEF(Z)+b_i*tanh(k_i*x+c_i)；
G_j(E)=d_j*g_j_GEF(E)+h_j*tanh(q_j*t+r_j)；
Y=(F^T W G)^2。
每轴四条混合边，W为4×4。GEF内部函数没有可训练输入变换。
48个表观可训练系数存在8个缩放冗余；续训用a=cos(theta)、b=sin(theta)，
把原sqrt(a^2+b^2)准确吸收到W，变成40个独立变量，表示能力不变。
这只是参数化归一，不是产额归一化；每条边的GEF权重仍可为零或负。
有界tanh斜率0.05—40、位移-40—40，是公开的数值范围约束，未提供奇偶、峰位或能量截止。
系数存在组合/尺度歧义，不把它们解读为GEF贡献百分比。

试验与损失
三起点的初始GEF系数分别为1、0.5、0；均允许训练重新使用或关闭GEF。
最佳起点来自初始系数0，不能称为最终纯tanh模型。
数据损失与此前相同：产额误差加正平方根振幅误差，全部147点，尺度20。
先只用数据项，观察到中间失稳后，再做两个公开的事后能量平滑敏感性试验：
lambda=1e-6、1e-5。附加项为lambda*mean([d²(Y/20)/d(E/14)²]^2)。
实现为29个能量0:0.5:14上的二阶差分；该网格只有输入坐标，不是新增标签。
没有GEF输出拟合/回放，没有向GEF原系数回拉，没有奇偶、单调、对称或产额归一化约束。
新增平滑项本身是通用先验，平滑性不能被叙述为仅由数据或GEF自主发现。
初始每模型最多2000次函数评价，再对所有9模型作同等4000次精确缩放重参数化续训。
所有中间记录保留，没有更改函数库、目标标签或损失来制造收敛。

结果：各设置按训练目标选择当前最佳起点；不是验证集或物理真值选优
{table}
能量平滑1e-6示例的三个起点RMSE范围为
{summary.loc[summary.case==illustrated,'restart_rmse_min'].iloc[0]:.6f}—{summary.loc[summary.case==illustrated,'restart_rmse_max'].iloc[0]:.6f}。
三起点不是三份独立GEF训练，也不是统计置信区间。
每个设置达到求解器停止判据的数量（总3）：{status_counts}。
展示起点的success={selected_info['success']}，optimality={selected_info['optimality']:.6g}。
未满足停止判据的结果标为预算内检查点，不能称完全收敛、全局最优或已经排除优化困难。

解释范围
放开普通边以后，目标点拟合和14MeV局部形状可以优于旧固定函数组合。
仅目标点的低误差仍可能伴随严重中间能区失稳；新增自由度不是自动正确插值的保证。
弱通用能量平滑可以改善这轮的中间总量与曲线形状，且不要求跟随GEF能量起伏。
高能误差、残余局部起伏、低能峰肩误差和起点差异需看05/06图；不能宣称奇偶效应完全消失。
没有中间能量独立目标真值，本轮仅是拟合与稳定性试验，尚未证明真实能量演化正确。
high_energy_shape.json的D3包含一般形状变化，不是唯一物理奇偶分解。

保存与复核
原一阶段备份及旧二阶段均保留；9个模型及JSON、独立NumPy程序、轨迹见 {folder.name}。
初始试验：mixed_product_transfer_20261020_01、mixed_product_smooth_20261020_01。
本报告四幅每2MeV图依次为旧结果、新无平滑、新两种平滑强度。
B图完整显示失稳范围，未把异常值裁掉；A/C/D共享坐标。05训练拟合；06固定Z能量曲线；07总量。
检查包括冻结187个常数、13769个密集点独立导出、精确重载、全原始输入哈希和源文件哈希。
"""
    (out/"REPORT.txt").write_text(report, encoding="utf-8")
    write(out/"completion.json", dict(
        status="awaiting_visual_review", source_run=str(folder), current_models=9,
        preceding_checkpoints=9, target_rows=147, frozen_source_constants=187,
        external_display_coefficients=48, independent_parameters=40, figures=7,
        contribution_decomposition=False, illustrated_smooth=1e-6,
        selected_starts=selected, solver_converged_counts=status_counts, summary=rows,
        all_target_errors_are_in_sample=True, intermediate_truth_available=False))
    shutil.copy2(Path(__file__), out/Path(__file__).name)
    print(json.dumps(dict(output=str(out), summary=rows, status="awaiting_visual_review")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="mixed_product_refined_20261020_01")
    parser.add_argument("--output", default="mixed_product_summary_20261020_01")
    run(parser.parse_args())
