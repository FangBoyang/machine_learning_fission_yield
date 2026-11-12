"""Inspect both the initial trial and its explicit, post-hoc ridge sensitivity."""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"pipeline/output/interpretability"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
sys.path.insert(0, str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from interpretability.frozen_product_transfer import (
    predict_numpy, factors_numpy, FrozenProductReadout)

FONT = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update({"font.family": FONT.get_name(), "axes.unicode_minus": False,
                     "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "white"})
COLORS = ["#5143a7", "#4689e8", "#19bdb5", "#49ce4b",
          "#a5cf24", "#ffa333", "#ef5a24", "#ab2014"]
ECURVES = np.arange(0, 15, 2)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def grid(energy):
    ee, zz = np.meshgrid(energy, np.arange(23, 72), indexing="ij")
    return np.column_stack([zz.ravel(), ee.ravel()])


def evaluate(model, coordinates):
    return predict_numpy(model["source_formula"], model["external_weights"], coordinates)


def energy_name(e):
    return "热中子" if e < .01 else f"{e:g} MeV"


def run(args):
    original, follow = BASE/args.primary, BASE/args.followup
    out = BASE/args.output
    if out.exists() and args.rerender:
        assert read(out/"completion.json")["status"] == "awaiting_visual_review"
    else:
        out.mkdir(parents=True, exist_ok=False)
    selected = {}
    models = {}
    scores = []
    audits = []
    all_runs = [original, follow]
    for folder in all_runs:
        assert read(folder/"protocol.json")["status"] in {"training_complete", "complete"}
        score = pd.read_csv(folder/"scores.csv")
        score["run_directory"] = str(folder)
        scores.append(score)
        choices = read(folder/"selected_restarts.json")
        for group, name in choices.items():
            selected[group] = dict(run=str(folder), model=name)
            models[group] = read(folder/name/"model.json")
        audits.extend(read(folder/"numerical_audit.json")["models"])
    scores = pd.concat(scores, ignore_index=True)
    scores.to_csv(out/"all_restarts.csv", index=False)
    target = pd.read_csv(original/"target.csv", float_precision="round_trip")
    other = pd.read_csv(follow/"target.csv", float_precision="round_trip")
    np.testing.assert_array_equal(target.to_numpy(), other.to_numpy())
    target.to_csv(out/"target.csv", index=False)
    source = read(original/"frozen_source/formula.json")
    ze = target[["Z", "E"]].to_numpy()
    source_model = dict(source_formula=source, external_weights=np.eye(4).tolist())
    dense_e = np.linspace(0, 14, 281)
    dense_ze = grid(dense_e)
    source_dense = evaluate(source_model, dense_ze).reshape(-1, 49)
    source_target = evaluate(source_model, ze)
    cases = ["unanchored", "anchor_0.0001", "anchor_0.001", "anchor_0.01"]
    names = ["仅目标点拟合", "权重回拉 λ=0.0001", "权重回拉 λ=0.001", "权重回拉 λ=0.01"]
    dense = {key: evaluate(models[key], dense_ze).reshape(-1, 49) for key in cases}
    fit = {key: evaluate(models[key], ze) for key in cases}
    rows = [dict(case="source", label="一阶段公式直接预测",
                 rmse=float(np.sqrt(np.mean((source_target-target.Yield)**2))),
                 total_min=float(source_dense.sum(1).min()),
                 total_max=float(source_dense.sum(1).max()))]
    for key, label in zip(cases, names):
        row = dict(case=key, label=label,
                   rmse=float(np.sqrt(np.mean((fit[key]-target.Yield)**2))),
                   total_min=float(dense[key].sum(1).min()),
                   total_max=float(dense[key].sum(1).max()))
        for energy, label_e in zip(sorted(target.E.unique()), ["thermal", "half", "fourteen"]):
            mask = target.E == energy
            row[f"rmse_{label_e}"] = float(np.sqrt(np.mean((fit[key][mask]-target.Yield[mask])**2)))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/"summary.csv", index=False)
    # Four directly comparable every-2-MeV figures; no averaging over distinct
    # regularization choices and no suggestion that these are attribution arms.
    sampled = {key: evaluate(models[key], grid(ECURVES)).reshape(-1, 49) for key in cases}
    ymax = max([target.Yield.max()]+[v.max() for v in sampled.values()])*1.08
    valleymax = max(v[:, 20:27].max() for v in sampled.values())*1.09
    z = np.arange(23, 72)
    for index, (key, label) in enumerate(zip(cases, names), start=1):
        fig, axes = plt.subplots(1, 2, figsize=(15, 7.0),
                                gridspec_kw={"width_ratios": [3.2, 1], "wspace": .17})
        for i, (energy, color) in enumerate(zip(ECURVES, COLORS)):
            caption = "0 MeV（近似热中子）" if energy == 0 else f"{energy} MeV"
            for ax in axes:
                ax.plot(z, sampled[key][i], color=color, lw=1.9,
                        ls="--" if energy in [0, 14] else "-", label=caption)
                ax.grid(alpha=.15); ax.set_xlabel("电荷数 Z")
        axes[0].set_xlim(23, 71); axes[0].set_ylim(-.1, ymax)
        axes[0].set_ylabel("电荷产额（恢复上游单位）")
        axes[1].set_xlim(43, 49); axes[1].set_ylim(-.03, valleymax)
        axes[1].set_title("谷区放大", fontsize=12)
        r = summary.loc[summary.case == key].iloc[0]
        fig.suptitle(f"{chr(64+index)}｜固定一阶段公式 → 二阶段：{label}", x=.08,
                     ha="left", fontsize=19, fontweight="bold", y=.98)
        fig.text(.08, .91,
                 f"全部147点 RMSE={r.rmse:.4f}；0—14 MeV 总量范围 {r.total_min:.2f}—{r.total_max:.2f}",
                 color="#555", fontsize=12)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.075, .89),
                   ncol=4, frameon=False, fontsize=11)
        fig.text(.08, .054, "训练能量：热中子、0.5、14 MeV；中间曲线为预测，无中间目标数据验证。", color="#555")
        fig.text(.08, .021, "187个内部常数全冻结；只拟合外部W。三次优化起点结果几乎相同；未归一化、未设置奇偶截止。", color="#555")
        fig.subplots_adjust(top=.70, bottom=.17, left=.08, right=.98)
        fig.savefig(out/f"0{index}_{key}_every2MeV.png", dpi=160)
        plt.close(fig)
    # Show the middle tested lambda as an illustrative tradeoff, not a selected
    # validated optimum. Every tested lambda remains in the table and figures.
    illustrated = "anchor_0.001"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    for ax, energy in zip(axes, sorted(target.E.unique())):
        mask = target.E == energy
        ax.plot(z, source_target[mask], color="#999", lw=1.3, label="一阶段公式直接预测")
        ax.plot(z, fit["unanchored"][mask], color="#d98228", ls="--", lw=1.7, label="二阶段：无权重回拉")
        ax.plot(z, fit[illustrated][mask], color="#286bb1", lw=1.9, label="二阶段：λ=0.001")
        ax.scatter(z, target.Yield[mask], s=22, facecolor="white", edgecolor="#222",
                   lw=.9, zorder=5, label="目标数据")
        ax.set_title(energy_name(energy)); ax.set_xlabel("电荷数 Z")
        ax.set_xlim(28, 64); ax.set_ylim(-.1, ymax); ax.grid(alpha=.15)
    axes[0].set_ylabel("电荷产额（恢复上游单位）")
    fig.suptitle("三个训练能量的实际拟合", x=.06, ha="left", fontsize=20, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.055, .90), ncol=4, frameon=False)
    fig.text(.06, .026, "全部147点参与拟合；这里是训练误差。λ=0.001仅作折中示例，未通过独立数据选优。", color="#555")
    fig.subplots_adjust(top=.72, bottom=.15, left=.06, right=.98, wspace=.12)
    fig.savefig(out/"05_target_fit.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, charge in zip(axes.flat, [38, 40, 46, 50, 54, 56]):
        j = charge-23
        ax.plot(dense_e, source_dense[:, j], color="#999", lw=1.4, label="一阶段公式")
        ax.plot(dense_e, dense["unanchored"][:, j], color="#d98228", ls="--", lw=1.8, label="无权重回拉")
        ax.plot(dense_e, dense[illustrated][:, j], color="#286bb1", lw=2, label="λ=0.001")
        points = target.loc[target.Z == charge]
        ax.scatter(points.E, points.Yield, marker="D", s=28, facecolors="white",
                   edgecolors="#222", zorder=5, label="目标数据")
        ax.set_title(f"Z={charge}"); ax.set_xlabel("入射中子能量 E / MeV")
        ax.set_ylabel("电荷产额"); ax.grid(alpha=.15); ax.set_xlim(-.25, 14.25)
        ax.set_ylim(bottom=-.03)
    fig.suptitle("固定电荷的能量演化", x=.065, ha="left", fontsize=20, fontweight="bold")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.06, .94), ncol=4, frameon=False)
    fig.text(.065, .021, "热中子与0.5 MeV相距很近，0.5—14 MeV之间缺少目标标签；曲线形状来自冻结函数与外部组合。", color="#555")
    fig.subplots_adjust(top=.83, bottom=.12, left=.065, right=.98, hspace=.4, wspace=.25)
    fig.savefig(out/"06_fixed_Z_energy.png", dpi=160); plt.close(fig)

    operator = pd.read_csv(original/"energy_interpolation_operator.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    axes[0].plot(dense_e, source_dense.sum(1), c="#999", lw=1.4, label="一阶段")
    for key, color, label in zip(cases, ["#d98228", "#4ba887", "#286bb1", "#8863a7"], names):
        axes[0].plot(dense_e, dense[key].sum(1), c=color, lw=1.8, label=label)
    axes[0].scatter(target.groupby("E").Yield.sum().index, target.groupby("E").Yield.sum(),
                    c="#222", s=28, zorder=5, label="目标数据总量")
    axes[0].axhline(200, c="#aaa", lw=.7, ls=":")
    axes[0].set_title("总量：未施加归一化"); axes[0].set_ylabel("49个电荷的产额之和")
    axes[0].legend(frameon=False, fontsize=9, ncol=2)
    for column, label, color in zip(
            ["thermal", "half_MeV", "fourteen_MeV"],
            ["热中子处的修正", "0.5 MeV处的修正", "14 MeV处的修正"],
            ["#5143a7", "#19a795", "#ab2014"]):
        axes[1].plot(operator.E, operator[column], lw=1.8, label=label, c=color)
    axes[1].axhline(0, c="#999", lw=.7)
    axes[1].set_title("冻结能量函数对三个已知点修正的传播系数")
    axes[1].set_ylabel("平方前振幅修正的系数"); axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.set_xlabel("入射中子能量 E / MeV"); ax.set_xlim(0, 14); ax.grid(alpha=.15)
    fig.suptitle("稳定性与能量信息不足的诊断", x=.07, ha="left", fontsize=20, fontweight="bold")
    fig.text(.07, .03, "右图不是产额贡献分解；它描述外部权重更新在训练能量之间如何传播。系数绝对值之和最高13.09。", color="#555")
    fig.subplots_adjust(top=.80, bottom=.17, left=.07, right=.98, wspace=.23)
    fig.savefig(out/"07_stability.png", dpi=160); plt.close(fig)

    # A representability diagnostic: exact lower bound for positive-root MSE
    # inside the four fixed charge functions, NOT a lower bound on yield RMSE.
    span = []
    for energy in sorted(target.E.unique()):
        mask = target.E == energy
        f, _ = factors_numpy(source, ze[mask])
        root = np.sqrt(target.Yield[mask].to_numpy())
        coef = np.linalg.lstsq(f, root, rcond=1e-11)[0]
        span.append(dict(E=float(energy),
                         minimum_positive_root_rmse=float(np.sqrt(np.mean((f@coef-root)**2)))))
    write(out/"charge_span_diagnostic.json", dict(
        meaning="Exact least-squares residual in fixed span(f1..f4) for sqrt(target); no claimed global yield-RMSE lower bound",
        rows=span))
    write(out/"display_choices.json", dict(
        models=selected, illustrated_anchor=0.001,
        selection_scope="Best optimizer restart within each anchor only",
        lambda_choice="Middle tested ridge strength shown as illustrative compromise after seeing sensitivity; no independent validation or optimality claim",
        followup_reason="Initial no-ridge total reached 223.49 vs target 200; 3 ridge strengths added as post-hoc stability sensitivity",
        contribution_decomposition=False))
    write(out/"numerical_audit.json", dict(
        all_12_models_frozen_and_reloaded=True,
        independent_numpy_max_error=max(a["independent_numpy_max_error"] for a in audits),
        maximum_null_update_norm=max(a["null_update_norm"] for a in audits),
        target_labels_identical_between_runs=True,
        models=audits))
    write(out/"completion.json", dict(
        status="awaiting_visual_review", source_snapshot="stage1_product_preserved_20261020_01",
        runs=[str(p) for p in all_runs], models=12, frozen_internal_constants=187,
        external_weights=16, independent_fitted_directions=12, target_rows=147,
        target_validation_rows=0, contribution_decomposition=False,
        illustrated_anchor=0.001, summary=rows, figures=7))
    table = "\n".join(f"  {r['label']}: RMSE={r['rmse']:.6f}; 总量={r['total_min']:.3f}—{r['total_max']:.3f}"
                      for r in rows)
    report = f"""固定一阶段解析公式的二阶段试验（2026-10-20）

本轮已实际训练，无贡献分解。先保存了一阶段完整副本和zip，再训练目标模型。
备份：stage1_product_preserved_20261020_01；87个原文件、公式解释和SHA256清单。
原一阶段结果未覆盖。本报告的数值单位沿用此前恢复后的上游产额单位。

具体模型
输入仍只有Z和E。一阶段全部187个常数固定，含f/g内部字典组合系数和形状常数。
Y(Z,E)=[f(Z)^T W g(E)]^2。
f和g各有4个完整一阶段函数；W为外部4×4组合矩阵，源初始化为I。
这允许外部跨分支重组；它不是只训练原四条对角线，也没有微调f/g的输入或内部参数。
147行设计矩阵秩12；16个外部数中只有12个可被这三个能量识别。
用SVD只优化可识别方向；4个精确零空间方向保持源值。非零条件数约8503.54。
非零的弱方向没有被截断，零空间规则并未保证中间能量稳定。

数据和损失
原始3096个核素条目经已有scaler还原、对A求和，49电荷×3能量=147标签，全部参与训练。
能量为热中子、0.5、14MeV；没有划分、增添中间目标标签或用模型预测冒充标签。
读取旧scaler有sklearn版本警告；重新聚合与历史147行标签数值核验通过，输入哈希核验通过。
S=f^T Wg，L=mean[((S^2-Y)/20)^2]+mean[((S-sqrt(Y))/sqrt(20))^2]。
平方根项沿用源阶段的正振幅分支约定。
无奇偶输入/损失、能量单调、镜像、双峰模板、高能截止或归一化约束。
无正则先做3个优化起点，收敛几乎相同。并非3个独立GEF源，也不是置信区间。

无正则观察到总量漂移后，增加一次明确的事后稳定性敏感性试验：
L_lambda=L+lambda*||W-I||_F^2/16，lambda=1e-4、1e-3、1e-2，每种3个起点。
这只限制外部组合偏离源组合，属于额外先验；没有重放GEF产额标签或改变内部公式。
它依赖当前固定函数的尺度/基底，不能称为与重参数化无关的物理规律。
一共12个完成的模型；各lambda内按完整训练目标选择一个优化起点。

结果
{table}
lambda=1e-3作为事后折中展示，所有强度均公开，不宣称它是独立验证选出的最优参数。
此时训练RMSE比无正则增加约3.69%，全能总量保持在约195.73—201.61，未后归一化。
无正则最大外部权重约9.17；lambda=1e-3约1.22。
主图按0、2、4、6、8、10、12、14MeV逐条画线，所有4图用相同坐标范围。

仍未解决的问题
全量训练误差约0.60—0.62，不是精确拟合；峰肩和14MeV局部起伏仍需对照目标图。
被冻结的4条电荷函数限定了可组合的形状空间；这轮未放开其内部187个常数。
charge_span_diagnostic.json记录正平方根目标到这4条函数张成空间的精确投影残差，
只证明该分支下的表示限制，不能冒充最优产额RMSE的严格下界。
0.5—14MeV缺少目标标签，GEF的4条固定能量函数仍决定如何跨越该空档。
外部修正的传播系数绝对值和最高13.087；因此训练点的小修正仍可能在中间被放大。
总量稳定、曲线连续和优化起点一致均不等于真实中间能量预测已验证。
当前公式本身保留GEF高能局部起伏，这轮未强制14MeV奇偶消失，不能宣称高能消退规律已恢复。
具体看lambda=1e-3的Z46：6、8、12、14MeV产额约1.994、1.474、3.664、3.232，
仍存在先升后降的区段；谷区也有浅的中央隆起。总体双峰和低能交替保留，
并不等于已经得到先前期望的干净能量演化。图06可对照看到源曲线自身也有回折。
未执行任何“仅基线/仅能量”等贡献分解，也不能据此给GEF贡献百分比。

复核和产物
模型完整JSON和独立NumPy公式在两个run目录；12模型逐一校验内部冻结、零空间更新、
13769个密集查询点的独立复算和精确重载。源87文件、备份、原始标签输入哈希均核验未变。
初始run stage2_product_transfer_20261020_01在第一个模型导出时缺少旁置formula.json，
已保留错误记录；补齐导出依赖后以正式run02完整重跑，不改变模型或门槛。
最终训练：{original.name}；
正则敏感性：{follow.name}。
4张每2MeV图：01—04；05训练点拟合；06固定Z的能量曲线；07总量及传播系数诊断。
"""
    (out/"REPORT.txt").write_text(report, encoding="utf-8")
    shutil.copy2(Path(__file__), out/Path(__file__).name)
    print(json.dumps(dict(output=str(out), summary=rows,
                          plots=7, status="awaiting_visual_review"), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", default="stage2_product_transfer_20261020_02")
    parser.add_argument("--followup", default="stage2_product_transfer_regularized_20261020_01")
    parser.add_argument("--output", default="stage2_product_summary_20261020_01")
    parser.add_argument("--rerender", action="store_true")
    run(parser.parse_args())
