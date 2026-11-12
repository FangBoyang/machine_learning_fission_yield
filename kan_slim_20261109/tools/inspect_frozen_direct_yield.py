"""Read-only model reappraisal: separate energy-shape gains from fit defects."""
from pathlib import Path
import json
import hashlib
import os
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
from interpretability.grouped_linear_transfer import LinearGroupedReadout
from interpretability.grouped_product_transfer import grid

BASE = ROOT / "pipeline/output/interpretability"
RUN = BASE / "grouped_linear_transfer_20261023_01"
OUT = BASE / "frozen_direct_reappraisal_20261023_01"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    path = RUN / "grouped/smooth_1e-06/model.json"
    before = sha(path)
    model = LinearGroupedReadout.from_export(read(path))
    z, e = np.arange(23, 72), np.linspace(0, 14, 561)
    ze = grid(e, z)
    y = model(ze).reshape(-1, 49)
    other, odd = model.components(ze)
    other, odd = other.reshape(-1, 49), odd.reshape(-1, 49)
    np.testing.assert_allclose(other+odd, y, atol=1e-9, rtol=1e-10)
    rms = np.sqrt(np.mean(odd**2, axis=1))
    total = y.sum(1)
    negative_mass = np.maximum(-y, 0).sum(1)
    target = pd.read_csv(RUN / "target.csv", float_precision="round_trip").sort_values(["E", "Z"])
    tp = model(target[["Z", "E"]].to_numpy())
    truth = target.Yield.to_numpy()
    negative = tp < -1e-8
    target.assign(prediction=tp, residual=tp-truth, negative_prediction=negative).to_csv(OUT / "target_predictions.csv", index=False)
    pd.DataFrame(dict(E=e, odd_candidate_rms=rms, total=total,
                      negative_mass=negative_mass, positive_mass=np.maximum(y, 0).sum(1),
                      minimum_yield=y.min(1))).to_csv(OUT / "energy_diagnostics.csv", index=False)
    landmarks = []
    for en in [0., .5, 2., 4., 6., 8., 10., 12., 14.]:
        i = int(round(en/.025))
        landmarks.append(dict(E=en, candidate_rms=float(rms[i]), total=float(total[i]),
                              min_yield=float(y[i].min()), negative_mass=float(negative_mass[i])))
    metrics = dict(model=str(path.relative_to(ROOT)), source_refitted=False, target_weights_refitted=True,
        target_rmse=float(np.sqrt(np.mean((tp-truth)**2))), total_range=[float(total.min()), float(total.max())],
        candidate_rms_at_0=float(rms[0]), candidate_rms_at_14=float(rms[-1]),
        candidate_rms_reduction_fraction=float(1-rms[-1]/rms[0]), candidate_is_monotonically_decreasing=bool(np.all(np.diff(rms)<=1e-8)),
        candidate_positive_variation=float(np.maximum(np.diff(rms),0).sum()),
        negative_target_points=int(negative.sum()), highest_truth_at_negative_prediction=float(truth[negative].max()),
        negative_predictions_fraction_of_total_target_sse=float(np.sum((tp[negative]-truth[negative])**2)/np.sum((tp-truth)**2)),
        minimum_yield=float(y.min()), max_negative_mass=float(negative_mass.max()),
        max_negative_mass_fraction_of_200=float(negative_mass.max()/200), landmarks=landmarks,
        assessment="Promising frozen-source structural candidate for energy evolution; not yet a validated physical predictor. Do not dismiss solely by target RMSE, and do not replace with the poorly evolving refit-source variant.",
        caveats=["Curve uses explicit lambda=1e-6 energy-curvature smoothing; no high-energy cutoff or normalization",
                 "Candidate-channel RMS is not a unique physical odd-even observable; the other group can also oscillate",
                 "No intermediate target truth, all 147 labels used for fitting; eight target-invisible directions persist",
                 "Negative contributions partly offset positive total mass; near-200 net total alone is insufficient",
                 "Fixed-source direct readout already solves its convex objective; extra optimization iterations alone cannot improve the optimum"],
        no_retraining=True, model_sha256_before=before, model_sha256_after=sha(path))
    assert metrics["model_sha256_before"] == metrics["model_sha256_after"]
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 10, "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "svg.fonttype": "path"})
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    colors = plt.get_cmap("viridis")(np.linspace(.05, .9, 8))
    for en, color in zip(np.arange(0, 15, 2), colors):
        i = int(round(en/.025))
        ax[0, 0].plot(z, y[i], c=color, lw=1.4, label=f"{en:g} MeV")
    ax[0, 0].axhline(0, c="#888", lw=.7)
    ax[0, 0].set_title("产额分布随能量变化"); ax[0, 0].set_xlabel("电荷数 Z"); ax[0, 0].set_ylabel("产额 Y")
    ax[0, 0].set_xlim(23, 71); ax[0, 0].legend(ncol=4, frameon=False, fontsize=8.5, loc="upper right")
    ax[0, 0].set_ylim(-2.2, 23)
    ax[0, 1].plot(e, rms, c="#176F99", lw=2)
    ax[0, 1].scatter([x["E"] for x in landmarks], [x["candidate_rms"] for x in landmarks], c="#176F99", s=23)
    ax[0, 1].annotate("8 MeV 附近回升", (8, rms[320]), xytext=(5.7, 1.02),
                      arrowprops=dict(arrowstyle="->", color="#888"), fontsize=10)
    ax[0, 1].annotate("12 MeV 附近回升", (12, rms[480]), xytext=(9, .82),
                      arrowprops=dict(arrowstyle="->", color="#888"), fontsize=10)
    ax[0, 1].text(.97, .94, f"0 MeV：{rms[0]:.3f}\n14 MeV：{rms[-1]:.3f}\n端点减弱 {(1-rms[-1]/rms[0])*100:.1f}%",
                  transform=ax[0, 1].transAxes, ha="right", va="top", fontsize=10,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
    ax[0, 1].set_title("奇偶候选组：总体减弱，仍有局部回升")
    ax[0, 1].set_ylabel("49 个 Z 上的贡献 RMS"); ax[0, 1].set_xlabel("能量 E / MeV"); ax[0, 1].set_xlim(0, 14)
    for charge, color in [(38, "#176F99"), (46, "#D37822"), (54, "#299486")]:
        ax[1, 0].plot(e, y[:, charge-23], c=color, lw=1.7, label=f"Z = {charge}")
        points = target.loc[target.Z == charge]
        ax[1, 0].scatter(points.E, points.Yield, facecolors="white", edgecolors=color, s=25, zorder=4)
    ax[1, 0].axhline(0, c="#888", lw=.7)
    ax[1, 0].set_title("固定 Z：曲线规整，目标点仍有偏差")
    ax[1, 0].set_ylabel("产额 Y"); ax[1, 0].set_xlabel("能量 E / MeV"); ax[1, 0].set_xlim(0, 14)
    ax[1, 0].legend(frameon=False, fontsize=9)
    ax[1, 1].plot(e, total, c="#176F99", lw=2, label="净总产额（含负值）")
    ax[1, 1].plot(e, np.maximum(y, 0).sum(1), c="#D37822", lw=1.5, ls="--", label="正值部分之和（诊断）")
    ax[1, 1].fill_between(e, total, total+negative_mass, color="#D37822", alpha=.12)
    ax[1, 1].axhline(200, c="#888", ls=":", lw=1)
    ax[1, 1].set_title("净总量稳定；负值抵消仍需处理")
    ax[1, 1].set_ylabel("49 个 Z 的产额之和"); ax[1, 1].set_xlabel("能量 E / MeV"); ax[1, 1].set_xlim(0, 14)
    ax[1, 1].legend(frameon=False, fontsize=9)
    for axes in ax.flat:
        axes.grid(alpha=.15)
    fig.suptitle("单独复查：源函数不重拟合的直接产额版", x=.07, ha="left", fontsize=19, fontweight="bold")
    fig.text(.07, .925, "冻结原 Z/E 函数，仅二阶段分组权重拟合；Y = 其他项 + 奇偶候选项，无外层平方。", color="#555")
    fig.text(.07, .025, "沿用能量曲率平滑 λ=1e-6；没有强制截止或归一化。候选组不是唯一物理分解，中间能量没有独立目标真值。", color="#555", fontsize=10)
    fig.subplots_adjust(top=.83, bottom=.115, left=.07, right=.98, wspace=.23, hspace=.4)
    for extension in ["png", "svg"]:
        fig.savefig(OUT / f"frozen_direct_focus.{extension}", dpi=160, facecolor="white")
    plt.close(fig)
    report = """冻结源函数的直接产额模型复查｜2026-10-23

用户指出该版本的平滑演化和高能奇偶减弱值得保留。本次只读取现有模型，不训练、不更改任何权重。
评价修正：上一轮把点拟合和非负性作为优先判据，未充分区分冻结版本的演化收益与重拟合源版本的漂移。冻结版本应保留为优先结构候选，尚不能称为已经验证的物理预测模型。

对应冻结源 grouped/smooth_1e-06：总体训练RMSE=1.141841，净总量198.8149—203.5059。奇偶候选组RMS在0/0.5/14MeV为1.390706/1.061354/0.043443，端点减弱96.8762%。没有人为14MeV截止；使用了通用能量曲率平滑lambda=1e-6。8及12MeV附近仍回升，不是单调消失。
去掉平方使两个有符号贡献直接相加，移除其他项与奇偶项之间的平方交叉项；固定Z时也从g_j(E)g_k(E)组合变为四个g_j(E)的线性组合。这有助于理解曲线更规整，但不构成中间演化正确性的证明。

不足集中于谷区/尾部负值以及峰形误差。147标签中有43处负预测，对应真值均不超过0.284083；这些点占总残差平方和约13.37%，并非全部误差都来自负值。全网格最低产额-1.830775（0MeV、Z47），最大负值绝对和10.640079，约为总量200的5.32%；总量接近200部分依赖正负抵消。
32目标参数只有24个标签可见方向，8个方向仍靠平滑先验选择。此处点损失加曲率已经线性全局求解，仅增加迭代不能降低同一目标的最优值。

后续优先保留冻结源E函数、分组和直接产额结构，在明确小规模对照中处理Z峰形和谷/尾部非负性。不要据本轮结果自动切换到重新拟合源组合版本，也不要把修复实现为偷偷裁剪或增加很多函数。本次没有执行这些后续修改。
详见metrics.json和energy_diagnostics.csv；原模型哈希已核验未变。
"""
    (OUT / "REPORT.txt").write_text(report, encoding="utf-8")
    print(json.dumps(dict(output=str(OUT), reduction=float(1-rms[-1]/rms[0]), model_unchanged=before==sha(path)), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
