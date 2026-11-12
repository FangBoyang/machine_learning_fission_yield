"""Record the completed Z-capacity study and preserve its reviewable artifacts."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "pipeline/output/interpretability/jendl_z_capacity_20261025_01"
REPORT = RUN / "report"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol = read(RUN / "protocol.json")
    for path, expected in protocol["tracked_sha256"].items():
        assert sha(ROOT / path) == expected, path

    plots = [
        "01_Z52_energy.png", "02_anchor_fit.png", "03_energy_slices.png",
        "04_decay_and_tails.png", "05_capacity_tradeoff.png", "06_components_48.png",
    ]
    for name in plots:
        assert (REPORT / name).is_file()
    validation = read(REPORT / "validation.json")
    assert validation["model_count"] == len(validation["models"]) == 477
    assert validation["tests_passed"] == 11
    assert validation["all_source_shapes_frozen"]
    assert validation["all_target_ranks_full"]
    assert validation["all_solver_success"]
    validation["plots_reviewed"] = True
    validation["reviewed_plots"] = plots
    validation["visual_review_notes"] = (
        "All six PNG figures were inspected. Legends, anchor references and axes are legible. "
        "Intermediate-energy odd-group rebounds and remaining negative tails are visible and reported."
    )
    write(REPORT / "validation.json", validation)

    rec = read(REPORT / "recommendation.json")
    write(RUN / "completion.json", dict(
        status="complete", completed_at_utc=datetime.now(timezone.utc).isoformat(),
        models=477, tests_passed=11, figures_reviewed=6, active_jobs=0,
        working_candidate=rec["working_candidate"],
        compact_alternative=rec["compact_alternative"],
        nonnegative_alternative=rec["nonnegative_alternative"],
        candidate_is_provisional=True,
        all147_labels_used_for_training_and_selection=True,
        limitations=[
            "The chosen 48-weight model retains negative yields down to the old36 floor, about -0.1757.",
            "The lower-yield bound and observed-anchor total equalities are explicit new training constraints.",
            "Intermediate global and regional odd-group rebounds increase; the candidate is not superior on every shape metric.",
            "The three observed energies all improve in aggregate RMSE, but not every individual Z prediction improves.",
            "Source Z shapes and E functions are frozen; source CV is unchanged.",
            "No independent intermediate-energy target truth or selection-uncertainty assessment is available.",
        ],
    ))

    marker = "最新增加Z自由度优化（2026-10-25，jendl_z_capacity_20261025_01）"
    note = (
        marker + "：已完成435无约束组合、21非负与21旧负尾下界对照，共477模型。先读该目录report/REPORT.txt、recommendation.json、validation.json和completion.json。"
        "暂定拟合候选bounded/models/rest001_osc04/model.json：48独立权重，普通8+奇偶候选8个Z方向；紧凑42为bounded/models/rest000_osc02/model.json，7+7方向。"
        "仍为两组直接相加，原22个Z函数形状及E=[1,E/14,exp(-0.9967608128274376E)]全冻结，源111个独立拟合常数和CV约.324230不变，无新函数/输出平方/裁剪/归一化。"
        "36/42/48训练RMSE=.379732389/.312201747/.290258115；48较36降低23.56%，热/.5/14各能量总体RMSE=.318344/.348972/.172119均改善，但非每个Z点都改善。"
        "Z52参考15.213206/15.453165/11.671895；48预测15.320476/15.527656/11.843871，热到.5增量+.207181接近参考+.239959，旧36为-1.290833；未给Z52特殊加权或升降约束。"
        "选中42/48明确新增训练约束：总产额不低于旧36最小值-.175699815（2e-9容差），并匹配三训练能量总量；仍有负值，不是非负模型。"
        "48的奇偶候选组RMS由1.586889降到14MeV的.115680，但中间回升：全域累计回升36/42/48=0/.018958/.059612，右峰Z51--59=.066470/.270507/.202544；不能称各点单调消失或全面优于36。"
        "另保留非负42 positive/models/rest000_osc02/model.json，RMSE=.369768，最小值-1.60e-9在容差内，Z52增量仅+.033892。全66拟合更低但Z52低能方向仍错且回升更大，不自动替换。"
        "全部147标签用于训练与事后选择，无中间目标真值；48仅为拟合候选，旧36保留。11测试、477模型冻结/秩/导出/连续E极值核对、4历史哈希和6图目视检查通过，无在途作业。"
        "主图report/01_Z52_energy.png；中间切片03_energy_slices.png、回升和负尾04_decay_and_tails.png须一起看。"
        "本轮修改direct_grouped_refinement.py的共享linear_exp解析极小值分支；新增expand/constrain/bounded/report_jendl_z_capacity.py及相关测试。以下历史保留。\n\n"
    )
    for name in ["HANDOFF.md", "NEXT_AGENT_PROMPT.txt"]:
        path = ROOT / name
        old = path.read_bytes()
        if not old.decode("utf-8-sig").startswith(marker):
            path.write_bytes(note.encode("utf-8") + old)

    shutil.copy2(Path(__file__), REPORT / "code" / Path(__file__).name)
    manifest = REPORT / "artifacts_sha256.json"
    files = {
        p.relative_to(RUN).as_posix(): sha(p)
        for p in sorted(RUN.rglob("*"))
        if p.is_file() and p != manifest and "__pycache__" not in p.parts
    }
    write(manifest, files)
    assert all(sha(RUN / path) == expected for path, expected in files.items())
    print(json.dumps(dict(status="complete", models=477, tests=11, reviewed_figures=6,
                          hashed_artifacts=len(files), historical_hashes=len(protocol["tracked_sha256"]))))


if __name__ == "__main__":
    main()
