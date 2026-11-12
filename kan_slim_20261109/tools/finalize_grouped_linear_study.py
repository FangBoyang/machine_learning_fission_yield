"""Record completed visual review and freeze the grouped identity-output study."""
from pathlib import Path
import shutil
import run_grouped_linear_study as run

ROOT, BASE = run.ROOT, run.BASE
REPORT = BASE / "grouped_linear_summary_20261023_01"
RUNS = [BASE / "grouped_linear_transfer_20261023_01", BASE / "grouped_linear_recalibrated_20261023_01"]


def main():
    validation = run.read(REPORT / "validation.json")
    assert validation["direct_models"] == 16 and validation["export_max_error"] == 0
    validation.update(plots_visually_reviewed=True, reviewed_plots=[
        "01_target_fit.png", "02_energy_evolution.png", "03_components.png",
        "04_diagnostics.png", "05_source_fit.png"],
        visual_review="All five PNGs inspected with view_image: labels and legends readable; negative predictions visible; no clipped data or layout overlaps.")
    run.write(REPORT / "validation.json", validation)
    completion = run.read(REPORT / "completion.json")
    completion.update(status="complete", active_jobs=0, scientific_goal_achieved=False,
                      conclusion="Restored requested architecture; fixed-atom direct-yield variants did not improve joint point-fit and energy-evolution quality")
    run.write(REPORT / "completion.json", completion)
    path = REPORT / "REPORT.txt"
    path.write_text(path.read_text(encoding="utf-8").replace("五幅图待人工视觉核验记录。", "五幅图均已通过视觉核验，负产额完整保留。"), encoding="utf-8")
    for folder in RUNS:
        protocol = run.read(folder / "protocol.json")
        protocol.update(status="complete", active_jobs=0, report=str(REPORT.relative_to(ROOT)),
                        scientific_goal_achieved=False, baseline_replaced=False)
        run.write(folder / "protocol.json", protocol)
        for path, checksum in protocol["historical_sha256"].items():
            assert run.sha(ROOT / path) == checksum
    run.preserved(run.read(BASE / "stage1_product_preserved_20261020_01/archive_manifest.json"))
    shutil.copy2(Path(__file__), REPORT / "code" / Path(__file__).name)
    # The project handoff records the resolved user intent without altering history.
    note = """最新旧版分组结构回退与直接产额试验（2026-10-23）：用户澄清要回到 0—14 MeV、Z/E 均为多个基础函数、Z 奇偶候选组和其他组分开权重的 grouped_product 版本；不继续局部0—4或free8。实际旧版为Z25/E11标量基础项各组合四维、187源常数、z4/z6/z12分组、两组4x4共32目标权重（21项属于后续简化版）。沿用先前去掉输出外层平方的请求，新式Y=f_rest^T W_rest g+f_osc^T W_osc g，移除sqrt(Y)损失，数据误差仍MSE。完成冻结源及仅重拟合GEF源144组合系数两对照，所有43形状常数/原子类型固定；各共享/分组×平滑0/1e-6/1e-5，共12目标模型、4源容量探针。全部147目标标签，无目标留出。弱平滑分组RMSE：旧平方.464398，直接去平方1.141841，重拟合组合.683448；总量分别189.61—200.57/198.81—203.51/113.13—236.40；两个新版本minY=-1.83077/-1.32546，不裁剪。新源RMSE .412723（旧.062470），固定原Z形状直接产额投影下限 .409280，而无限制采样矩阵rank4 .059520，说明旧Z空间去平方后不够，不是证明直接产额架构普遍无效。条件式源留一能量重拟合RMSE7.839212，原子来自全GEF，不能称独立全流程CV；11原E项对9源能量仍有2不可见方向。源重组取281网格最小RMS代表；目标仍秩24/32、8不可见方向，无平滑最小29网格RMS，有平滑由显式先验定解。未重新搜索/优化原子形状，不新增函数/截止/正性映射/归一化。4测试、16模型各27689点独立导出max0、分解求和误差<=3.5e-10、5图及87原件/备份核验完成，所有求解结束。报告 pipeline/output/interpretability/grouped_linear_summary_20261023_01/REPORT.txt、validation.json、completion.json；模型grouped_linear_transfer_20261023_01及grouped_linear_recalibrated_20261023_01。代码grouped_linear_transfer.py、tools/run/export/report/finalize_grouped_linear_study相关工具。本轮已完成但科学目标未达到，保留原基线，不把本轮新模型称为可用迁移结果。以下历史保留。"""
    for name in ["README.md", "HANDOFF.md", "NEXT_AGENT_PROMPT.txt"]:
        path = ROOT / name
        previous = path.read_text(encoding="utf-8")
        if not previous.startswith(note):
            path.write_text(note+"\n\n"+previous, encoding="utf-8")
    hashes = {}
    for folder in [*RUNS, REPORT]:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.name != "artifacts_sha256.json":
                hashes[str(path.relative_to(ROOT))] = run.sha(path)
    run.write(REPORT / "artifacts_sha256.json", hashes)
    for path, checksum in hashes.items():
        assert run.sha(ROOT / path) == checksum
    run.emit(dict(status="complete", files_verified=len(hashes), active_jobs=0,
                  scientific_goal_achieved=False, baseline_replaced=False))


if __name__ == "__main__":
    main()
