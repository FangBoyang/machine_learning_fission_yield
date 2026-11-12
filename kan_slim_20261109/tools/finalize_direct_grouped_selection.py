"""Finalize reviewed outputs and update the project's current research state."""
from pathlib import Path
import shutil
import run_direct_grouped_selection as run


def main():
    report=run.OUT/"report"
    validation=run.read(report/"validation.json")
    assert validation["source_models"]==224 and validation["target_models"]==18
    assert validation["maximum_export_error"]==0 and validation["z_refinements_converged"]==16
    for path in (run.OUT/"source").glob("**/model.json"):
        info=run.read(path.with_name("fit_info.json"))
        charge=run.read(run.OUT/"source"/info["fold"]/f"z{info['z_budget']}.json")
        assert run.read(path)["z"]==charge["atoms"]
    names=["01_target_fit","02_energy_evolution","03_components","04_diagnostics","05_source_selection","06_source_fit"]
    validation.update(plots_visually_reviewed=True,reviewed_plots=[n+".png" for n in names],
        visual_review="All six PNGs inspected: readable labels and legends, no data truncation, visible negative yields, consistent component axes.",
        each_source_uses_its_own_fold_dictionary=True)
    run.write(report/"validation.json",validation)
    completion=run.read(report/"completion.json");completion.update(status="complete",active_jobs=0)
    run.write(report/"completion.json",completion)
    p=report/"REPORT.txt"
    p.write_text(p.read_text(encoding="utf-8").replace("六图待视觉核验。","六图均已通过视觉核验。"),encoding="utf-8")
    protocol=run.read(run.OUT/"protocol.json")
    protocol.update(status="complete",active_jobs=0,source_models=224,target_models=18,
                    recommended_working_candidate="z12_linear_exp_a1/retained4/s1e-06",
                    recommendation_after_paired_diagnostics=True,source_qualified_count=0,
                    scientific_goal_fully_validated=False,optimization_improved=True)
    run.write(run.OUT/"protocol.json",protocol)
    for path,checksum in protocol["historical_sha256"].items():assert run.sha(run.ROOT/path)==checksum
    shutil.copy2(Path(__file__),report/"code"/Path(__file__).name)
    note="""最新直接产额一阶段重选与优化（2026-10-23）：用户用截图明确选中的是 grouped_linear_recalibrated_20261023_01/grouped/smooth_1e-06（重拟合源组合、直接相加分组）；不要误认成冻结源版本或把 frozen_direct_reappraisal 当本次用户基线。用户随后要求重新设计一阶段函数选择，已完成。输出 direct_grouped_selection_20261023_01，先读 report/REPORT.txt、recommendation.json、validation.json、completion.json。保留Y=其他组+奇偶候选组，直接产额MSE，无输出平方/sqrt损失。每个全量/7留一能量折重新直接GEF搜索Z字典，比较8/12次添加并联合调形状，16次形状拟合全部停止；5个初始220预算案例在E训练前追加最多780并保留旧检查点。7类E（2/3维）×2Z档×普通/迁移源训练，共28全量+196留出=224源全部满足停止。迁移源训练加入三个GEF锚点重建其余源能量任务及1e-5插值映射均方，目标产额不参与。源函数数量/误差/整能量CV/增益Pareto与预设门槛(.15/.30/3)联合选式；无一全合格。预设折中源选z12_linear_exp_a0：源.221920、CV.339182、增益3.415；冻结后3代表×combined/retained4/atoms×0或1e-6曲率共18目标，全部147标签、全局线性求解。推荐工作候选为配对z12_linear_exp_a1/retained4/s1e-06（事后综合诊断建议，原source-only selection.json未改）：源.233143、CV.324230、增益2.394；目标RMSE .432396（用户旧.683448），热/.5/14=.533986/.447319/.275068，0—14总量199.228270—201.224160（旧113.133—236.403），minY=-.225988（旧-1.325457），最大负值绝对和1.098622。E式[1,E/14,exp(-.9967608128274376 E)]；22个Z标量基础项（30形状常数），源97常数加GEF残差学出的第4Z组合22数，目标阶段冻结119个不重复数（旧187），两组4x3=24目标权重且24满秩（旧32中8不可见）。奇偶候选组为学习频率>=55的完整谐波对，是显式分组约定；在561能量网格上RMS1.535064→.080562持续下降，未强制单调/14截止。无目标平滑时推荐版RMSE .432331、总量199.205—201.224，主要改进不靠目标平滑。完整Z/66权重版目标.234378但候选组回升且minY=-.580484，故不只按训练误差推荐；完整字典含常数使总量接近200属于线性投影性质，非归一化，坏tanh66版仍可minY=-30.74。源门槛仍未过、负值未完全消除、中间无目标真值，科学有效性未完全验证。4测试、242模型各27689点独立导出max0、分解和误差<=3.3e-10、全折字典/冻结核验、87旧原件与备份及6图已核验。所有任务结束；旧模型保留。代码direct_grouped_selection.py；工具run/export/validate/report/finalize_direct_grouped_selection相关脚本。以下历史保留。"""
    for filename in ["README.md","HANDOFF.md","NEXT_AGENT_PROMPT.txt"]:
        path=run.ROOT/filename;previous=path.read_text(encoding="utf-8")
        if not previous.startswith(note):path.write_text(note+"\n\n"+previous,encoding="utf-8")
    hashes={str(p.relative_to(run.OUT)):run.sha(p) for p in sorted(run.OUT.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.name!="artifacts_sha256.json"}
    run.write(report/"artifacts_sha256.json",hashes)
    for path,checksum in hashes.items():assert run.sha(run.OUT/path)==checksum
    run.emit(dict(status="complete",artifacts=len(hashes),source_models=224,target_models=18,
                  active_jobs=0,recommended="z12_linear_exp_a1/retained4/s1e-06",scientific_goal_fully_validated=False))


if __name__=="__main__":main()
