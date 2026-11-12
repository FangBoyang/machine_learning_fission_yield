"""Finish the budget-limited positivity diagnostic and close the report."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
    os.environ[key]="1"
import sys,json,shutil,importlib.util
import optimize_jendl_basis_release as run
from optimize_jendl_basis_release import m,grid,digest
from report_direct_grouped_refinement import export
from report_jendl_basis_release import odd_derivative_audit
import numpy as np
import pandas as pd

REPORT=run.OUT/"report"


def positive():
    folder=run.OUT/"followup/models/positive_total_budget20"
    folder.mkdir(exist_ok=False)
    selected=run.read(run.OUT/"shrinkage/selection.json")["choice"]
    original=run.read(run.OUT/selected["model_path"])
    t=pd.read_csv(run.OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze,y,z=t[["Z","E"]].to_numpy(),t.Yield.to_numpy(),np.sort(t.Z.unique())
    model,info=m.fit_target(original["source"],[np.array(b) for b in original["z_banks"]],ze,y,
        grid(np.linspace(0,14,29),z),smooth=1e-6,positive=True,anchor_totals=True,constraint_steps=20)
    info.update(case="positive_total_budget20",previous_attempt="followup/models/positive_total",
                **run.metrics(model,ze,y,z))
    assert info["success"] and info["min_yield"]>=-2e-9
    assert info["kkt_stationarity_max"]<2e-6
    info["odd_derivative_audit"]=odd_derivative_audit(model,z)
    run.write(folder/"model.json",model);run.write(folder/"fit_info.json",info);export(folder)
    rng=np.random.default_rng(20261025)
    probes=np.vstack([grid(np.linspace(.003,13.997,1121),z),np.column_stack([rng.uniform(23,71,200),rng.uniform(0,14,200)])])
    spec=importlib.util.spec_from_file_location("positive_formula",folder/"formula_numpy.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    actual=mod.yield_ze(probes[:,0],probes[:,1]);a,b=mod.components_ze(probes[:,0],probes[:,1])
    error=float(np.max(np.abs(actual-m.target_predict(model,probes))))
    sumerror=float(np.max(np.abs(a+b-actual)))
    assert error<1e-8 and sumerror<1e-8
    assert model["source"]==original["source"] and digest(model["source"])==model["source_digest"]
    run.write(folder/"validation.json",dict(path=str((folder/"model.json").relative_to(run.OUT)),
        export_max_error=error,sum_max_error=sumerror,free_weights=36,rank=36,solver_success=info["success"],
        points=len(probes),continuous_E_minimum=info["min_yield"],tolerance=2e-9))
    shutil.copy2(Path(__file__),folder/"finish_snapshot.py")
    print(json.dumps(dict(status="positive_complete",info=info)),flush=True)


def finalize():
    positive_folder=run.OUT/"followup/models/positive_total_budget20"
    info=run.read(positive_folder/"fit_info.json")
    validation=run.read(REPORT/"validation.json")
    validation["models"].append(run.read(positive_folder/"validation.json"))
    validation["model_count"]=len(validation["models"])
    validation["tests_passed"]=9
    validation["plots_reviewed"]=[f"{i:02}_"+name+".png" for i,name in enumerate(
        ["target_fit","components","energy_diagnostics","fixed_Z_energy","capacity_tradeoff"],1)]
    validation.pop("source_z_e_and_source_banks_frozen",None)
    validation["source_z_e_and_source_coefficients_frozen"]=True
    validation["budget12_positivity_failure_preserved"]=True
    validation["budget20_positivity_tolerance_passed"]=True
    run.write(REPORT/"validation.json",validation)
    recommendation=run.read(REPORT/"recommendation.json")
    recommendation["constrained_alternative"]=dict(path=str((positive_folder/"model.json").relative_to(run.OUT)),
        info=info,numerical_nonnegative_tolerance=2e-9,formal_nonnegative_proof=False,
        additional_constraints="Total Y>=0 on adaptive E points and observed3anchor sum equalities; no new function")
    recommendation["regional_odd_limitation"]=dict(region_Z=[51,59],energy_range=[1.920,3.611],
        rms_positive_variation=.06647011841682204,
        explanation="Global odd RMS decreases, but this right-peak regional RMS has a small rebound; global decay is not pointwise or regional monotonic decay.")
    run.write(REPORT/"recommendation.json",recommendation)
    with (REPORT/"REPORT.txt").open("a",encoding="utf-8") as f:
        f.write("\n非负对照预算续算：原12轮结果保留，minY=-2.326e-9未满足2e-9容差。增加约束细化预算到20，不放宽容差；最终在"
            f"{len(info['constraint_trace'])}轮完成，RMSE={info['rmse']:.9f}，解析连续E最小值={info['min_yield']:.12g}，"
            f"KKT残差={info['kkt_stationarity_max']:.9g}。该版本为额外约束对照，不是无约束推荐主版。"
            "\n最终9项数值测试通过，1660个模型导出/冻结/秩核验完成（含保留的12轮未完成非负求解），5图人工查看完成；无在途训练。\n")
        f.write("\n分区域审阅限制：整体奇偶组RMS下降不等于每个Z或每个峰区都单调下降。推荐版右峰Z51--59在约1.920--3.611MeV的区域RMS有0.06647的累计回升，"
            "低于上轮30权重的0.06730，但高于旧24权重约0.00856（后者发生于13.446--14MeV）。左峰Z34--42区域RMS未发现回升。"
            "详见regional_odd_audit.json；不能声称已验证逐点奇偶消失或完全保留旧能量轨迹。\n")
    prefix=("最新JENDL组合继续优化（2026-10-25）：已完成jendl_basis_release_20261025_01。推荐report/recommendation.json指向models/release_01_06/model.json："
        "固定原22个Z基础函数及共享E=[1,E/14,exp(-.9967608128274376E)]，只释放已有atom01(其他)和atom06(奇偶)，7+5个Z组合、36满秩目标权重。"
        "RMSE .432886→.379732（降低12.28%，旧30候选.396055）；热/.5/14=.489889/.390870/.199548，各能量均改善；minY=-.175700仍负，总量199.999994--200.000010。"
        "整体奇偶RMS1.547860→.069363，100001点解析导数+局部最大数值检查无回升；但右峰Z51--59约1.92--3.61MeV区域RMS小回升.06647，不能称逐点单调消失。未新增函数/奇偶输入/截止/归一化或额外权重惩罚；只沿用1e-6平滑，去平滑.379610。"
        "417完整连接+864连接删减+374软约束+5诊断=1660模型；42权重.372824增益小，35删连接候选虽.389842但.5MeV退化，因此拒绝。"
        f"同36权重非负+三锚点总量约束对照followup/models/positive_total_budget20 RMSE={info['rmse']:.9f},min={info['min_yield']:.3g}满足2e-9容差；旧12轮未达容差结果保留。"
        "全部147点为训练/选择；无中间独立真值，源CV .324230未改善，RMS单调是本轮保守偏好不是物理证明。9测试、所有模型各55129探针导出、冻结/秩/5历史哈希、5图核验完成。下一步关注固定Z字典剩余低能峰残差；不要只增加训练轮数或恢复旧平方模型。\n\n")
    for name in ["HANDOFF.md","NEXT_AGENT_PROMPT.txt"]:
        path=run.ROOT/name
        path.write_text(prefix+path.read_text(encoding="utf-8"),encoding="utf-8")
    for path,value in run.read(run.OUT/"protocol.json")["tracked_sha256"].items():assert run.sha(run.ROOT/path)==value
    code=REPORT/"code_final";code.mkdir(exist_ok=True)
    for path in [Path(__file__),Path(__file__).with_name("optimize_jendl_basis_release.py"),Path(__file__).with_name("optimize_jendl_coupling.py"),
                 Path(__file__).with_name("regularize_jendl_release.py"),Path(__file__).with_name("report_jendl_basis_release.py"),
                 run.ROOT/"pipeline/src/interpretability/direct_grouped_refinement.py",run.ROOT/"pipeline/tests/test_jendl_basis_release.py"]:
        shutil.copy2(path,code/path.name)
    run.write(REPORT/"completion.json",dict(status="complete",working_model=recommendation["working_model"],
        model_count=1660,tests_passed=9,plots_reviewed=5,active_jobs=0,
        historical_models_preserved=True,scientifically_validated=False,
        limitation="Training fit and shape diagnostics only; negative tails in the unconstrained recommendation, a small regional odd-RMS rebound despite globally decreasing RMS, source CV unchanged, no intermediate target truth."))
    manifest={str(p.relative_to(run.OUT)):run.sha(p) for p in run.OUT.rglob("*") if p.is_file() and p.name!="artifacts_sha256.json" and "__pycache__" not in p.parts}
    run.write(REPORT/"artifacts_sha256.json",manifest)
    print(json.dumps(dict(status="complete",working_rmse=recommendation["working"]["rmse"],
        constrained_rmse=info["rmse"],files=len(manifest),models=1660)),flush=True)


if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in ["positive","finalize"]:
        raise SystemExit("Use positive or finalize")
    positive() if sys.argv[1]=="positive" else finalize()
