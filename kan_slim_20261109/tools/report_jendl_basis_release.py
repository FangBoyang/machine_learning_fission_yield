"""Verify and visualize the completed release / connection / penalty study."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
    os.environ[key]="1"
import json, importlib.util, shutil
import optimize_jendl_basis_release as run
from optimize_jendl_basis_release import m,old,matrix,grid,digest
from report_direct_grouped_refinement import export
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORT=run.OUT/"report"


def odd_derivative_audit(model,z):
    parts=run.energy_coefficients(model,z)
    coefficient=parts[1]
    rate=float(np.exp(model["source"]["energy_by_group"][1]["parameters"][0])/14)
    gram=coefficient.T@coefficient/len(z)
    def derivative(e):
        e=np.asarray(e);ex=np.exp(-rate*e)
        g=np.array([np.ones_like(e),e/14,ex]).T
        gp=np.array([np.zeros_like(e),np.ones_like(e)/14,-rate*ex]).T
        return 2*np.einsum("...i,ij,...j->...",g,gram,gp)
    energy=np.linspace(0,14,100001);values=derivative(energy)
    locations=np.where((values[1:-1]>=values[:-2])&(values[1:-1]>=values[2:]))[0]+1
    best=(float(values.max()),float(energy[np.argmax(values)]))
    for i in locations:
        optimum=minimize_scalar(lambda e:-float(derivative(e)),bounds=(energy[i-1],energy[i+1]),
                                method="bounded",options={"xatol":1e-12})
        if -optimum.fun>best[0]:best=(-float(optimum.fun),float(optimum.x))
    return dict(max_squared_rms_derivative=best[0],maximum_at_energy=best[1],
        method="Analytic derivative on 100001 E points plus bounded refinement of every local maximum bracket; numerical, not formal proof",
        no_increase_detected=best[0]<=1e-10)


def save(fig,name,title,footer):
    fig.suptitle(title,fontsize=17,fontweight="bold",y=.985)
    handles,labels=fig.axes[0].get_legend_handles_labels()
    if handles:fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.945),ncol=4,frameon=False,fontsize=10)
    fig.text(.06,.025,footer,fontsize=10,color="#555")
    fig.tight_layout(rect=(.02,.06,.99,.88))
    fig.savefig(REPORT/(name+".png"),dpi=160)
    fig.savefig(REPORT/(name+".svg"))
    plt.close(fig)


def main():
    REPORT.mkdir(exist_ok=False)
    selection=run.read(run.OUT/"shrinkage/selection.json")
    working=selection["choice"]
    working_path=run.OUT/working["model_path"]
    model=run.read(working_path)
    t=pd.read_csv(run.OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze,y,z=t[["Z","E"]].to_numpy(),t.Yield.to_numpy(),np.sort(t.Z.unique())
    dense=grid(np.linspace(0,14,29),z)
    run.write(REPORT/"followup_protocol.json",dict(
        selected_case=working["case"],smoothing_sensitivity=[0.,1e-7,1e-5],
        constrained_diagnostic="Same36weights with existing total-yield nonnegativity and3anchor-total equalities; explicit constraints, no extra function",
        diagnostic_only_no_automatic_selection=True))
    extra=[]
    for name,smooth,positive,totals in [("smooth_zero",0.,False,False),("smooth_1e-7",1e-7,False,False),
                                         ("smooth_1e-5",1e-5,False,False),("positive_total",1e-6,True,True)]:
        fit,info=m.fit_target(model["source"],[np.array(b) for b in model["z_banks"]],ze,y,dense,
                             smooth=smooth,positive=positive,anchor_totals=totals)
        info.update(case=name,**run.metrics(fit,ze,y,z))
        run.write(run.OUT/"followup/models"/name/"model.json",fit)
        run.write(run.OUT/"followup/models"/name/"fit_info.json",info)
        extra.append(info)
        print(json.dumps(dict(followup=info)),flush=True)
    run.write(REPORT/"sensitivity_and_constraints.json",extra)
    cases={"old24":run.OUT/"models/release_none/model.json", "old30":run.OUT/"models/release_06/model.json",
           "working":working_path,"larger":run.OUT/selection["best_screened"]["model_path"],
           "full66":run.OUT/"models/all_full_66/model.json",
           "positive36":run.OUT/"followup/models/positive_total/model.json"}
    models={k:run.read(p) for k,p in cases.items()}
    labels={"old24":"原模型 / 24 权重","old30":"上轮候选 / 30 权重","working":"本轮推荐 / 36 权重", "larger":"更大候选 / 42 权重",
            "full66":"全字典 / 66 权重","positive36":"非负约束 / 36 权重"}
    colors={"old24":"#8A9299","old30":"#C5A269","working":"#127DA5","larger":"#8B5B9D", "full66":"#D87924","positive36":"#319375"}
    de=np.linspace(0,14,1121);densecheck=grid(de,z)
    curves={k:m.target_predict(v,densecheck).reshape(len(de),len(z)) for k,v in models.items()}
    components={k:[c.reshape(len(de),len(z)) for c in m.target_components(v,densecheck)] for k,v in models.items()}
    summaries=[]
    for key,path in cases.items():
        info=run.read(path.with_name("fit_info.json"))
        summary=dict(key=key,label=labels[key],path=str(path.relative_to(run.OUT)),**info)
        summary["odd_derivative_audit"]=odd_derivative_audit(models[key],z)
        summaries.append(summary)
        pred=t.copy();pred["Prediction"]=m.target_predict(models[key],ze);pred["Residual"]=pred.Prediction-pred.Yield
        pred.to_csv(REPORT/(key+"_anchor_predictions.csv"),index=False)
        pd.DataFrame(dict(Z=densecheck[:,0],E=densecheck[:,1],Yield=curves[key].ravel(),
            Rest=components[key][0].ravel(),Osc=components[key][1].ravel())).to_csv(REPORT/(key+"_energy_predictions.csv"),index=False)
    run.write(REPORT/"comparison.json",summaries)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"font.size":10,
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path"})
    fig,axes=plt.subplots(2,3,figsize=(15,8),gridspec_kw={"height_ratios":[2,1]})
    for j,en in enumerate(np.unique(ze[:,1])):
        keep=ze[:,1]==en
        for key in ["old24","old30","working"]:
            pred=m.target_predict(models[key],ze[keep])
            axes[0,j].plot(z,pred,c=colors[key],lw=1.6,label=labels[key])
            axes[1,j].plot(z,pred-y[keep],c=colors[key],lw=1.4)
        axes[0,j].scatter(z,y[keep],s=20,facecolors="white",edgecolors="#333",lw=.8,label="JENDL 数据",zorder=6)
        axes[0,j].set_title("热中子" if en<.01 else f"{en:g} MeV")
        axes[1,j].axhline(0,c="#aaa",lw=.6);axes[1,j].set_xlabel("电荷数 Z")
        for ax in axes[:,j]:ax.set_xlim(32,61);ax.grid(alpha=.15)
    axes[0,0].set_ylabel("产额 Y");axes[1,0].set_ylabel("预测 − JENDL")
    save(fig,"01_target_fit","释放已有 Z 组合：三个 JENDL 能量点的拟合均有改善",
         "全部 147 点用于训练；总 RMSE：24 权重 0.4329 → 30 权重 0.3961 → 36 权重 0.3797。")
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    for ax,en in zip(axes.flat,[0,.5,2,6,10,14]):
        i=int(round(en/(14/(len(de)-1))))
        a,b=components["working"]
        ax.plot(z,a[i],c="#259788",label="其他组贡献")
        ax.plot(z,b[i],c="#D87924",label="奇偶候选组贡献")
        ax.plot(z,a[i]+b[i],c=colors["working"],label="直接相加：总产额")
        ax.axhline(0,c="#aaa",lw=.6);ax.set_title(f"E = {en:g} MeV")
        ax.set_xlabel("电荷数 Z");ax.set_ylabel("有符号产额贡献");ax.set_xlim(23,71);ax.grid(alpha=.15)
    save(fig,"02_components","本轮 36 权重模型：7 个其他组方向 + 5 个奇偶组方向",
         "E 函数与 Z 形状均冻结；两组可正可负。未新增修正函数、归一化、非负或单调约束。")
    fig,axes=plt.subplots(2,2,figsize=(14,8))
    for key in ["old24","working","full66"]:
        axes[0,0].plot(de,curves[key].sum(1)-200,c=colors[key],label=labels[key])
        axes[0,1].plot(de,np.sqrt(np.mean(components[key][1]**2,axis=1)),c=colors[key])
        axes[1,0].plot(de,curves[key].min(1),c=colors[key])
        axes[1,1].plot(de,curves[key][:,50-23],c=colors[key])
    titles=["总产额与 200 的差","奇偶候选组 RMS","每个能量下的最小产额","峰间过渡 Z = 50 的能量演化"]
    for ax,title in zip(axes.flat,titles):ax.set_title(title);ax.set_xlabel("能量 E / MeV");ax.set_xlim(0,14);ax.grid(alpha=.15)
    axes[1,0].axhline(0,c="#aaa",lw=.6)
    points=t[t.Z==50];axes[1,1].scatter(points.E,points.Yield,s=22,c="#333",zorder=5)
    save(fig,"03_energy_diagnostics","提高点拟合，同时保留平滑的能量演化",
         "推荐版最小产额仍约 −0.176；总量稳定是当前函数空间与拟合的性质，中间能量没有独立 JENDL 真值。")
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,charge in zip(axes.flat,[38,40,46,50,54,56]):
        for key in ["old24","old30","working"]:ax.plot(de,curves[key][:,charge-23],c=colors[key],lw=1.6,label=labels[key])
        points=t[t.Z==charge];ax.scatter(points.E,points.Yield,s=24,c="#333",zorder=5,label="JENDL 数据")
        ax.set_title(f"Z = {charge}");ax.set_xlabel("能量 E / MeV");ax.set_ylabel("产额 Y");ax.grid(alpha=.15)
    save(fig,"04_fixed_Z_energy","固定 Z 的连续能量曲线：改变组合权重，不改 E 函数",
         "中间曲线是三点拟合后的模型推断，不能把曲线平滑当成已验证的物理规律。")
    fig,axes=plt.subplots(1,2,figsize=(14,5.5))
    table=pd.read_csv(run.OUT/"comparison.csv")
    for passed,label,color in [(False,"未通过形状筛选","#C7CBCF"),(True,"通过形状筛选","#6CA7AD")]:
        subset=table[(table.screen_pass==passed)&(table.nominal_weights<=42)]
        axes[0].scatter(subset.nominal_weights,subset.rmse,c=color,s=17,label=label,alpha=.6)
    axes[0].scatter([36],[working["rmse"]],c=colors["working"],marker="*",s=160,label="推荐 36 权重")
    axes[0].set_xlabel("可训练目标权重数");axes[0].set_ylabel("JENDL 训练 RMSE");axes[0].grid(alpha=.15)
    keys=["old24","old30","working","larger"]
    xs=np.arange(3);width=.18
    for i,key in enumerate(keys):
        r=next(r for r in summaries if r["key"]==key)
        axes[1].bar(xs+(i-1.5)*width,r["per_energy_rmse"],width,color=colors[key],label=labels[key])
    axes[1].set_xticks(xs,["热中子","0.5 MeV","14 MeV"]);axes[1].set_ylabel("分能量训练 RMSE");axes[1].grid(axis="y",alpha=.15)
    axes[1].legend(frameon=False,fontsize=8)
    save(fig,"05_capacity_tradeoff","36 权重保留了大部分收益，继续增加容量的改善变小",
         "筛选与模型选择均用过目标标签；候选搜索复杂度不包含在名义权重数内。")

    # Audit every saved fit, including rejected alternatives and explicit constraints.
    paths=[]
    for folder in [run.OUT,run.OUT/"coupling",run.OUT/"shrinkage",run.OUT/"followup"]:
        paths.extend(sorted((folder/"models").glob("*/model.json")))
    rng=np.random.default_rng(20261025)
    probes=np.vstack([grid(np.linspace(.003,13.997,1121),z),np.column_stack([rng.uniform(23,71,200),rng.uniform(0,14,200)])])
    audit=[]
    source=model["source"]
    for i,path in enumerate(paths):
        item=run.read(path);info=run.read(path.with_name("fit_info.json"))
        assert item["source"]==source and item["source_digest"]==digest(source)
        export(path.parent)
        spec=importlib.util.spec_from_file_location("independent_formula",path.with_name("formula_numpy.py"))
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        actual=mod.yield_ze(probes[:,0],probes[:,1]);a,b=mod.components_ze(probes[:,0],probes[:,1])
        prediction=m.target_predict(item,probes)
        error=float(np.max(np.abs(actual-prediction)));sumerror=float(np.max(np.abs(a+b-actual)))
        assert error<1e-8 and sumerror<1e-8
        mask=np.asarray(item.get("connection_mask",[True]*len(item["weights"])))
        design=m.design(item,ze)[:,mask]
        rank=np.linalg.matrix_rank(design,tol=np.linalg.svd(design,compute_uv=False)[0]*1e-10)
        assert rank==info["nominal_weights"] and rank==info["target_rank"]
        assert np.all(np.asarray(item["weights"])[~mask]==0.)
        np.testing.assert_allclose(np.sqrt(np.mean((m.target_predict(item,ze)-y)**2)),info["rmse"],atol=1e-10)
        audit.append(dict(path=str(path.relative_to(run.OUT)),export_max_error=error,sum_max_error=sumerror,
            free_weights=info["nominal_weights"],rank=int(rank),solver_success=info["success"]))
        if (i+1)%200==0:print(json.dumps(dict(audited=i+1,total=len(paths))),flush=True)
    protocol=run.read(run.OUT/"protocol.json")
    for path,value in protocol["tracked_sha256"].items():assert run.sha(run.ROOT/path)==value
    run.write(REPORT/"validation.json",dict(model_count=len(audit),models=audit,points_per_export=len(probes),
        max_export_error=max(r["export_max_error"] for r in audit),
        max_component_sum_error=max(r["sum_max_error"] for r in audit),
        all_free_designs_full_rank=True,source_z_e_and_source_banks_frozen=True,
        historical_hashes_unchanged=len(protocol["tracked_sha256"]),plots_reviewed=False))
    recommendation=dict(working_model=str(working_path.relative_to(run.OUT)),working=working,
        formula="Y = f_rest(Z)^T W_rest g(E) + f_osc(Z)^T W_osc g(E)",
        dimensions=dict(rest=7,osc=5,energy=3,target_weights=36,source_scalar_Z_functions=22),
        energy_functions=["1","E/14","exp(-0.9967608128274376*E)"],
        new_functions=0,new_source_shape_constants=0,inherited_unique_fitted_constants=111,
        newly_released_complete_atoms=[1,6],atom_indices_zero_based=True,
        original_E_shapes_and_source_CV_unchanged=True,source_cv=.32422998839,
        extra_ridge_or_monotonic_or_positive_constraints_in_working=False,
        target_curvature_weight=1e-6,target_all147_training=True,independent_intermediate_truth=False,
        rejection_of_35_parameter_choice="Earlier 5percent compact selector favored35, but0.5MeV RMSE worsened to0.4703 from0.4485; final guard requires improvement at every anchor energy.",
        higher_capacity_alternative=selection["best_screened"],
        followup_diagnostics=extra,selection_exploratory=True)
    run.write(REPORT/"recommendation.json",recommendation)
    before=protocol["baseline_metrics"];after=working
    lines=["JENDL 组合容量继续优化｜2026-10-25","",
        "建议工作版本：models/release_01_06/model.json。其他组7个Z方向、奇偶候选组5个Z方向，各乘同一3个E函数，共36可训练权重，目标设计矩阵36满秩。",
        "公式 Y=f_rest(Z)^T W_rest g(E)+f_osc(Z)^T W_osc g(E)，g=[1,E/14,exp(-0.9967608128274376E)]；仍为有符号直接相加。",
        "原22个Z标量基础函数、13原子块及GEF学得的E形状完全冻结。相对旧24权重只释放已有atom01(gaussian_harmonic,其他组)和atom06(rational_harmonic,奇偶组)的各2个方向，新增12组合权重。",
        "没有新修正函数、显式奇偶输入、固定奇偶频率、硬14MeV截止或输出平方/裁剪/归一化。推荐版只沿用原1e-6能量曲率损失，无新增权重惩罚或单调/非负约束。",
        "沿用111个独立源拟合数；数值正交化产生的银行矩阵元素是既有函数及组合的确定性重表达，不是新拟合形状。离散组合搜索也会使用目标信息，36不是总模型选择复杂度。","",
        f"总体训练RMSE：{before['rmse']:.9f} -> {after['rmse']:.9f}，降低{100*(1-after['rmse']/before['rmse']):.2f}%；相对上轮30权重降低{100*(1-after['rmse']/protocol['pilot_metrics']['rmse']):.2f}%。",
        f"热中子、0.5、14MeV分能量RMSE：{before['per_energy_rmse']} -> {after['per_energy_rmse']}。",
        f"连续E(整数Z23..71)最小值：{before['min_yield']:.9f} -> {after['min_yield']:.9f}；推荐版最小值在Z{after['min_yield_z']}、E={after['min_yield_e']:.9f}。负值尚未消除。",
        f"推荐总量范围{after['total_min']:.12f}--{after['total_max']:.12f}，通过现有[1,E/14,exp]的解析驻点检查。总量稳定来自常数方向与满秩拟合，不是独立物理证据。",
        f"推荐奇偶组RMS {after['osc_rms0']:.9f} -> {after['osc_rms14']:.9f}；密集网格及解析导数数值极值检查见comparison.json。该分组不是唯一物理奇偶分解。","",
        "本轮417个完整连接方案（最多释放4块、可训练权重上限42，另含66权重参照）、864个删减新增奇偶方向E连接方案、374个新增方向权重惩罚方案，以及4个最终诊断，全部保存。",
        "完整连接的预设小模型选择得到36权重；42权重RMSE0.372824，只比36改善约1.82%，故保留较简单36版本。",
        "只连接指数项或两个E项不全面改善。初次宽松紧凑选择得到35权重0.389842，但其0.5MeV误差0.470279高于旧0.448463，因此最终加各锚点不退化诊断，不将35作为主版。",
        "两类软惩罚也未得到比未加惩罚36版本更好的综合折中；没有把额外惩罚纳入主版。严格RMS不回升是本轮保守筛选偏好，而非已验证物理定律；部分点拟合更低方案只出现微小回升，亦保留供后续查看。","",
        "额外平滑敏感性及同36权重非负/总量约束对照："]
    for r in extra:lines.append(f"{r['case']}: RMSE={r['rmse']:.9f}, perE={r['per_energy_rmse']}, minY={r['min_yield']:.12g}, oddUp={r['osc_positive_variation']:.9g}, solver_success={r['success']}")
    lines += ["","全部147个JENDL标签用于训练和选择，以上均为拟合/诊断结果，不是测试误差；反复候选搜索的选择偏差未被独立数据校正。中间能量没有独立目标真值。",
        "源阶段函数未重训，GEF整能量CV仍约0.32423，未改善源泛化。主要剩余问题是低能峰区Z细节和固定源字典的表示限制；不能以继续增加训练步数解决。",
        "验证：每个保存模型独立NumPy导出、重载、自由设计矩阵秩、冻结源摘要、五个历史输入哈希已核对。最终测试与图像审阅状态见completion.json。"]
    (REPORT/"REPORT.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    shutil.copy2(Path(__file__),REPORT/Path(__file__).name)
    print(json.dumps(dict(status="report_generated",output=str(REPORT),audited=len(paths),recommendation=working)),flush=True)


if __name__=="__main__":main()
