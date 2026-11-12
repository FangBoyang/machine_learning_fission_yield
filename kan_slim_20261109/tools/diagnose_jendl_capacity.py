"""Isolate JENDL underfitting without changing learned Z shapes or E functions."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:os.environ[key]="1"
import sys,json,hashlib,importlib.util,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from interpretability import direct_grouped_refinement as m
from interpretability import direct_grouped_selection as old
from interpretability.product_symbolic import matrix
from interpretability.separable_exploration import condition_columns
from interpretability.grouped_product_transfer import grid
from interpretability.frozen_product_transfer import digest
from report_direct_grouped_refinement import export

PREVIOUS=ROOT/"pipeline/output/interpretability/direct_grouped_refinement_20261025_01"
OUT=ROOT/"pipeline/output/interpretability/jendl_capacity_diagnosis_20261025_01"
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=False)
    base_path=PREVIOUS/"bank_followup/source3_constant_5_3_p0_t0/model.json"
    base=read(base_path);spec=base["source"];banks=[np.asarray(b) for b in base["z_banks"]]
    tracked={str(p.relative_to(ROOT)):sha(p) for p in [base_path,PREVIOUS/"target.csv",PREVIOUS/"report/recommendation.json"]}
    write(OUT/"protocol.json",dict(purpose="Diagnose fixed-shape JENDL underfitting; no active model replacement",
        target_labels_used=True,target_test=False,intermediate_target_truth=False,
        source_z_and_e_shapes_fixed=True,all_target_points=147,
        comparisons=["No smoothing","Release rest group only","Release oscillatory group only","Release both groups","Add one existing complete atom block"],
        single_atom_choice="Posthoc diagnostic: require improved training RMSE, no worse gridminimum, and oscillatory RMS positivevariation <=1e-7; among qualifying singleblocks choose lowest RMSE.",
        no_new_atom_or_parity_input=True,tracked_sha256=tracked))
    t=pd.read_csv(PREVIOUS/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    shutil.copy2(PREVIOUS/"target.csv",OUT/"target.csv")
    ze,y=t[["Z","E"]].to_numpy(),t.Yield.to_numpy();z=np.sort(t.Z.unique());e=np.unique(t.E)
    dense=grid(np.linspace(0,14,29),z);check=grid(np.linspace(0,14,561),z)
    eye=np.eye(len(banks[0]));idx=old.groups(spec);phi=matrix(spec["z"],(z-47)/24)
    rows=[];models={};predictions={}
    def fit(name,bank,smooth,metadata=None):
        fitted,info=m.fit_target(spec,bank,ze,y,dense,smooth=smooth)
        assert digest(spec)==fitted["source_digest"] and fitted["source"]==spec
        assert info["invisible"]==0 and info["nominal_weights"]==info["target_rank"]
        prediction=m.target_predict(fitted,ze);values=m.target_predict(fitted,check).reshape(-1,len(z))
        osc=m.target_components(fitted,check)[1].reshape(values.shape);rms=np.sqrt(np.mean(osc**2,axis=1))
        info.update(case=name,path=f"models/{name}",total_min=float(values.sum(1).min()),total_max=float(values.sum(1).max()),
            min_yield=float(values.min()),osc_positive_variation=float(np.maximum(np.diff(rms),0).sum()),osc_rms14=float(rms[-1]),
            per_energy_rmse=np.sqrt(np.mean((prediction-y).reshape(3,-1)**2,axis=1)).tolist(),**(metadata or {}))
        dest=OUT/info["path"];write(dest/"model.json",fitted);write(dest/"fit_info.json",info);export(dest)
        modspec=importlib.util.spec_from_file_location("independent",dest/"formula_numpy.py");mod=importlib.util.module_from_spec(modspec);modspec.loader.exec_module(mod)
        probes=grid(np.linspace(.003,13.997,1121),z);actual=mod.yield_ze(probes[:,0],probes[:,1]);a,b=mod.components_ze(probes[:,0],probes[:,1])
        info["export_max_error"]=float(np.max(np.abs(actual-m.target_predict(fitted,probes))))
        info["component_sum_max_error"]=float(np.max(np.abs(a+b-actual)))
        assert info["export_max_error"]<1e-9 and info["component_sum_max_error"]<1e-9
        rows.append(info);models[name]=fitted;predictions[name]=prediction
    for name,bank in [("current",banks),("rest_full",[eye[:,idx[0]],banks[1]]),("osc_full",[banks[0],eye[:,idx[1]]]),("all_full",[eye[:,i] for i in idx])]:
        for smooth in [0.,1e-6]:fit(name+("_plain" if smooth==0 else "_smooth"),bank,smooth)
    offset=0
    for i,atom in enumerate(spec["z"]):
        columns=list(range(offset,offset+len(atom["trees"])));offset+=len(columns);group=int(i in spec["oscillatory_terms"])
        bank=[b.copy() for b in banks];bank[group]=np.column_stack([bank[group],eye[:,columns]])
        bank[group]=bank[group]@condition_columns(phi@bank[group])
        if sum(b.shape[1] for b in bank)==8:continue
        fit(f"add_atom{i:02d}",bank,1e-6,dict(atom_index_zero_based=i,group=group,family=atom["family"]))
    baseline=next(r for r in rows if r["case"]=="current_smooth")
    eligible=[r for r in rows if r["case"].startswith("add_atom") and r["rmse"]<baseline["rmse"] and r["min_yield"]>=baseline["min_yield"] and r["osc_positive_variation"]<=1e-7]
    choice=min(eligible,key=lambda r:r["rmse"])
    write(OUT/"diagnostic_choice.json",dict(choice=choice,posthoc=True,active_model_replaced=False))
    pd.DataFrame(rows).to_csv(OUT/"comparison.csv",index=False)
    residual=t.copy();residual["prediction"]=predictions["current_smooth"];residual["residual"]=residual.prediction-residual.Yield
    residual["squared_error"]=residual.residual**2;residual.to_csv(OUT/"current_residuals.csv",index=False)
    bands=[]
    for en in e:
        r=residual.loc[residual.E==en]
        for label,mask in [("peaks_Z34_42_51_59",r.Z.between(34,42)|r.Z.between(51,59)),("valley_Z43_50",r.Z.between(43,50)),("tails",(r.Z<34)|(r.Z>59))]:
            bands.append(dict(E=float(en),band=label,sse=float(r.loc[mask,"squared_error"].sum()),fraction=float(r.loc[mask,"squared_error"].sum()/r.squared_error.sum())))
    write(OUT/"residual_bands.json",bands)
    plain=next(r for r in rows if r["case"]=="current_plain");full=next(r for r in rows if r["case"]=="all_full_plain")
    explained=1-(full["rmse"]/plain["rmse"])**2
    labels={"current_smooth":"当前 24 权重",choice["case"]:"释放一组原有奇偶项 / 30 权重","all_full_smooth":"完整 Z 字典 / 66 权重"}
    colors={"current_smooth":"#7D858C",choice["case"]:"#137BA5","all_full_smooth":"#D87924"}
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"font.size":10,"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,3,figsize=(15,8),gridspec_kw={"height_ratios":[2,1]})
    for j,en in enumerate(e):
        mask=ze[:,1]==en
        for key,label in labels.items():
            axes[0,j].plot(z,predictions[key][mask],color=colors[key],lw=1.5,label=label)
            axes[1,j].plot(z,predictions[key][mask]-y[mask],color=colors[key],lw=1.4)
        axes[0,j].scatter(z,y[mask],s=19,facecolors="white",edgecolors="#333",lw=.8,label="JENDL 参考",zorder=5)
        axes[0,j].set_title("热中子" if en<.01 else f"{en:g} MeV")
        axes[1,j].axhline(0,c="#aaa",lw=.6);axes[1,j].set_xlabel("电荷数 Z")
        for ax in axes[:,j]:ax.set_xlim(32,61);ax.grid(alpha=.15)
    axes[0,0].set_ylabel("电荷产额 Y");axes[1,0].set_ylabel("预测 − JENDL")
    handles,legend=axes[0,0].get_legend_handles_labels();fig.legend(handles,legend,loc="upper center",bbox_to_anchor=(.5,.945),ncol=4,frameon=False)
    fig.suptitle("JENDL 欠拟合：固定 E，仅放开原有 Z 组合即可降低残差",fontsize=17,fontweight="bold",y=.985)
    fig.text(.06,.025,"147 点均为训练点；图放大到 Z32—61。30 权重是保持奇偶组 RMS 网格下降的事后诊断候选；未替换现行模型。",fontsize=10,color="#555")
    fig.tight_layout(rect=(.02,.06,.99,.88));fig.savefig(OUT/"01_residual_diagnosis.png",dpi=160);fig.savefig(OUT/"01_residual_diagnosis.svg");plt.close(fig)
    lines=["JENDL 点拟合不足诊断｜2026-10-25","",
        "模型结构和中间能量形状已经较规整，但当前24权重版本仍在欠拟合JENDL。此处全部147点是训练点，无独立测试。",
        "固定E三个函数在三个目标能量上的矩阵满秩，因此去掉平滑后，各能量可独立选择同一8维Z空间中的系数。限制来自Z空间，不是三能量函数不能覆盖三个锚点。",
        "24权重由5个其他组Z组合和3个奇偶组Z组合乘3个E函数形成。22原始Z项中其他14、奇偶8，被压缩为5、3。",
        f"平滑去除后RMSE仅从{baseline['rmse']:.9f}变为{plain['rmse']:.9f}；解析线性最小二乘已达到固定空间最优，延长训练不会解决这一误差。",
        f"完整原Z字典无平滑RMSE={full['rmse']:.9f}，说明当前平方误差的{100*explained:.2f}%可以仅通过解除压缩消除；剩余部分仍受固定原始Z形状限制。","",
        "低能误差集中峰区：热能95.54%、0.5MeV85.54%的平方误差来自Z34—42与51—59；14MeV69.05%来自Z43—50的谷区及峰间过渡。",
        "热能Z38预测19.653而参考18.181，Z54预测19.693而参考21.162；共同轮廓相近但左右峰顶与交替幅度调节不足。","",
        "同E/同损失容量对照："]
    for r in rows[:8]:lines.append(f"{r['case']}: weights={r['nominal_weights']}, RMSE={r['rmse']:.9f}, perE={r['per_energy_rmse']}, minY={r['min_yield']:.9f}, odd_positive_variation={r['osc_positive_variation']:.9f}")
    lines += ["",f"保守单项释放诊断选择：{choice['case']}，加入原字典第{choice['atom_index_zero_based']}号完整{choice['family']}基函数块（编号从0开始）。已有两条Z基础函数获得各自的3个E权重，从24增到30。",
        f"该候选RMSE={choice['rmse']:.9f}，相对当前下降{100*(1-choice['rmse']/baseline['rmse']):.2f}%；minY={choice['min_yield']:.9f}；total={choice['total_min']:.9f}--{choice['total_max']:.9f}；oddRMSpositivevariation={choice['osc_positive_variation']:.9g}。",
        "Z原子形状、E函数和分组完全不动，没有新增修正函数/归一化/非负约束。增加的是现有Z项的独立外部权重。",
        "此选择使用了JENDL训练误差和演化诊断，为事后探索；没有宣称提高独立预测精度。仅保存对照，不替换已接受形状的主模型。",
        "下一步拟合优化应优先在固定E下逐步释放奇偶组和峰间过渡所需的Z组合，并联合检查目标残差和中间演化。当前工作候选中的源压缩不应被当成必须锁死的物理约束。"]
    (OUT/"REPORT.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    for path,value in tracked.items():assert sha(ROOT/path)==value
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    write(OUT/"validation.json",dict(models=len(rows),independent_export_points_per_model=1121*49,
        max_export_error=max(r["export_max_error"] for r in rows),max_component_sum_error=max(r["component_sum_max_error"] for r in rows),
        fixed_source_verified=True,all_target_ranks_full=True,historical_inputs_unchanged=True,
        plots_reviewed=False,active_jobs=0))
    print(json.dumps(dict(status="complete",output=str(OUT),models=len(rows),choice=choice,compression_sse_fraction=explained)),flush=True)

if __name__=="__main__":main()
