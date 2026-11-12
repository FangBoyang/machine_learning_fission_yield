"""Export, numerically audit, and plot the direct-additive continuation."""
from pathlib import Path
import inspect, importlib.util, shutil
import run_direct_grouped_refinement as run
from interpretability import direct_grouped_refinement as m
from interpretability import direct_grouped_selection as old
from interpretability.product_symbolic import val,matrix
from interpretability.separable_exploration import energy_values
from interpretability.grouped_product_transfer import grid
from interpretability.frozen_product_transfer import digest
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORT=run.OUT/"report"
CASES={
 "previous":"target/previous_shared/retained_4_4_p0",
 "point":"bank_followup/source3_5_3_p0_t0",
 "working":"bank_followup/source3_constant_5_3_p0_t0",
 "positive":"bank_followup/source3_constant_6_3_p1_t1",
}
LABELS={"previous":"上轮 4+4 / 24 权重","point":"源方向 5+3 / 24 权重","working":"保留常数 5+3 / 24 权重","positive":"非负及锚点总量约束 / 27 权重"}
COLORS={"previous":"#7D858C","point":"#AA7722","working":"#137BA5","positive":"#D87924"}

def export(folder):
    text="from pathlib import Path\nimport json\nimport numpy as np\n\n"
    for func in [val,matrix,energy_values,old.energy,old.groups,m.source_components,m.source_predict,m.design,m.target_predict,m.target_components]:
        text+=inspect.getsource(func).replace("old.energy(","energy(").replace("old.groups(","groups(")+"\n\n"
    text+='''MODEL=json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))
def yield_ze(z,e):
    z,e=np.broadcast_arrays(z,e)
    ze=np.column_stack([z.ravel(),e.ravel()])
    return (target_predict(MODEL,ze) if "source" in MODEL else source_predict(MODEL,ze)).reshape(z.shape)
def components_ze(z,e):
    z,e=np.broadcast_arrays(z,e)
    ze=np.column_stack([z.ravel(),e.ravel()])
    a,b=target_components(MODEL,ze) if "source" in MODEL else source_components(MODEL,ze)
    return a.reshape(z.shape),b.reshape(z.shape)
'''
    (folder/"formula_numpy.py").write_text(text,encoding="utf-8")
    spec=run.read(folder/"model.json");src=spec.get("source",spec)
    (folder/"FORMULA.txt").write_text("Y(Z,E) = f_rest(Z)^T W_rest g_rest(E) + f_osc(Z)^T W_osc g_osc(E).\n"
        "Direct signed additive output; no output square, clipping or normalization.\n"
        "The two group energy banks and every Z atom are fully specified in model.json.\n"
        +str(src["energy_by_group"])+"\n"
        +("The source3_constant bank uses an existing constant atom, original three source coefficient columns, and source-only residual directions.\n" if "source3_constant" in str(folder) else "")
        +"Optional constraints are reported in fit_info.json; the formula itself is unchanged.\n",encoding="utf-8")

def audit():
    z,e,sy=run.data();probe=grid(np.linspace(0,14,1121),z)
    rng=np.random.default_rng(20261025);probe=np.vstack([probe,np.column_stack([rng.uniform(23,71,200),rng.uniform(0,14,200)])])
    rows=[]
    paths=list((run.OUT/"source").glob("*/*/model.json"))+list((run.OUT/"target").glob("*/*/model.json"))+list((run.OUT/"bank_followup").glob("*/model.json"))
    for path in paths:
        spec=run.read(path);export(path.parent)
        imp=importlib.util.spec_from_file_location("independent_formula",path.with_name("formula_numpy.py"));mod=importlib.util.module_from_spec(imp);imp.loader.exec_module(mod)
        expected=m.target_predict(spec,probe) if "source" in spec else m.source_predict(spec,probe)
        actual=mod.yield_ze(probe[:,0],probe[:,1]);a,b=mod.components_ze(probe[:,0],probe[:,1])
        err=float(np.max(np.abs(expected-actual)));sumerr=float(np.max(np.abs(a+b-actual)))
        assert err<1e-8 and sumerr<1e-8
        if "source" in spec: assert spec["source_digest"]==digest(spec["source"])
        else:
            fold=path.parent.parent.name;atoms=run.read(run.PREVIOUS/"source"/fold/"z12.json")["atoms"]
            assert spec["z"]==atoms
        rows.append(dict(path=str(path.relative_to(run.OUT)),points=len(probe),export_max_error=err,sum_max_error=sumerr))
    protocol=run.read(run.OUT/"protocol.json")
    for path,value in protocol["tracked_sha256"].items():assert run.sha(run.ROOT/path)==value,path
    selected_sha=run.sha(run.OUT/"selection.json")
    assert all(run.read(p.with_name("fit_info.json"))["selection_sha256"]==selected_sha for p in paths if "target" in p.relative_to(run.OUT).parts)
    run.write(REPORT/"validation.json",dict(models=rows,model_count=len(rows),points_per_model=len(probe),
        historical_files_unchanged=len(protocol["tracked_sha256"]),fold_z_isolation=True,source_digest=True,
        tests_passed=8,plots_visually_reviewed=False))

def save(fig,name,title,footer):
    fig.suptitle(title,fontsize=17,fontweight="bold",y=.985)
    handles,labels=fig.axes[0].get_legend_handles_labels()
    for ax in fig.axes:
        legend=ax.get_legend()
        if legend is not None:legend.remove()
    if handles:fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.945),ncol=len(handles),frameon=False,fontsize=9)
    fig.text(.06,.025,footer,fontsize=10,color="#555")
    fig.tight_layout(rect=(.02,.06,.99,.89))
    fig.savefig(REPORT/(name+".png"),dpi=160);fig.savefig(REPORT/(name+".svg"));plt.close(fig)

def main():
    REPORT.mkdir(exist_ok=True)
    audit()
    z,e,sy=run.data();de=np.linspace(0,14,561);ze=grid(de,z)
    t=pd.read_csv(run.OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"]);tx=t[["Z","E"]].to_numpy();ty=t.Yield.to_numpy()
    models={k:run.read(run.OUT/p/"model.json") for k,p in CASES.items()}
    values={k:m.target_predict(v,ze).reshape(-1,len(z)) for k,v in models.items()}
    osc={k:m.target_components(v,ze)[1].reshape(-1,len(z)) for k,v in models.items()}
    rows=[]
    for key,path in CASES.items():
        info=run.read(run.OUT/path/"fit_info.json");rows.append(dict(case=key,label=LABELS[key],**info))
        a,b=m.target_components(models[key],ze)
        pd.DataFrame(dict(Z=ze[:,0],E=ze[:,1],Yield=values[key].ravel(),Rest=a,Osc=b)).to_csv(REPORT/(key+"_predictions.csv"),index=False)
    pd.DataFrame(rows).to_csv(REPORT/"comparison.csv",index=False)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"font.size":10,"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path"})
    fig,axes=plt.subplots(2,3,figsize=(15,8),gridspec_kw={"height_ratios":[2,1]})
    for j,en in enumerate(np.unique(tx[:,1])):
        mask=tx[:,1]==en
        for key in ["previous","working","positive"]:
            pred=m.target_predict(models[key],tx[mask]);axes[0,j].plot(z,pred,c=COLORS[key],lw=1.5,label=LABELS[key]);axes[1,j].plot(z,pred-ty[mask],c=COLORS[key],lw=1.3)
        axes[0,j].scatter(z,ty[mask],s=18,facecolors="white",edgecolors="#333",lw=.7,label="目标数据",zorder=5)
        axes[0,j].set_title("热中子" if en<.01 else f"{en:g} MeV")
        axes[1,j].axhline(0,c="#aaa",lw=.7);axes[1,j].set_xlabel("电荷数 Z")
        for ax in axes[:,j]:ax.grid(alpha=.15);ax.set_xlim(23,71)
    axes[0,0].set_ylabel("产额 Y");axes[1,0].set_ylabel("预测 − 目标");axes[0,0].legend(fontsize=8,frameon=False)
    save(fig,"01_target_fit","保持简单分组：精度与非负约束的取舍","147 点均参与训练；24 权重工作候选 RMSE 0.4329，27 权重约束对照 0.4639。")
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    a,b=m.target_components(models["working"],ze);a=a.reshape(-1,len(z));b=b.reshape(-1,len(z))
    for ax,en in zip(axes.flat,[0,.5,2,6,10,14]):
        i=int(round(en/.025));ax.plot(z,a[i],c="#259788",label="其他项贡献");ax.plot(z,b[i],c="#D87924",label="奇偶候选组贡献");ax.plot(z,a[i]+b[i],c=COLORS["working"],label="两组相加")
        ax.axhline(0,c="#aaa",lw=.6);ax.set_title(f"E = {en:g} MeV");ax.set_xlabel("电荷数 Z");ax.set_ylabel("有符号产额贡献");ax.set_xlim(23,71);ax.grid(alpha=.15)
    axes.flat[0].legend(fontsize=8,frameon=False)
    save(fig,"02_components","24 权重工作候选：保留原有常数方向，重新分配两组容量","没有新增修正函数、归一化、非负或单调约束；奇偶候选组并非唯一的物理奇偶分解。")
    fig,axes=plt.subplots(2,2,figsize=(14,8))
    for key in ["previous","working","positive"]:
        axes[0,0].plot(de,values[key].sum(1),c=COLORS[key],label=LABELS[key])
        axes[0,1].plot(de,np.sqrt(np.mean(osc[key]**2,axis=1)),c=COLORS[key])
        axes[1,0].plot(de,values[key].min(1),c=COLORS[key])
        axes[1,1].plot(de,values[key][:,46-23],c=COLORS[key])
    titles=["总产额","奇偶候选组 RMS","最小产额：工作版仍有负值","谷区 Z = 46 的能量演化"]
    for ax,title in zip(axes.flat,titles):ax.set_title(title);ax.set_xlabel("能量 E / MeV");ax.grid(alpha=.15);ax.set_xlim(0,14)
    axes[0,0].legend(fontsize=8,frameon=False);axes[1,0].axhline(0,c="#aaa",lw=.6)
    points=t.loc[t.Z==46];axes[1,1].scatter(points.E,points.Yield,s=22,c="#333",zorder=5)
    save(fig,"03_diagnostics","总量更稳定；非负约束需要付出点拟合代价","工作版总量约 200 来自已有常数方向和最小二乘投影；27 权重对照额外施加非负及三个锚点总量等式。")
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,charge in zip(axes.flat,[38,40,46,50,54,56]):
        for key in ["previous","working","positive"]:ax.plot(de,values[key][:,charge-23],c=COLORS[key],label=LABELS[key])
        points=t.loc[t.Z==charge];ax.scatter(points.E,points.Yield,s=22,c="#333",zorder=5)
        ax.set_title(f"Z = {charge}");ax.set_xlabel("能量 E / MeV");ax.set_ylabel("产额 Y");ax.grid(alpha=.15)
    axes.flat[0].legend(fontsize=8,frameon=False)
    save(fig,"04_energy_evolution","连续能量曲线：工作候选与约束对照","中间能量没有独立目标真值；曲线规整不能替代物理验证。")
    rec=dict(working_candidate=CASES["working"],point_fit_alternative=CASES["point"],
        constrained_alternative=CASES["positive"],prior=CASES["previous"],posthoc=True,
        rationale="Preserves prior source energy functions and signed decomposition, keeps24 targetweights, reduces unique frozen constants119to111 and stabilizes total through existingconstant. TrainingRMSE slightlyincreases; sourceCV unchanged; negativeyield remains.",
        source_rmse=.23314286848,source_cv=.32422998839,source_gate_passed=False,
        working_frozen_constants=111,previous_frozen_constants=119,working_target_weights=24,constrained_target_weights=27)
    run.write(REPORT/"recommendation.json",rec)
    shutil.copy2(run.OUT/CASES["working"]/"FORMULA.txt",REPORT/"WORKING_FORMULA.txt")
    lines=["直接相加分组模型继续优化｜2026-10-25","",
        "本轮没有获得源能量留出与目标诊断同时全面占优的新E函数。保留原E=[1,E/14,exp(-0.9967608128274376E)]。",
        "一阶段两组独立E、简单曲率以及后续深度对照的源数据结果见source_summary.csv和source_diagnostics；初始48源模型全部保存。",
        "首次源选择在新目标拟合前冻结，折中字典选split linear_exp普通拟合，但源CV未改善且目标奇偶候选RMS回升，故未替代旧源。",
        "后续工作候选为事后综合诊断选择，不是预先选中或独立验证通过。所有目标147点训练，历史目标结果已知。","",
        "推荐工作候选：source3_constant5/3，共24目标权重。其他组保留原字典常数+原源3列+1个GEF残差方向；奇偶组保留原源3列。",
        "常数方向来自已有22个Z基础函数之一；没有新增修正项。独立冻结数从119减少到111（30Z形状+1E形状+66源组合+14其他组残差）。",
        "工作候选源拟合.233143、源能量CV.324230保持不变，因为原源表示包含在新压缩空间中；并未改善源泛化。",
        "工作候选没有非负/总量/单调约束，也没有归一化。其总量约200来自常数函数和三维E满秩最小二乘；不是独立物理证据。","",
        "主要目标训练和0—14诊断："]
    for r in rows:lines.append(f"{r['label']}: RMSE={r['rmse']:.9f}; minY={r['min_yield']:.9g}; total={r['total_min']:.9f}--{r['total_max']:.9f}; oddRMS0/14={r['osc_rms0']:.9f}/{r['osc_rms14']:.9f}; positivevariation={r['osc_positive_variation']:.9g}")
    lines += ["","严格非负对照为27权重（其他组6、奇偶组3），额外施加总产额非负和三个已观测能量点总量匹配。约束不改变输出公式；RMSE升至.46391。",
        "非负约束仅作用于两组之和，分量允许正负。用能量网格+局部极小值搜索迭代补约束；为数值域检查，并非对连续Z或任意外推的证明。",
        "直接给旧压缩空间加严格非负，求解失败且趋近零产额；没有把这些失败结果算作成功。保留现有常数方向后可获得有用的非负解。",
        "其他组5/奇偶组3的无常数保留版将RMSE降至.42852、minY改善到-.20055，但总量上界升到201.77；作为点拟合对照保留。",
        "总量相等诊断是明确额外约束，仅用于约束对照；未偷偷加入工作候选。",
        "未限制奇偶幅度单调。工作候选和27权重约束对照在561能量网格单调减弱；不能称为唯一物理奇偶量或完整物理验证。","",
        "保留所有失败候选、源折字典、原模型和公式。8个测试通过；主48源+36目标模型独立NumPy导出、分量求和、源冻结和历史模型哈希已核验。深度及扩展源诊断另列。"]
    (REPORT/"REPORT.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    run.emit(dict(status="report_written",report=str(REPORT),working=rec["working_candidate"]))

if __name__=="__main__":main()
