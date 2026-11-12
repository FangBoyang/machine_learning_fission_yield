"""Summarize all declared compact-source trials, including failed candidates."""
from pathlib import Path
import os,json,shutil,argparse
import numpy as np
import pandas as pd
import run_compact_source_study as study
os.environ.setdefault("MPLCONFIGDIR",str(study.ROOT/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from interpretability.grouped_product_transfer import GroupedReadout,grid
from interpretability.product_symbolic import numpy_predict,write_formula
from interpretability.mixed_product_transfer import numpy_predict as mixed_predict

BASE=study.BASE
RUNS={stage:BASE/name for stage,name in [
    ("A","compact_source_study_20261020_01"),
    ("B","compact_joint_study_20261020_01"),
    ("C","compact_stable_study_20261020_01")]}
OUT=BASE/"compact_transfer_summary_20261020_01"
COLORS=["#5143a7","#4689e8","#19a9b5","#49ae4b","#99b524","#e99b22","#ef5a24","#ab2014"]
plt.rcParams.update({"font.family":FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),
                     "font.size":11,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False})

def save(fig,name):
    fig.savefig(OUT/name,dpi=160,facecolor="white");plt.close(fig)

def run(refresh=False):
    OUT.mkdir(exist_ok=refresh)
    selections={stage:study.read(path/"selection.json") for stage,path in RUNS.items()}
    sources=pd.concat([pd.read_csv(path/"source_summary.csv").assign(stage=stage)
                       for stage,path in RUNS.items()],ignore_index=True)
    transfers=pd.concat([pd.read_csv(path/"transfer_summary.csv").assign(stage=stage)
                         for stage,path in RUNS.items()],ignore_index=True)
    sources.to_csv(OUT/"source_candidates.csv",index=False)
    transfers.to_csv(OUT/"all_target_starts.csv",index=False)
    best=transfers.loc[transfers.groupby(["stage","source","mode","smooth"]).objective.idxmin()].copy()
    best.to_csv(OUT/"target_summary.csv",index=False)
    target=pd.read_csv(RUNS["C"]/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze,y=target[["Z","E"]].to_numpy(),target.Yield.to_numpy()
    gef=pd.read_csv(RUNS["C"]/"source.csv",float_precision="round_trip").sort_values(["E","Z"])
    charge=np.arange(23,72);energy=np.linspace(0,14,281);dense=grid(energy)
    old_group=GroupedReadout.from_export(study.read(
        BASE/"grouped_product_transfer_20261020_01/grouped/smooth_1e-06/start2/model.json"))
    old_mixed=study.read(BASE/"mixed_product_refined_20261020_01/smooth_1e-06/start2/model.json")
    old_source=study.read(BASE/"stage1_product_screen_20261020_01/selected_formula/formula.json")
    def old_mix(x):return mixed_predict(old_mixed["source_formula"],old_mixed["parameters"],x)
    def model(stage,source,smooth=0.,mode="grouped"):
        row=best.loc[(best.stage==stage)&(best.source==source)&(best.smooth==smooth)&(best["mode"]==mode)].iloc[0]
        return GroupedReadout.from_export(study.read(RUNS[stage]/"transfer"/row.model/"model.json")),row
    primary=selections["C"]["primary"]
    main,main_row=model("C",primary)
    smooth_main,smooth_row=model("C",primary,1e-6)
    stable_name="r3_e5_z12_s1e-05";raw_name="r3_e5_z12_s0"
    stable,stable_row=model("C",stable_name)
    raw,raw_row=model("C",raw_name)
    new_spec=study.read(RUNS["C"]/"source/full"/primary/"formula.json")
    source_table=sources.loc[sources.stage=="C"]
    marker={2:"o",3:"s",4:"^"}
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for q,color in [(2,"#27886c"),(3,"#286bb1"),(4,"#b56c24")]:
        data=sources.loc[sources.energy_dimension==q]
        axes[0].scatter(data.fitted_constants,data.cv_rmse,c=color,marker=marker[q],s=45,label=f"E维数 {q}",alpha=.8)
        axes[1].scatter(data.amplification,data.source_rmse,c=color,marker=marker[q],s=45,label=f"E维数 {q}",alpha=.8)
    for _,r in source_table.iterrows():
        label="C：稳定性惩罚" if "s1e" in r.candidate else "C：无稳定性惩罚"
        axes[0].annotate(label,(r.fitted_constants,r.cv_rmse),xytext=(-8,18 if "s1e" in r.candidate else -20),
                         textcoords="offset points",fontsize=9,ha="right")
    axes[0].axhline(selections["C"]["numeric_rank4_whole_energy_cv_rmse"],c="#888",ls="--",lw=1,label="原数值秩4结构，同折重训")
    axes[0].axhline(selections["C"]["linear_yield_whole_energy_cv_rmse"],c="#999",ls=":",lw=1,label="GEF线性插值")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("源拟合常数数量");axes[0].set_ylabel("整能量切片留出 RMSE（对数）")
    axes[1].axvline(3,c="#888",ls=":",lw=1);axes[1].axhline(.15,c="#888",ls=":",lw=1)
    axes[1].set_xscale("log");axes[1].set_xlabel("可识别部分的最大振幅误差增益（对数）")
    axes[1].set_ylabel("GEF训练 RMSE")
    for ax in axes:ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle("一阶段：复杂度、整能量留出和采样稳定性一起检查",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.045,"A：小字典；B：联合校准；C：适度增加Z项并比较稳定性惩罚。E维数4仍有不可见方向，其增益不是全问题上界。",color="#555",fontsize=10)
    fig.subplots_adjust(top=.81,bottom=.18,left=.075,right=.98,wspace=.27)
    save(fig,"01_source_selection.png")

    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    selected_es=np.array(sorted(gef.E.unique()))[[0,1,4,8]]
    for ax,e in zip(axes.flat,selected_es):
        points=gef.loc[gef.E==e]
        x=points[["Z","E"]].to_numpy()
        ax.plot(charge,numpy_predict(old_source,x),c="#888",ls="--",label="原187常数公式")
        for name,label,color in [(raw_name,"C：无稳定性惩罚","#cc8128"),(stable_name,"C：源稳定性惩罚","#286bb1")]:
            spec=study.read(RUNS["C"]/"source/full"/name/"formula.json")
            ax.plot(charge,numpy_predict(spec,x),c=color,lw=1.7,label=label)
        ax.scatter(charge,points.Yield,s=18,facecolors="white",edgecolors="#222",label="GEF数据",zorder=5)
        ax.set_title("热能GEF" if e<.01 else f"{e:.1f} MeV GEF")
        ax.set_xlim(28,64);ax.set_xlabel("电荷数 Z");ax.set_ylabel("产额");ax.grid(alpha=.15)
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.065,.94),ncol=4,frameon=False)
    fig.suptitle("源公式压缩后的拟合代价",x=.07,ha="left",fontsize=18,fontweight="bold")
    fig.text(.07,.02,"本图是全GEF拟合；留出误差见选型图。GEF低能切片为0.6 MeV，目标低能标签为0.5 MeV。",color="#555")
    fig.subplots_adjust(top=.83,bottom=.10,left=.07,right=.98,hspace=.33,wspace=.2)
    save(fig,"02_source_fit.png")

    curves=[(stable,"C：源稳定性惩罚","#286bb1","-"),(raw,"C：无稳定性惩罚","#cc8128","-"),
            (old_group,"原分组，目标弱平滑","#7155a6","--"),(old_mix,"上一版混合边","#27886c",":")]
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex="col",gridspec_kw={"height_ratios":[2.3,1]})
    for col,e in enumerate(sorted(target.E.unique())):
        mask=target.E.to_numpy()==e
        for predictor,label,color,style in curves:
            prediction=predictor(ze)[mask]
            axes[0,col].plot(charge,prediction,c=color,ls=style,lw=1.7,label=label)
            axes[1,col].plot(charge,prediction-y[mask],c=color,ls=style,lw=1.4)
        axes[0,col].scatter(charge,y[mask],s=22,facecolors="white",edgecolors="#222",zorder=5,label="目标标签")
        axes[0,col].set_title("热能目标" if e<.01 else f"{e:g} MeV")
        axes[1,col].axhline(0,c="#888",lw=.7)
        axes[1,col].set_xlabel("电荷数 Z")
        for ax in axes[:,col]:ax.set_xlim(28,64);ax.grid(alpha=.15)
    axes[0,0].set_ylabel("产额");axes[1,0].set_ylabel("预测 − 目标")
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.06,.94),ncol=3,frameon=False)
    fig.suptitle("二阶段：只冻结源函数、拟合连接权重",x=.065,ha="left",fontsize=18,fontweight="bold")
    fig.text(.065,.02,"新C模型均未加目标能量平滑；旧两模型含目标弱平滑，作为历史参考。147点全部参与训练。",color="#555")
    fig.subplots_adjust(top=.78,bottom=.11,left=.065,right=.98,hspace=.2,wspace=.2)
    save(fig,"03_target_fit.png")

    every=np.arange(0,15,2);values=main(grid(every)).reshape(-1,49)
    fig,axes=plt.subplots(1,2,figsize=(15,7),gridspec_kw={"width_ratios":[3.2,1]})
    for e,v,color in zip(every,values,COLORS):
        for ax in axes:
            ax.plot(charge,v,c=color,lw=1.8,ls="--" if e in [0,14] else "-",label=f"{e} MeV")
            ax.grid(alpha=.15);ax.set_xlabel("电荷数 Z")
    axes[0].set_xlim(23,71);axes[0].set_ylim(bottom=0);axes[0].set_ylabel("产额")
    axes[1].set_xlim(43,49);axes[1].set_ylim(0,max(values[:,20:27].max()*1.15,.1));axes[1].set_title("谷区放大")
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.07,.85),ncol=4,frameon=False)
    fig.suptitle("110 常数诊断模型（未通过源选型门槛）",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.90,f"目标RMSE={main_row.rmse:.4f}；全能量总量 {main_row.total_min:.2f}—{main_row.total_max:.2f}；二阶段无平滑。",color="#555")
    fig.text(.075,.035,"没有指定奇偶截止、单调或归一化。中间能量无独立目标真值；源阶段选择不依据这张图。",color="#555")
    fig.subplots_adjust(top=.69,bottom=.14,left=.075,right=.98,wspace=.2)
    save(fig,"04_every2MeV.png")

    fig,axes=plt.subplots(2,3,figsize=(15,8))
    pdense=main(dense).reshape(-1,49);sdense=smooth_main(dense).reshape(-1,49)
    odense=old_group(dense).reshape(-1,49);mdense=old_mix(dense).reshape(-1,49)
    for ax,z in zip(axes.flat,[38,40,46,50,54,56]):
        index=z-23
        for vals,label,color,style in [(pdense,"新C，无目标平滑","#286bb1","-"),
                (sdense,"新C，目标平滑1e-6","#cc8128","--"),
                (odense,"原分组弱平滑","#7155a6",":"),
                (mdense,"上一版混合边","#27886c","--")]:
            ax.plot(energy,vals[:,index],c=color,ls=style,lw=1.7,label=label)
        points=target.loc[target.Z==z]
        ax.scatter(points.E,points.Yield,s=24,facecolors="white",edgecolors="#222",zorder=5)
        ax.set_title(f"Z={z}");ax.set_xlabel("能量 E / MeV");ax.set_ylabel("产额");ax.grid(alpha=.15)
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.065,.94),ncol=4,frameon=False)
    fig.suptitle("中间能量演化：同时看拟合和趋势",x=.07,ha="left",fontsize=18,fontweight="bold")
    fig.subplots_adjust(top=.82,bottom=.10,left=.07,right=.98,hspace=.35,wspace=.25)
    save(fig,"05_energy_curves.png")

    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for stage,name,label,color in [
        ("A",selections["A"]["primary"],"A：小字典","#aaa"),
        ("B",selections["B"]["primary"],"B：联合小字典","#7155a6"),
        ("C",raw_name,"C：无源稳定性惩罚","#cc8128"),
        ("C",stable_name,"C：有源稳定性惩罚","#286bb1")]:
        for ax,smooth in zip(axes,[0.,1e-6]):
            m,row=model(stage,name,smooth)
            ax.plot(energy,m(dense).reshape(-1,49).sum(1),c=color,lw=1.8,label=label)
    for ax in axes:
        ax.plot(energy,mdense.sum(1),c="#27886c",ls=":",label="上一版混合边")
        ax.axhline(200,c="#888",ls=":",lw=.8)
        ax.set_xlabel("能量 E / MeV");ax.set_ylabel("49个电荷产额之和");ax.grid(alpha=.15)
        ax.legend(frameon=False,fontsize=9)
    axes[0].set_title("二阶段不加平滑");axes[1].set_title("二阶段统一平滑1e-6")
    fig.suptitle("总量漂移检查：所有模型均未做归一化",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.025,"左右两图采用不同纵轴范围；总量接近200不代表各电荷的能量演化已通过验证。",color="#555")
    fig.subplots_adjust(top=.80,bottom=.17,left=.075,right=.98,wspace=.25)
    save(fig,"06_totals.png")

    fig,ax=plt.subplots(figsize=(11,5.5))
    for name,label,color in [(raw_name,"C：无源稳定性惩罚","#cc8128"),(stable_name,"C：有源稳定性惩罚","#286bb1")]:
        geometry=study.read(RUNS["C"]/"source/full"/name/"energy_geometry.json")
        ax.plot(energy,geometry["identifiable_l2_gain"],c=color,lw=2,label=label)
    ax.axhline(3,c="#888",ls=":",lw=1,label="预先声明的筛选上限3")
    ax.set_xlabel("能量 E / MeV");ax.set_ylabel("潜在振幅误差增益");ax.grid(alpha=.15);ax.legend(frameon=False)
    fig.suptitle("源训练中的采样稳定性约束",x=.10,ha="left",fontsize=18,fontweight="bold")
    fig.text(.10,.035,"该项是基于三个已知能量坐标的显式数值先验，不使用目标产额；它不保证总产额恒定。",color="#555")
    fig.subplots_adjust(top=.81,bottom=.18,left=.10,right=.98)
    save(fig,"07_sampling_gain.png")

    historical=[]
    for name,predictor in [("previous_grouped_weak",old_group),("previous_mixed_weak",old_mix)]:
        pred=predictor(ze);v=predictor(dense).reshape(-1,49)
        row=dict(model=name,rmse=study.rmse(pred,y),total_min=float(v.sum(1).min()),total_max=float(v.sum(1).max()))
        for e,label in zip(sorted(target.E.unique()),["thermal","half","fourteen"]):
            mask=target.E.to_numpy()==e;row["rmse_"+label]=study.rmse(pred[mask],y[mask])
        historical.append(row)
    study.write(OUT/"historical_references.json",historical)
    lines=["复杂度感知的一阶段重训与二阶段迁移（2026-10-20）","",
        f"C阶段源选择：{primary}；通过预设资格门槛：{selections['C']['primary_is_qualified']}。",
        "门槛：GEF RMSE<=0.15、E独立维数<=3且无不可见方向、最大振幅误差增益<=3。",
        "资格内先找最好整能量CV，取误差在其110%以内的最小公式；无资格时只展示诊断代表，不认定优化成功。",
        "",
        "阶段A：27候选，Z添加4/6/8项，E直接2/3/4函数，Z形状搜索后固定。",
        "阶段B：5候选，联合校准小Z字典，E由4/5个基础项混合成2/3/4个函数。",
        "阶段C：2候选，Z添加12项，E五基础项混合成三个函数；比较源稳定性惩罚0/1e-5。",
        "每个候选7个整能量留出折，发现函数及校准均只使用该折训练GEF。共34全量候选和238折模型。",
        "各阶段是依源诊断逐步展开的探索，不是独立确认试验。GEF数据历史已被反复使用。",
        "所有源选择在任何本轮目标拟合之前冻结；三个目标能量坐标可用于稳定性检查，目标产额不参与源训练。",
        "",
        "复杂度与源性能："]
    for _,r in sources.loc[(sources.stage=="C")|((sources.stage=="B")&(sources.candidate==selections["B"]["primary"]))].iterrows():
        lines.append(f"{r.stage}/{r.candidate}: 常数{r.fitted_constants}, E维{r.energy_dimension}, GEF RMSE={r.source_rmse:.6f}, CV={r.cv_rmse:.6f}, 增益={r.amplification:.3f}, 合格={r.qualified}")
    lines.extend([f"同折重训的原数值秩4架构CV={selections['C']['numeric_rank4_whole_energy_cv_rmse']:.6f}；线性产额插值CV={selections['C']['linear_yield_whole_energy_cv_rmse']:.6f}。",
        "原187常数公式全GEF RMSE=0.062470；不是本轮新公式，也没有将它在已见数据的误差当作留出误差。",
        "",
        "C组二阶段（全部147点训练，无目标留出）："])
    for _,r in best.loc[(best.stage=="C")&(best["mode"]=="grouped")].iterrows():
        lines.append(f"{r.source}, 目标平滑{r.smooth:g}: RMSE={r.rmse:.6f}, 热/0.5/14={r.rmse_thermal:.6f}/{r.rmse_half:.6f}/{r.rmse_fourteen:.6f}, 总量={r.total_min:.3f}—{r.total_max:.3f}, 不可见方向={r.target_invisible_directions}")
    lines.extend(["",
        "固定源原子和混合系数，仅拟合外部共享或分组读出；没有奇偶输入、固定频率、14MeV截止或归一化。",
        "分组为源学习出的完整高频原子（归一化Z频率>=55），探索性规则，不能解释成唯一物理机制。",
        "C源稳定性项=lambda*mean(K(E)^2)，K(E)=g(E)[g(E_anchors)]^{-1}；对可逆换基不变。",
        "这是显式数值先验。消除零空间、降低振幅噪声增益均不能保证正确的中间总量、峰形或奇偶演化。",
        "原子数量与拟合常数分开报告；联合分解仍有可逆换基冗余，常数数不是统计有效自由度。",
        "部分源优化达到预算，停止状态逐候选记录；不声称全局最优。三目标起点共享源，不是统计置信区间。",
        "所有新阶段和旧结果保留，未覆盖原一阶段。中间目标没有独立真值。",
        "",
        "结果判断：本轮没有通过源资格门槛的候选，不替换原187常数公式。",
        "110常数的源稳定版本降低了采样误差增益和目标总量漂移，但目标低能拟合和GEF整能量留出明显变差。",
        "稳定性改善主要有同规模源惩罚消融的支持，不能全部归因于删项；该惩罚仍是显式先验。",
        "降秩4到3也把每组可迁移Z形状组合从4减到3，源E容量与目标Z容量同时改变，不能作E复杂度的单因素结论。",
        "固定Z的连续能量图仍有回弯。保留Z容量、单独限制E容量是后续建议，本轮尚未做这一解耦对照。",
        "C稳定候选全量拟合满足求解器停止判据，但7个留出折仅1折满足，其余6折达到900评价预算；留出劣化也含优化预算限制。",
    ])
    (OUT/"REPORT.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    write_formula(OUT/"selected_source_formula",new_spec)
    shutil.copy2(RUNS["C"]/"transfer"/main_row.model/"model.json",OUT/"illustrated_target_model.json")
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    study.write(OUT/"completion.json",dict(status="awaiting_validation",primary=primary,
        primary_is_qualified=selections["C"]["primary_is_qualified"],source_candidates=34,source_fold_models=238,
        target_models=len(transfers),figures=7,illustrated_target=main_row.model,
        selection=selections,source_target_joint_goal_confirmed=False))
    study.emit(dict(status="awaiting_validation",output=str(OUT),source_C=source_table.to_dict("records"),
                    target_C=best.loc[(best.stage=="C")&(best["mode"]=="grouped")].to_dict("records")))

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--refresh",action="store_true")
    run(parser.parse_args().refresh)
