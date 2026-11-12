"""Report every declared alternative; plot diagnostic representatives explicitly."""
from pathlib import Path
import argparse
import shutil
import run_separable_exploration as run
import run_compact_source_study as study
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from interpretability import separable_exploration as model
from interpretability.grouped_product_transfer import grid,GroupedReadout
from interpretability.mixed_product_transfer import numpy_predict as mixed_predict

OUT=run.OUT;REPORT=OUT/"report"
COLORS=["#6450aa","#3885ef","#19a6ba","#47ad62","#9dbb18","#ed9e16","#ef6235","#b62727"]
LABELS={"combined_grouped":"3个Z组合，分组","retained4_grouped":"保留4个Z组合，分组","atoms":"完整Z字典"}


def save(fig,name):
    fig.savefig(REPORT/name,dpi=160)
    plt.close(fig)


def build():
    REPORT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
        "axes.unicode_minus":False,"font.size":10})
    sources=pd.concat([pd.read_csv(OUT/f"{p}_summary.csv") for p in ["shallow","stable","depth"]],ignore_index=True)
    targets=pd.concat([pd.read_csv(OUT/f"{b}_target_summary.csv") for b in ["shallow","depth"]],ignore_index=True)
    best=targets.loc[targets.groupby(["source","mode","smooth"]).objective.idxmin()].reset_index(drop=True)
    sources.to_csv(REPORT/"all_source_candidates.csv",index=False)
    targets.to_csv(REPORT/"all_target_starts.csv",index=False);best.to_csv(REPORT/"best_per_setting.csv",index=False)
    target=pd.read_csv(OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze=target[["Z","E"]].to_numpy();truth=target.Yield.to_numpy();z=np.arange(23,72)
    energy=np.linspace(0,14,281);dense=grid(energy,z)
    # Diagnostic choice by source CV first; target mode/smoothing stated, no scientific endorsement.
    selection=study.read(OUT/"depth_selection.json")
    deep_choices=[r for r in selection["representatives"] if "x" in r["family"] and r["stability"]==1e-5]
    deep_name=min(deep_choices,key=lambda r:r["cv_rmse"])["candidate"]
    shallow_family="free8" if deep_name.startswith("free") else "mlp9"
    pair_shallow=next(r["candidate"] for r in selection["representatives"] if r["family"]==shallow_family and r["stability"]==1e-5)
    def choose(name,mode="atoms",smooth=1e-6):
        row=best.loc[(best.source==name)&(best["mode"]==mode)&(best.smooth==smooth)].iloc[0]
        return study.read(OUT/row.path/"model.json"),row
    chosen,chosen_row=choose(deep_name)
    shallow,shallow_row=choose(pair_shallow)
    first_name=study.read(OUT/"shallow_selection.json")["representatives"][0]["candidate"]
    first,first_row=choose(first_name)
    old_spec=study.read(study.BASE/"grouped_product_transfer_20261020_01/grouped/smooth_1e-06/start2/model.json")
    old=GroupedReadout.from_export(old_spec)
    old_mix=study.read(study.BASE/"mixed_product_refined_20261020_01/smooth_1e-06/start2/model.json")
    previous_compact=study.read(study.BASE/"compact_stable_study_20261020_01/transfer/r3_e5_z12_s1e-05/grouped/smooth_0/start0/model.json")
    compact=GroupedReadout.from_export(previous_compact)
    historical=[]
    for name,predictor in [("original_grouped_weak",old),("previous_mixed_weak",lambda x:mixed_predict(old_mix["source_formula"],old_mix["parameters"],x)),("previous_compact_no_target_smoothing",compact)]:
        pred=predictor(ze);values=predictor(dense).reshape(-1,49)
        historical.append(dict(model=name,rmse=study.rmse(pred,truth),
            rmse_fourteen=study.rmse(pred[-49:],truth[-49:]),total_min=float(values.sum(1).min()),total_max=float(values.sum(1).max())))
    study.write(REPORT/"historical_references.json",historical)
    study.write(REPORT/"illustrated_model.json",chosen)
    study.write(REPORT/"display_selection.json",dict(deep=deep_name,matched_shallow=pair_shallow,
        target_mode="atoms",target_smooth=1e-6,source_qualified=bool(chosen_row.source_qualified),
        reason="Among source-stability=1e-5 deep representatives, lowest source CV; diagnostic only. Same-stability shallow mate shown. All other settings reported."))

    fig,axes=plt.subplots(1,2,figsize=(14,5.7))
    for phase,color,marker in [("shallow","#999","o"),("stable","#cf942a","s"),("depth","#3677b5","^")]:
        rows=sources.loc[sources.phase==phase]
        axes[0].scatter(rows.fitted_constants,rows.cv_rmse,label=phase,c=color,marker=marker,s=44)
        axes[1].scatter(rows.amplification,rows.source_rmse,label=phase,c=color,marker=marker,s=44)
    axes[0].set_yscale("log");axes[0].axhline(.2702616063,c="#555",ls="--",lw=1,label="原数值rank4，同折重训")
    axes[0].set_xlabel("源公式常数数（含继承的Z形状）");axes[0].set_ylabel("GEF整能量留出 RMSE（对数）")
    axes[1].set_xscale("log");axes[1].axhline(.15,c="#888",ls=":");axes[1].axvline(3,c="#888",ls=":")
    axes[1].set_xlabel("最大潜在振幅误差增益（对数）");axes[1].set_ylabel("GEF拟合 RMSE")
    for ax in axes:ax.grid(alpha=.18);ax.legend(frameon=False,fontsize=9)
    fig.suptitle("源阶段：容量、留出误差与采样稳定性",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.025,"所有源候选都保留三个E函数；各留出折的Z字典只由该折GEF训练得到。常数数不等于统计自由度。",color="#555")
    fig.subplots_adjust(top=.82,bottom=.18,left=.075,right=.98,wspace=.25);save(fig,"01_source_candidates.png")

    depth=sources.loc[sources.phase=="depth"]
    fig,axes=plt.subplots(1,3,figsize=(15,5.3))
    families=["mlp9","mlp4x4","free8","free4x4"];names=["浅层36","深层36","浅层40","深层40"]
    for ax,key,title in zip(axes,["source_rmse","cv_rmse","amplification"],["GEF拟合 RMSE","整能量留出 RMSE","最大振幅误差增益"]):
        for weight,color,offset in [(0.,"#cc8e26",-.18),(1e-5,"#2878b5",.18)]:
            vals=[depth.loc[(depth.family==f)&(depth.stability==weight),key].iloc[0] for f in families]
            ax.bar(np.arange(4)+offset,vals,width=.34,color=color,label=f"源稳定性 {weight:g}")
        ax.set_xticks(np.arange(4),names,rotation=15);ax.set_title(title);ax.grid(axis="y",alpha=.16)
        if key!="source_rmse":ax.set_yscale("log")
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.07,.94),ncol=2,frameon=False)
    fig.suptitle("深度对照：同Z字典、同E参数数、同训练预算",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.025,"36参数对含显式常数E函数；40参数对的三个E函数均学习。两种设计各自比较一层/两层隐藏层。",color="#555")
    fig.subplots_adjust(top=.78,bottom=.20,left=.075,right=.98,wspace=.3);save(fig,"02_depth_comparison.png")

    fig,axes=plt.subplots(1,2,figsize=(14,5.5))
    capacity_curves=[(first_name,"#999","简单E，源惩罚0",":","^"),
                     (pair_shallow,"#cf942a","浅层36，源惩罚1e-5","--","s"),
                     (deep_name,"#2878b5","深层36，源惩罚1e-5","-","o")]
    for name,color,label,style,marker in capacity_curves:
        rows=best.loc[(best.source==name)&(best.smooth==0.)].set_index("mode").loc[list(LABELS)]
        axes[0].plot(np.arange(3),rows.rmse,marker=marker,ls=style,c=color,label=label,mfc="white")
        axes[1].plot(np.arange(3),np.maximum(abs(rows.total_min-200),abs(rows.total_max-200)),marker=marker,ls=style,c=color,label=label,mfc="white")
    for ax in axes:ax.set_xticks(np.arange(3),list(LABELS.values()),rotation=8);ax.grid(alpha=.18);ax.legend(frameon=False)
    axes[0].set_ylabel("目标训练 RMSE");axes[1].set_ylabel("总量相对200的最大偏差");axes[1].set_yscale("log")
    fig.suptitle("Z容量单独改变：E始终只有三个函数",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.025,"均未加目标平滑。完整Z字典+满秩三E锚点使训练点函数空间相同；点误差无法区分这些E表示。",color="#555")
    fig.subplots_adjust(top=.81,bottom=.20,left=.075,right=.98,wspace=.25);save(fig,"03_z_capacity.png")

    curves=[(lambda x:model.target_predict(chosen,x),"深层＋完整Z","#2878b5","-"),
            (lambda x:model.target_predict(shallow,x),"同预算浅层＋完整Z","#cf942a","--"),
            (old,"原分组弱平滑","#7659a3",":")]
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex="col",gridspec_kw={"height_ratios":[2.3,1]})
    for col,e in enumerate(sorted(target.E.unique())):
        mask=target.E.to_numpy()==e
        for predictor,label,color,style in curves:
            pred=predictor(ze)[mask]
            axes[0,col].plot(z,pred,c=color,ls=style,lw=1.6,label=label)
            axes[1,col].plot(z,pred-truth[mask],c=color,ls=style,lw=1.4)
        axes[0,col].scatter(z,truth[mask],s=20,facecolors="white",edgecolors="#222",zorder=5,label="目标标签")
        axes[0,col].set_title("热能" if e<.01 else f"{e:g} MeV")
        axes[1,col].axhline(0,c="#888",lw=.7);axes[1,col].set_xlabel("电荷数 Z")
        for ax in axes[:,col]:ax.set_xlim(28,64);ax.grid(alpha=.15)
    axes[0,0].set_ylabel("产额");axes[1,0].set_ylabel("预测−目标")
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc="upper left",bbox_to_anchor=(.06,.94),ncol=4,frameon=False)
    fig.suptitle("目标点拟合：所有147个点参与训练",x=.065,ha="left",fontsize=18,fontweight="bold")
    fig.text(.065,.02,"本图各模型均含目标平滑1e-6。新源公式未自动获得资格；目标训练拟合不等于中间能量验证。",color="#555")
    fig.subplots_adjust(top=.80,bottom=.11,left=.065,right=.98,hspace=.2,wspace=.2);save(fig,"04_target_fit.png")

    values=model.target_predict(chosen,grid(np.arange(0,15,2))).reshape(-1,49)
    fig,axes=plt.subplots(1,2,figsize=(15,7),gridspec_kw={"width_ratios":[3.2,1]})
    for e,v,color in zip(np.arange(0,15,2),values,COLORS):
        for ax in axes:ax.plot(z,v,c=color,lw=1.8,ls="--" if e in [0,14] else "-",label=f"{e} MeV")
    axes[0].set_xlim(23,71);axes[0].set_ylim(bottom=0);axes[0].set_ylabel("产额")
    axes[1].set_xlim(43,49);axes[1].set_ylim(0,max(values[:,20:27].max()*1.15,.1));axes[1].set_title("谷区放大")
    for ax in axes:ax.grid(alpha=.15);ax.set_xlabel("电荷数 Z")
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc="upper left",bbox_to_anchor=(.07,.85),ncol=4,frameon=False)
    fig.suptitle("深层诊断代表：完整Z字典＋目标弱平滑",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.90,f"{deep_name}；目标RMSE={chosen_row.rmse:.4f}；总量{chosen_row.total_min:.2f}—{chosen_row.total_max:.2f}；源合格={chosen_row.source_qualified}。",color="#555")
    fig.text(.075,.035,"没有归一化、指定奇偶截止或单调。中间能量没有独立目标真值。",color="#555")
    fig.subplots_adjust(top=.69,bottom=.14,left=.075,right=.98,wspace=.2);save(fig,"05_every2MeV.png")

    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,charge in zip(axes.flat,[38,40,46,50,54,56]):
        index=charge-23
        for predictor,label,color,style in curves:
            ax.plot(energy,predictor(dense).reshape(-1,49)[:,index],c=color,ls=style,label=label,lw=1.8)
        pts=target.loc[target.Z==charge];ax.scatter(pts.E,pts.Yield,s=23,facecolors="white",edgecolors="#222",zorder=5)
        ax.set_title(f"Z={charge}");ax.set_xlabel("能量 E / MeV");ax.set_ylabel("产额");ax.grid(alpha=.15)
    h,l=axes.flat[0].get_legend_handles_labels();fig.legend(h,l,loc="upper left",bbox_to_anchor=(.06,.94),ncol=3,frameon=False)
    fig.suptitle("连续能量曲线：深度是否改善区间形状",x=.065,ha="left",fontsize=18,fontweight="bold")
    fig.subplots_adjust(top=.82,bottom=.10,left=.065,right=.98,hspace=.35,wspace=.25);save(fig,"06_energy_curves.png")

    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for name,color,label,style,marker in capacity_curves:
        for ax,smooth in zip(axes,[0.,1e-6]):
            fitted,row=choose(name,smooth=smooth);v=model.target_predict(fitted,dense).reshape(-1,49)
            ax.plot(energy,v.sum(1),c=color,ls=style,lw=1.8,label=label)
    for ax in axes:
        ax.plot(energy,old(dense).reshape(-1,49).sum(1),c="#7659a3",ls=":",label="原分组弱平滑")
        ax.axhline(200,c="#888",ls=":",lw=.8);ax.legend(frameon=False,fontsize=9)
        ax.set_xlabel("能量 E / MeV");ax.set_ylabel("49个电荷产额之和");ax.grid(alpha=.15)
    axes[0].set_title("新模型无目标平滑");axes[1].set_title("新模型目标平滑1e-6")
    fig.suptitle("保留Z容量后的总量漂移",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.025,"左右纵轴范围不同。所有新模型均使用完整Z字典；总量稳定不代表各电荷形状正确。",color="#555")
    fig.subplots_adjust(top=.80,bottom=.17,left=.075,right=.98,wspace=.25);save(fig,"07_totals.png")

    forty_shallow,fs_row=choose("free8_s1e-05",smooth=0.)
    forty_deep,fd_row=choose("free4x4_s1e-05",smooth=0.)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,charge in zip(axes.flat,[38,40,46,50,54,56]):
        index=charge-23
        for fitted,label,color,style in [(forty_shallow,"一层隐藏层，40个E参数","#d18c22","--"),
                                        (forty_deep,"两层隐藏层，40个E参数","#2679b8","-")]:
            vals=model.target_predict(fitted,dense).reshape(-1,49)
            ax.plot(energy,vals[:,index],c=color,ls=style,lw=1.8,label=label)
        pts=target.loc[target.Z==charge]
        ax.scatter(pts.E,pts.Yield,s=25,facecolors="white",edgecolors="#222",zorder=5)
        ax.set_title(f"Z={charge}");ax.set_xlabel("能量 E / MeV");ax.set_ylabel("产额");ax.grid(alpha=.15)
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.06,.93),ncol=2,frameon=False)
    fig.suptitle("40参数对照：三个E输出均学习，二阶段不加平滑",x=.065,ha="left",fontsize=18,fontweight="bold")
    fig.text(.065,.025,"源稳定性惩罚均为1e-5；目标RMSE均约0.399、14MeV约0.111。中间形状仍不同，源留出未过门槛。",color="#555")
    fig.subplots_adjust(top=.80,bottom=.13,left=.065,right=.98,hspace=.35,wspace=.25)
    save(fig,"08_forty_parameter_pair.png")

    lines=["Z/E容量解耦与深度对照（2026-10-21）","",
        f"源全量候选{len(sources)}，每候选7折整能量留出；目标模型{len(targets)}。",
        f"合格源候选{int(sources.qualified.sum())}；通过联合诊断门槛的目标模型{int(targets.joint_diagnostic_pass.sum())}。",
        "源门槛：GEF拟合<=.15、CV<=原数值rank4同折CV的110%、误差增益<=3、无不可见E方向。",
        "全部目标147点训练；目标误差不是泛化误差。新源选择仅用GEF，按批次先冻结后目标拟合。",
        "所有阶段属于有历史数据使用的探索。深度候选在浅层失败后按用户要求执行。",
        "",
        "源阶段逐候选："]
    for r in sources.to_dict("records"):
        lines.append(f"{r['candidate']}: 常数={r['fitted_constants']}, GEF={r['source_rmse']:.6f}, CV={r['cv_rmse']:.6f}, 增益={r['amplification']:.3f}, 全量停止={r['full_success']}, 留出停止={r['fold_success']}/7, 合格={r['qualified']}")
    lines+=["","二阶段每设置最佳完整训练目标（3起点）："]
    for r in best.to_dict("records"):
        lines.append(f"{r['source']} / {r['mode']} / smooth={r['smooth']:g}: RMSE={r['rmse']:.6f}, 14MeV={r['rmse_fourteen']:.6f}, 总量={r['total_min']:.3f}—{r['total_max']:.3f}, 参数={r['nominal_weights']}, 设计秩={r['target_rank']}")
    lines+=["",
        "结构说明：Y=[F_Z^T W g_E]^2；独立E函数始终3个。目标阶段冻结所有源形状与E网络。",
        "retained4用三个源拟合Z函数加一个仅由GEF源残差学习的Z方向，不使用目标标签构造。",
        "atoms使用完整Z原子字典；参数更多，但没有增加E不可见方向。全部Z原子形状来自同折既有GEF训练。",
        "深度只改变E分支：含常数对为1→9→2 vs 1→4→4→2（均36参数）；自由输出对为1→8→3 vs 1→4→4→3（均40参数）。",
        "隐藏层tanh，最后一层线性且无偏置；输出平方不变。深层模型仍是完整嵌套解析式。",
        "源稳定性mean(K^2)与目标能量曲率均为显式数值先验，不是物理定律或独立发现。",
        "同一完整Z字典及满秩三个E锚点时，不同E基底给出相同目标训练函数空间，数据项训练误差不能鉴别E插值。",
        "同参数数不等于同有效自由度或同优化难度。部分源优化达到预算，不能据此证明深度普遍无效。",
        "保留第四个Z方向另增加一列源派生系数（本例21个），未计入基础三函数源公式常数；完整Z字典读出有63个目标参数。",
        "原187常数模型与备份保留，中间目标无独立真值；没有归一化、奇偶输入、固定频率或硬截止。",
        "",
        "结果判断：明确的拟合收益来自增加Z读出的形状容量；新完整Z字典14MeV RMSE约.111，原分组约.367。",
        "40参数E对照均加源稳定性1e-5且无目标平滑，浅/深目标RMSE同为.398586，总量198.89—202.84 / 198.22—204.34。",
        "同对源整能量CV为1.15781 / 1.41514，均差于原数值rank4的.27026。36参数对也没有一致深度收益。",
        "自由输出深层无源惩罚的CV虽改善至.38227，但全量源采样增益约984，目标无平滑总量可超21万；不能只按CV单指标认可。",
        "全部8个深度对照全量源拟合达到500评价预算，结果是预算内检查点。有限试验不证明深度普遍无效。",
        "因此保留这些拟合候选与阴性结果，不替换原一阶段；连续曲线仍有回弯，尚未确认可靠的中间能量演化。",
        "数值诊断：自由输出深层无源稳定性失败组还存在浮点抵消，代数重排在稠密整数Z网格上最大改变约1.47e-4；外部权重可达约304万。导出保持训练时的乘法次序，另存numerical_association_diagnostic.json，不把重排差异静默吞入容差。"]
    (REPORT/"REPORT.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    study.write(REPORT/"completion.json",dict(status="awaiting_validation",source_candidates=len(sources),
        source_fold_models=7*len(sources),target_models=len(targets),qualified_sources=int(sources.qualified.sum()),
        joint_diagnostic_passes=int(targets.joint_diagnostic_pass.sum()),scientific_goal_confirmed=False,
        illustrated_source=deep_name,figures=8))
    study.emit(dict(event="report_ready",output=str(REPORT),illustrated=chosen_row.to_dict(),
        matched_shallow=shallow_row.to_dict(),qualified_sources=int(sources.qualified.sum())))


if __name__=="__main__":build()
