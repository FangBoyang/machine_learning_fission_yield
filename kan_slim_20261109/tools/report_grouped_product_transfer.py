"""Report the declared grouped-readout experiment, including its limitations."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"pipeline/output/interpretability"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
sys.path.insert(0, str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from interpretability.grouped_product_transfer import GroupedReadout, grid, factors
from interpretability.mixed_product_transfer import numpy_predict as mixed_predict

FONT = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update({"font.family": FONT.get_name(), "axes.unicode_minus": False,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.facecolor": "white"})
COLORS = ["#5143a7", "#4689e8", "#19a9b5", "#49ae4b", "#99b524", "#e99b22", "#ef5a24", "#ab2014"]
ECURVES = np.arange(0, 15, 2)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    run_dir, out = BASE/args.run_id, BASE/args.output
    out.mkdir(parents=True, exist_ok=args.refresh)
    protocol = read(run_dir/"protocol.json")
    assert protocol["status"] == "training_complete"
    scores = pd.read_csv(run_dir/"scores.csv")
    selected = read(run_dir/"selected_starts.json")
    target = pd.read_csv(run_dir/"target.csv", float_precision="round_trip").sort_values(["E","Z"])
    ze, y = target[["Z","E"]].to_numpy(), target.Yield.to_numpy()
    z = np.arange(23,72)
    de = np.linspace(0,14,281)
    dx, cx = grid(de), grid(ECURVES)
    models = {name: GroupedReadout.from_export(read(run_dir/name/"model.json")) for name in scores.model}
    chosen = {key: models[name] for key,name in selected.items()}
    dense = {key: model(dx).reshape(-1,49) for key,model in chosen.items()}
    fits = {key: model(ze) for key,model in chosen.items()}
    curves = {key: model(cx).reshape(-1,49) for key,model in chosen.items()}
    bands = {key: np.stack([models[name](dx).reshape(-1,49)
                          for name in scores.loc[scores.model.str.startswith(key+"/"),"model"]])
             for key in selected}
    cbands = {key: np.stack([models[name](cx).reshape(-1,49)
                           for name in scores.loc[scores.model.str.startswith(key+"/"),"model"]])
              for key in selected}
    mixed_path = BASE/"mixed_product_refined_20261020_01/smooth_1e-06/start2/model.json"
    mixed = read(mixed_path)
    mixed_fit = mixed_predict(mixed["source_formula"], mixed["parameters"], ze)
    mixed_dense = mixed_predict(mixed["source_formula"], mixed["parameters"], dx).reshape(-1,49)
    source = GroupedReadout(read(run_dir/"frozen_source/formula.json"))
    source_dense = source(dx).reshape(-1,49)
    rows = []
    for key, name in selected.items():
        row = scores.loc[scores.model==name].iloc[0].to_dict()
        group = scores.loc[scores.model.str.startswith(key+"/")]
        row.update(case=key, converged_starts=int(group.success.sum()),
                   restart_rmse_min=float(group.rmse.min()), restart_rmse_max=float(group.rmse.max()),
                   all_starts_total_min=float(group.total_min.min()), all_starts_total_max=float(group.total_max.max()))
        rows.append(row)
    reference = dict(case="previous_mixed_1e-06", model=str(mixed_path),
                     rmse=float(np.sqrt(np.mean((mixed_fit-y)**2))),
                     total_min=float(mixed_dense.sum(1).min()), total_max=float(mixed_dense.sum(1).max()))
    for energy, name in zip(sorted(target.E.unique()),["thermal","half","fourteen"]):
        mask=target.E.to_numpy()==energy
        residual=mixed_fit[mask]-y[mask]
        reference["rmse_"+name]=float(np.sqrt(np.mean(residual**2)))
        reference["d3_error_"+name]=float(np.sqrt(np.mean(np.diff(residual,n=3)**2)))
    summary=pd.DataFrame(rows+[reference])
    summary.to_csv(out/"summary.csv",index=False)
    scores.to_csv(out/"all_starts.csv",index=False)
    target.to_csv(out/"target.csv",index=False)
    illustrate="grouped/smooth_1e-06"
    control="shared/smooth_1e-06"
    chart_cases=[(control,"共享连接对照","#d6822b","--"),
                 (illustrate,"分组连接","#286bb1","-"),
                 ("previous_mixed_1e-06","上一版混合边","#27886c",":")]
    all_fits={**fits,"previous_mixed_1e-06":mixed_fit}
    fig,axes=plt.subplots(2,3,figsize=(15,8),gridspec_kw={"height_ratios":[2.4,1]},sharex="col")
    for j,energy in enumerate(sorted(target.E.unique())):
        mask=target.E.to_numpy()==energy
        for key,label,color,style in chart_cases:
            axes[0,j].plot(z,all_fits[key][mask],label=label,c=color,ls=style,lw=1.8)
            axes[1,j].plot(z,all_fits[key][mask]-y[mask],c=color,ls=style,lw=1.4)
        axes[0,j].scatter(z,y[mask],s=23,facecolors="white",edgecolors="#222",zorder=5,label="目标数据")
        axes[0,j].set_title("热中子" if energy<.01 else f"{energy:g} MeV")
        axes[0,j].set_ylim(-.15,max(y.max(),*(a.max() for a in all_fits.values()))*1.06)
        axes[1,j].axhline(0,c="#777",lw=.7)
        axes[1,j].set_xlabel("电荷数 Z")
        for ax in axes[:,j]:
            ax.set_xlim(28,64);ax.grid(alpha=.15)
    axes[0,0].set_ylabel("电荷产额");axes[1,0].set_ylabel("预测 − 目标")
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.065,.93),ncol=4,frameon=False)
    fig.suptitle("目标点拟合：分组连接与两类对照",x=.07,ha="left",fontsize=19,fontweight="bold")
    fig.text(.07,.02,"本轮两结构均用 λ=1e-6；147点全部训练。上一版混合边为历史参考，结构与优化过程不同。",color="#555")
    fig.subplots_adjust(top=.81,bottom=.10,left=.07,right=.98,hspace=.2,wspace=.22)
    fig.savefig(out/"01_target_fit.png",dpi=160);plt.close(fig)

    # Same complete axis ranges for all three grouped evolution charts.
    grouped_keys=[f"grouped/smooth_{v:g}" for v in (0.,1e-6,1e-5)]
    ymax=max(y.max(),*(cbands[k].max() for k in grouped_keys))*1.08
    valleymax=max(cbands[k][:,:,20:27].max() for k in grouped_keys)*1.08
    for index,key in enumerate(grouped_keys,2):
        row=summary.loc[summary.case==key].iloc[0]
        values,envelope=curves[key],cbands[key]
        fig,axes=plt.subplots(1,2,figsize=(15,7),gridspec_kw={"width_ratios":[3.2,1],"wspace":.18})
        for j,(energy,color) in enumerate(zip(ECURVES,COLORS)):
            for ax in axes:
                ax.fill_between(z,envelope[:,j].min(0),envelope[:,j].max(0),color=color,alpha=.12,lw=0)
                ax.plot(z,values[j],c=color,lw=1.8,ls="--" if energy in (0,14) else "-",
                        label="0 MeV（近似热中子）" if energy==0 else f"{energy} MeV")
                ax.set_xlabel("电荷数 Z");ax.grid(alpha=.15)
        axes[0].set_xlim(23,71);axes[0].set_ylim(-.1,ymax);axes[0].set_ylabel("电荷产额")
        axes[1].set_xlim(43,49);axes[1].set_ylim(-.03,valleymax);axes[1].set_title("谷区放大")
        smooth=float(row.smooth)
        caption="仅目标点，无平滑" if not smooth else f"能量平滑 λ={smooth:g}"
        fig.suptitle(f"分组连接｜{caption}",x=.08,ha="left",fontsize=19,fontweight="bold")
        fig.text(.08,.90,f"RMSE={row.rmse:.4f}；所示起点总量 {row.total_min:.2f}—{row.total_max:.2f}；三图采用相同坐标。",color="#555")
        h,l=axes[0].get_legend_handles_labels()
        fig.legend(h,l,loc="upper left",bbox_to_anchor=(.075,.88),ncol=4,frameon=False)
        fig.text(.08,.055,"实线为完整训练目标最低的起点；浅带为三个优化起点范围，不是置信区间。",color="#555")
        fig.text(.08,.022,"源187常数固定，无新增基函数、奇偶截止、单调或归一化约束；中间能量无独立真值。",color="#555")
        fig.subplots_adjust(top=.69,bottom=.17,left=.08,right=.98)
        fig.savefig(out/f"0{index}_grouped_{smooth:g}_every2MeV.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,charge in zip(axes.flat,[38,40,46,50,54,56]):
        j=charge-23
        ax.plot(de,source_dense[:,j],c="#999",lw=1.1,ls=":",label="GEF源公式")
        ax.plot(de,mixed_dense[:,j],c="#27886c",lw=1.5,ls="--",label="上一版混合边")
        ax.plot(de,dense[control][:,j],c="#d6822b",lw=1.4,ls="--",label="共享连接")
        ax.plot(de,dense[illustrate][:,j],c="#286bb1",lw=2,label="分组连接 λ=1e-6")
        ax.plot(de,dense["grouped/smooth_1e-05"][:,j],c="#7155a6",lw=1.3,ls=":",label="分组连接 λ=1e-5")
        ax.fill_between(de,bands[illustrate][:,:,j].min(0),bands[illustrate][:,:,j].max(0),color="#286bb1",alpha=.12,lw=0)
        points=target.loc[target.Z==charge]
        ax.scatter(points.E,points.Yield,s=25,facecolors="white",edgecolors="#222",zorder=5,label="目标数据")
        ax.set_title(f"Z={charge}");ax.set_xlabel("入射中子能量 E / MeV");ax.set_ylabel("电荷产额")
        ax.set_xlim(-.2,14.2);ax.set_ylim(bottom=-.03);ax.grid(alpha=.15)
    fig.suptitle("固定电荷的能量演化",x=.065,ha="left",fontsize=19,fontweight="bold")
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.06,.94),ncol=3,frameon=False)
    fig.text(.065,.02,"分组后仍使用原四个GEF能量函数；平滑项是显式先验。曲线规整不等于中间真值已验证。",color="#555")
    fig.subplots_adjust(top=.79,bottom=.12,left=.065,right=.98,hspace=.4,wspace=.25)
    fig.savefig(out/"05_energy_curves.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for mode,color,label in [("shared","#d6822b","共享连接"),("grouped","#286bb1","分组连接")]:
        key=f"{mode}/smooth_0"
        for i,total in enumerate(bands[key].sum(2)):
            axes[0].plot(de,total,c=color,ls=["-","--",":"][i],lw=1.4,label=f"{label} 起点{i}")
        for smooth,style in [(1e-6,"-"),(1e-5,"--")]:
            key=f"{mode}/smooth_{smooth:g}"
            axes[1].plot(de,dense[key].sum(1),c=color,ls=style,lw=1.8,label=f"{label} λ={smooth:g}")
    axes[1].plot(de,mixed_dense.sum(1),c="#27886c",ls=":",lw=1.8,label="上一版混合边 λ=1e-6")
    for ax in axes:
        ax.axhline(200,c="#555",lw=.8,ls=":",label="参考约200")
        ax.set_xlabel("入射中子能量 E / MeV");ax.set_ylabel("49个电荷的产额之和")
        ax.set_xlim(0,14);ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=9)
    axes[0].set_title("无平滑：训练点相同，区间预测依赖不可识别方向")
    axes[1].set_title("有平滑：三起点几乎重合，但总量仍漂移")
    fig.suptitle("中间能量总量检查：没有归一化约束",x=.07,ha="left",fontsize=19,fontweight="bold")
    fig.text(.07,.025,"点损失不能确定所有能量方向；无平滑保留各起点的不可识别分量，有平滑则允许全部方向更新。",color="#555")
    fig.subplots_adjust(top=.81,bottom=.17,left=.07,right=.98,wspace=.24)
    fig.savefig(out/"06_totals.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(15,5.5))
    mask=target.E.to_numpy()==14.
    for key,label,color,style in chart_cases:
        p=all_fits[key][mask]
        for ax in axes[:2]:
            ax.plot(z,p,c=color,ls=style,lw=1.8,label=label)
        axes[2].plot(z[1:-2]+.5,np.diff(p-y[mask],n=3),c=color,ls=style,lw=1.4,label=label)
    for ax,limits in zip(axes[:2],[(34,43),(50,59)]):
        ax.scatter(z,y[mask],s=25,facecolors="white",edgecolors="#222",zorder=5,label="目标")
        ax.set_xlim(*limits);ax.set_ylim(bottom=0);ax.set_ylabel("电荷产额")
    axes[0].set_title("14 MeV：轻峰");axes[1].set_title("14 MeV：重峰")
    axes[2].set_title("三阶差分残差");axes[2].set_ylabel("Δ³预测 − Δ³目标")
    axes[2].axhline(0,c="#777",lw=.7);axes[2].set_xlim(30,63)
    for ax in axes:ax.set_xlabel("电荷数 Z");ax.grid(alpha=.15)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.06,.92),ncol=4,frameon=False)
    fig.suptitle("14 MeV：局部起伏与峰形误差分别检查",x=.065,ha="left",fontsize=19,fontweight="bold")
    fig.text(.065,.03,"三阶差分包含一般峰形曲率，不等于纯奇偶效应；分组模型的差分残差较小，但点RMSE仍高于上一版混合边。",color="#555")
    fig.subplots_adjust(top=.73,bottom=.17,left=.065,right=.98,wspace=.28)
    fig.savefig(out/"07_high_energy.png",dpi=160);plt.close(fig)

    # This is an internal channel amplitude, not a yield contribution or an
    # identifiable physical odd-even component. Cross terms remain in Y=S^2.
    channel_models={"source":source,
                    "grouped/smooth_0":chosen["grouped/smooth_0"],
                    illustrate:chosen[illustrate],
                    "grouped/smooth_1e-05":chosen["grouped/smooth_1e-05"]}
    channel={}
    diagnostic_e=np.array([0.,.5,2.,4.,6.,8.,10.,12.,14.])
    for key,model in channel_models.items():
        f,g=factors(model.spec,dx,model.terms,model.mode)
        latent=np.sum((f[:,4:]@model.weights[4:])*g,axis=1).reshape(-1,49)
        qf,qg=factors(model.spec,grid(diagnostic_e),model.terms,model.mode)
        qlatent=np.sum((qf[:,4:]@model.weights[4:])*qg,axis=1).reshape(-1,49)
        channel[key]=dict(energy=de.tolist(),
                          rms=np.sqrt(np.mean(latent**2,axis=1)).tolist(),
                          samples=[dict(E=float(e),rms=float(np.sqrt(np.mean(v**2))),
                                        max_abs=float(np.max(abs(v))))
                                   for e,v in zip(diagnostic_e,qlatent)])
    write(out/"candidate_channel_diagnostic.json",dict(
        definition="RMS over Z=23,...,71 of f_osc(Z)^T W_osc g(E), before squaring",
        units="model latent amplitude (square root of yield)",
        interpretation="Exploratory atom-group diagnostic, not a unique physical decomposition or contribution percentage",
        models=channel))
    fig,axes=plt.subplots(1,2,figsize=(15,5.8),gridspec_kw={"width_ratios":[1.8,1]})
    for key,label,color,style in [
        ("source","GEF源公式","#999",":"),
        (illustrate,"分组连接 λ=1e-6","#286bb1","-"),
        ("grouped/smooth_1e-05","分组连接 λ=1e-5","#7155a6","--")]:
        axes[0].plot(de,channel[key]["rms"],label=label,c=color,ls=style,lw=2)
    axes[0].set_xlabel("入射中子能量 E / MeV")
    axes[0].set_ylabel("候选通道潜在振幅 RMS")
    axes[0].set_xlim(0,14);axes[0].set_ylim(bottom=0);axes[0].grid(alpha=.15)
    axes[0].legend(frameon=False)
    positions=np.arange(3)
    for shift,key,label,color in [(-.18,"source","GEF源公式","#aaa"),
                                 (.18,illustrate,"分组连接 λ=1e-6","#286bb1")]:
        vals=[channel[key]["samples"][j]["rms"] for j in [0,1,-1]]
        bars=axes[1].bar(positions+shift,vals,width=.34,color=color,label=label)
        axes[1].bar_label(bars,labels=[f"{v:.4f}" for v in vals],padding=3,fontsize=10)
    axes[1].set_xticks(positions,["0 MeV","0.5 MeV","14 MeV"])
    axes[1].set_ylim(0,.26);axes[1].set_title("低能保留，14 MeV 接近零")
    axes[1].set_ylabel("候选通道潜在振幅 RMS");axes[1].grid(axis="y",alpha=.15)
    fig.suptitle("近周期 2 候选通道：高能减弱，中间仍有回升",x=.075,ha="left",fontsize=19,fontweight="bold")
    fig.text(.075,.065,"RMS在整数Z=23…71上计算；这是平方输出之前的内部通道量，不能直接解释为物理奇偶贡献。",color="#555")
    fig.text(.075,.025,"没有指定14 MeV截止或衰减公式；弱平滑采用通用能量曲率先验，14 MeV标签参与训练。",color="#555")
    fig.subplots_adjust(top=.80,bottom=.20,left=.075,right=.98,wspace=.3)
    fig.savefig(out/"08_candidate_channel.png",dpi=160);plt.close(fig)

    evolution={}
    for key,values in dense.items():
        evolution[key]={str(charge):{str(e):float(values[int(e/.05),charge-23]) for e in ECURVES}
                        for charge in [38,40,46,50,54,56]}
    write(out/"energy_sections.json",evolution)
    table="\n".join(f"{r['case']}: RMSE={r['rmse']:.6f}; "
                    f"热/0.5/14={r['rmse_thermal']:.6f}/{r['rmse_half']:.6f}/{r['rmse_fourteen']:.6f}; "
                    f"总量={r['total_min']:.3f}—{r['total_max']:.3f}; D3残差14={r['d3_error_fourteen']:.6f}"
                    for r in rows+[reference])
    text=f"""已有GEF函数的分组Z/E连接试验（2026-10-20）

已完成18模型：共享/分组 × 无平滑/1e-6/1e-5 × 3起点。全部满足求解器停止判据，不声称全局最优。
输入仅Z/E，全部147目标标签训练，无留出，无贡献百分比归因。
源公式187个常数及原始文件、备份均保持不变；没有新增tanh、残差网络或衰减公式。

结构
原式：Y=(f^T W g)^2。
分组：Y=(f_rest^T W_rest g + f_osc^T W_osc g)^2。
源字典中z4、z6、z12的完整sin/cos对组成候选组，对应列7/8/11/12/23/24；其余为rest。
这项分组来自已知源公式的近周期2候选，是事先说明的结构假设；不是唯一物理机制分解。
所有基础函数形状、频率和字典组合常数固定，完整f被拆分后分别重加权；不能称原f仍完整冻结。
W_rest=W_osc=W时精确恢复原模型；源一致性最大误差 {protocol['source_identity_max_error']:.3g}。
共享16个外部权重，目标设计秩12；分组32个外部权重，目标设计秩24。
全域设计均满列秩，使用可逆SVD变换改善条件数，没有删除弱非零方向。

训练与不可识别性
两结构同标签、损失、平滑网格、3起点和预算。每次最多2000函数评价，实际均很快满足停止判据。
数据损失为产额MSE/20²加正平方根振幅MSE/20，与此前相同。
平滑为lambda*mean([D2(Y/20)/D(E/14)^2]^2)，29个无标签能量查询点。
无GEF权重回拉、源产额回放、奇偶输入/损失、指定截止、单调、对称或归一化。
无平滑：目标看不到的4/8个方向保留各自初始化分量；起点1/2包含随机扰动，因此中间能量不同。
该无平滑解依赖参数坐标和起点，不能声称区间演化由标签唯一确定。
有平滑：优化全部16/32方向，没有把目标不可见方向锁在GEF值；三起点几乎同解。
每个设置仅按完整训练目标选择起点；浮点级目标差异也会影响无平滑的展示起点。
源模型只有一份，三起点不是独立GEF种子或置信区间。

结果（总量合并0.05MeV网格及偏移0.025MeV网格）
{table}

判断
分组改善了相同设置下的目标拟合，说明已有基础项的组合方式确实限制迁移。
相对于上一版混合边，分组弱平滑的总体误差更低、0.5MeV改善，但热中子接近且14MeV点误差更高。
14MeV三阶差分残差下降，但它包含一般峰形曲率，不能称奇偶效应严格消失。
近周期2候选通道的内部振幅RMS（49个整数Z；平方输出之前）：
GEF在0/0.5/14MeV为 {channel['source']['samples'][0]['rms']:.6f}/{channel['source']['samples'][1]['rms']:.6f}/{channel['source']['samples'][-1]['rms']:.6f}；
分组弱平滑为 {channel[illustrate]['samples'][0]['rms']:.6f}/{channel[illustrate]['samples'][1]['rms']:.6f}/{channel[illustrate]['samples'][-1]['rms']:.6f}。
该候选通道在14MeV接近零且保留低能振幅，无人为截止；但6→8及10→12MeV仍有回升。
这是探索性内部通道诊断，不是唯一物理奇偶分解或产额贡献比例；平方输出仍含交叉项。
平滑组总量在中间降到约190，弱于上一版混合边约200的稳定性。
完整能量趋势仍受原四个g(E)限制；不能认为只改Z分组已解决中间演化。
无平滑组目标拟合几乎相同而中间总量差异明显，是不可识别性的直接演示。
本次没有独立中间能量真值，也没有追加归一化或强制截止来修饰结果。
结论为结构试验有拟合收益，但尚未同时达到目标点拟合、14MeV消退和中间稳定的共同目标。

验证
18模型各自独立NumPy导出、精确重载、源摘要验证；每个27689查询点：
13769个原网格点、13720个错位能量点、200个非整数Z随机点。
基础分组、冻结、精确Jacobian、全域可逆条件化、合成恢复、平滑释放不可识别方向、独立导出由单元测试检查。
D3仅为输出形状诊断；没有输出GEF物理贡献百分比。
"""
    (out/"REPORT.txt").write_text(text,encoding="utf-8")
    model=chosen[illustrate]
    formula=f"""当前展示：{selected[illustrate]}，仅作为弱平滑示例，不是独立验证选出的最优方案。
x=(Z-47)/24，t=(E-7)/7。
原始f_r=sum_m A_mr phi_m(x)，g_r=sum_n B_nr psi_n(t)。
O={{7,8,11,12,23,24}}（基础列从0计数），R为其余列。
f_rest_r=sum_(m in R) A_mr phi_m；f_osc_r=sum_(m in O) A_mr phi_m。
Y=(f_rest^T W_rest g+f_osc^T W_osc g)^2。
所有phi/psi及A/B均取未修改的一阶段formula.json；变化仅在以下外部权重。
W_rest={np.array2string(model.weights[:4],precision=12)}
W_osc={np.array2string(model.weights[4:],precision=12)}
系数受函数尺度影响，不能解释为物理贡献百分比。
精确模型：{run_dir/selected[illustrate]/'model.json'}
独立执行：{run_dir/selected[illustrate]/'formula_numpy.py'}
"""
    (out/"GROUPED_FORMULA.txt").write_text(formula,encoding="utf-8")
    write(out/"completion.json",dict(status="awaiting_visual_review",source_run=str(run_dir),
          models=18,figures=8,selected_starts=selected,illustrated=illustrate,summary=rows+[reference],
          source_constants_frozen=187,new_basis_functions=0,solver_converged=int(scores.success.sum()),
          all_target_errors_in_sample=True,intermediate_truth=False,
          scientific_status="Fit improved; joint stability and high-energy accuracy goal not achieved"))
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    write(out/"artifacts_sha256.json",{p.name:sha(p) for p in out.iterdir()
                                      if p.is_file() and p.name!="artifacts_sha256.json"})
    print(json.dumps(dict(status="awaiting_visual_review",output=str(out),summary=rows+[reference]),ensure_ascii=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",default="grouped_product_transfer_20261020_01")
    parser.add_argument("--output",default="grouped_product_summary_20261020_01")
    parser.add_argument("--refresh",action="store_true",help="Regenerate this run's report artifacts in place")
    run(parser.parse_args())
