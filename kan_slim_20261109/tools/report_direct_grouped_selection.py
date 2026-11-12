"""Show the new direct-yield selection, paired controls and remaining defects."""
from pathlib import Path
import os
import shutil
os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[1]/".cache/matplotlib"))
import run_direct_grouped_selection as run
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from interpretability import direct_grouped_selection as model
from interpretability.grouped_product_transfer import grid
from interpretability.grouped_linear_transfer import LinearGroupedReadout

OUT=run.OUT;REPORT=OUT / "report"
BLUE,ORANGE,GREY,TEAL="#176F99","#D37822","#7C8187","#299486"


def save(fig,name):
    for ext in ["png","svg"]:fig.savefig(REPORT/f"{name}.{ext}",dpi=160,facecolor="white")
    plt.close(fig)


def finish(fig,title,caption,legend_ax=None,top=.8,bottom=.12):
    fig.suptitle(title,x=.07,ha="left",fontsize=19,fontweight="bold")
    if legend_ax is not None:
        h,l=legend_ax.get_legend_handles_labels()
        fig.legend(h,l,loc="upper left",bbox_to_anchor=(.065,.935),ncol=4,frameon=False,fontsize=10)
    fig.text(.07,.025,caption,color="#555",fontsize=10)
    fig.subplots_adjust(top=top,bottom=bottom,left=.07,right=.98,hspace=.4,wspace=.25)


def main():
    REPORT.mkdir(exist_ok=True)
    selection=run.read(OUT/"selection.json");protocol=run.read(OUT/"protocol.json")
    targets=pd.read_csv(OUT/"target_summary.csv",float_precision="round_trip")
    sources=pd.read_csv(OUT/"source_summary.csv",float_precision="round_trip")
    chosen=selection["selected"]["candidate"]
    aware=next(r["candidate"] for r in selection["representatives"] if r["family"]==selection["selected"]["family"] and r["transfer_aware"])
    def get(candidate,mode="retained4",smooth="s1e-06"):
        path=OUT/"target"/candidate/mode/smooth/"model.json"
        return run.read(path),path
    primary,primary_path=get(chosen);recommended,recommended_path=get(aware);atoms,atoms_path=get(aware,"atoms")
    old_path=run.BASE/"grouped_linear_recalibrated_20261023_01/grouped/smooth_1e-06/model.json"
    old=LinearGroupedReadout.from_export(run.read(old_path))
    z,e,sy=run.data();de=np.linspace(0,14,561);dense=grid(de,z)
    t=pd.read_csv(OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze,y=t[["Z","E"]].to_numpy(),t.Yield.to_numpy()
    pred={"old":old(ze),"primary":model.target_predict(primary,ze),
          "recommended":model.target_predict(recommended,ze),"atoms":model.target_predict(atoms,ze)}
    curves={"old":old(dense).reshape(-1,49),"primary":model.target_predict(primary,dense).reshape(-1,49),
            "recommended":model.target_predict(recommended,dense).reshape(-1,49),"atoms":model.target_predict(atoms,dense).reshape(-1,49)}
    components={"old":old.components(dense)}
    for key,spec in [("primary",primary),("recommended",recommended),("atoms",atoms)]:
        components[key]=model.target_components(spec,dense)
    components={k:(a.reshape(-1,49),b.reshape(-1,49)) for k,(a,b) in components.items()}
    channel={k:np.sqrt(np.mean(v[1]**2,axis=1)) for k,v in components.items()}
    labels={"old":"原图版本（32 权重）","primary":"新源普通拟合（24 权重）",
            "recommended":"新源迁移训练（24 权重）","atoms":"完整 Z 字典（66 权重）"}
    comparison=[]
    for key in labels:
        p=pred[key];v=curves[key];r=channel[key]
        row=dict(case=key,label=labels[key],rmse=float(np.sqrt(np.mean((p-y)**2))),
            total_min=float(v.sum(1).min()),total_max=float(v.sum(1).max()),minimum_yield=float(v.min()),
            maximum_negative_mass=float(np.maximum(-v,0).sum(1).max()),
            candidate_rms_0=float(r[0]),candidate_rms_14=float(r[-1]),
            candidate_positive_variation=float(np.maximum(np.diff(r),0).sum()),
            candidate_nonincreasing_on_grid=bool(np.all(np.diff(r)<=1e-10)))
        for en,label in zip(sorted(t.E.unique()),["thermal","half","fourteen"]):
            mask=t.E.to_numpy()==en;row["rmse_"+label]=float(np.sqrt(np.mean((p[mask]-y[mask])**2)))
        comparison.append(row)
    pd.DataFrame(comparison).to_csv(REPORT/"comparison.csv",index=False)
    for key in labels:
        a,b=components[key]
        pd.DataFrame(dict(Z=dense[:,0],E=dense[:,1],prediction=curves[key].ravel(),other=a.ravel(),odd_candidate=b.ravel())).to_csv(REPORT/f"{key}_dense.csv",index=False)
    # Recommendation is explicitly after evaluation; the source-only selection stays unchanged.
    recommendation=dict(model=str(recommended_path.relative_to(run.ROOT)),candidate=aware,mode="retained4",smooth=1e-6,
        status="working_candidate_not_physically_validated",decision_timing="After planned paired target diagnostics; not an independent validation selection",
        source_only_preselection=str(primary_path.relative_to(run.ROOT)),source_qualified=False,
        reasons=["Matched source dictionary and complexity with the source-only primary",
                 "Lower GEF whole-energy CV and interpolation gain, with slightly higher source fit error",
                 "Similar target training error, reduced negative yield and sampled nonincreasing candidate-channel RMS"],
        source_selection_sha256=run.sha(OUT/"selection.json"),historical_baseline_replaced=False)
    run.write(REPORT/"recommendation.json",recommendation)
    selected_row=sources.loc[sources.candidate==aware].iloc[0]
    ordinary_row=sources.loc[sources.candidate==chosen].iloc[0]
    source_spec=recommended["source"];rate=float(np.exp(source_spec["energy_parameters"][0])/14.)
    shape=sum(len(a["parameters"]) for a in source_spec["z"])
    q=len(source_spec["z_coeff"][0]);bank=np.asarray(recommended["z_bank"])
    added=bank.shape[0]*(bank.shape[1]-q)
    size=dict(source_stored_constants=int(selected_row.fitted_constants),source_z_shape_constants=shape,
        scalar_z_basis=int(selected_row.z_basis),energy_dimension=q,energy_shape_constants=len(source_spec["energy_parameters"]),
        extra_source_derived_z_bank_constants=added,frozen_constants_in_retained_model=int(selected_row.fitted_constants)+added,
        target_weights=len(recommended["weights"]),target_rank=24,target_invisible=0,
        notes="Stored source constants include 66 mixing coefficients; retained4 adds one 22-coefficient Z column fitted only to GEF residuals. No target labels fit source shapes or bank.")
    run.write(REPORT/"complexity.json",size)

    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"font.size":10,
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path"})
    cases=[("old",GREY,"--"),("recommended",BLUE,"-"),("atoms",ORANGE,":")]
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex="col",gridspec_kw={"height_ratios":[2.3,1]})
    for j,en in enumerate(sorted(t.E.unique())):
        mask=t.E.to_numpy()==en
        for key,color,style in cases:
            axes[0,j].plot(z,pred[key][mask],c=color,ls=style,lw=1.6,label=labels[key])
            axes[1,j].plot(z,pred[key][mask]-y[mask],c=color,ls=style,lw=1.3)
        axes[0,j].scatter(z,y[mask],s=20,facecolors="white",edgecolors="#222",lw=.8,zorder=5,label="目标数据")
        axes[0,j].set_title("热中子" if en<.01 else f"{en:g} MeV");axes[0,j].set_ylim(-1.5,22)
        axes[1,j].axhline(0,c="#888",lw=.7);axes[1,j].set_xlabel("电荷数 Z")
        for ax in axes[:,j]:ax.set_xlim(23,71);ax.grid(alpha=.15)
    axes[0,0].set_ylabel("电荷产额 Y");axes[1,0].set_ylabel("预测 − 目标")
    finish(fig,"重新选择直接产额函数后：目标点拟合改善",
        "147 点全部训练；旧版 RMSE 0.6834，新 24 权重版 0.4324，66 权重版 0.2344。后者中间演化仍有代价。",axes[0,0])
    save(fig,"01_target_fit")

    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,charge in zip(axes.flat,[38,40,46,50,54,56]):
        for key,color,style in [("old",GREY,"--"),("primary",ORANGE,":"),("recommended",BLUE,"-")]:
            ax.plot(de,curves[key][:,charge-23],c=color,ls=style,lw=1.7,label=labels[key])
        points=t.loc[t.Z==charge];ax.scatter(points.E,points.Yield,s=25,facecolors="white",edgecolors="#222",zorder=5,label="目标数据")
        ax.set_title(f"Z = {charge}");ax.set_xlabel("能量 E / MeV");ax.set_ylabel("产额 Y")
        ax.set_xlim(-.2,14.2);ax.axhline(0,c="#aaa",lw=.6);ax.grid(alpha=.15)
    finish(fig,"保留分组直接相加：连续能量演化更规整",
        "新模型使用 3 个 E 函数，目标阶段仅拟合分组权重。中间能量没有独立目标真值，规整性不等于物理正确性。",axes.flat[0])
    save(fig,"02_energy_evolution")

    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    a,b=components["recommended"]
    for ax,en in zip(axes.flat,[0.,.5,2.,6.,10.,14.]):
        i=int(round(en/.025))
        ax.plot(z,a[i],c=TEAL,lw=1.6,label="其他项贡献")
        ax.plot(z,b[i],c=ORANGE,lw=1.6,label="奇偶候选组贡献")
        ax.plot(z,curves["recommended"][i],c=BLUE,lw=1.6,label="两组相加：总产额")
        ax.set_title(f"E = {en:g} MeV");ax.set_xlim(23,71);ax.set_ylim(-4,22)
        ax.set_xlabel("电荷数 Z");ax.set_ylabel("有符号产额贡献");ax.axhline(0,c="#888",lw=.7);ax.grid(alpha=.15)
    finish(fig,"优化后的直接相加分解：保留低能起伏，高能明显减弱",
        "展示迁移训练源 + 24 权重模型，六图同一纵轴。分组来自重新学习的振荡基础项，并非唯一物理归因。",axes.flat[0])
    save(fig,"03_components")

    fig,axes=plt.subplots(2,2,figsize=(14,8.5))
    for key,color,style in [("old",GREY,"--"),("primary",ORANGE,":"),("recommended",BLUE,"-")]:
        axes[0,0].plot(de,curves[key].sum(1),c=color,ls=style,lw=1.7,label=labels[key])
        axes[1,0].plot(de,curves[key].min(1),c=color,ls=style,lw=1.7)
    axes[0,0].axhline(200,c="#888",ls=":",lw=.8);axes[0,0].set_title("总产额：新模型约 199—201");axes[0,0].set_ylabel("49 个 Z 的产额之和")
    for key,color,style in [("primary",ORANGE,":"),("recommended",BLUE,"-"),("atoms",TEAL,"--")]:
        axes[0,1].plot(de,channel[key],c=color,ls=style,lw=1.7,label=labels[key])
    axes[0,1].set_title("新字典内：奇偶候选组的完整演化");axes[0,1].set_ylabel("贡献 RMS");axes[0,1].legend(frameon=False,fontsize=8)
    axes[1,0].axhline(0,c="#888",lw=.8);axes[1,0].set_title("负值显著减小，但尚未完全消除");axes[1,0].set_ylabel("min_Z Y")
    for choice,color in [(chosen,ORANGE),(aware,BLUE),("z12_linear_tanh_a0",GREY)]:
        s=run.read(OUT/"source/full"/choice/"model.json")
        k=model.energy(s["energy_family"],de,np.asarray(s["energy_parameters"]))@np.linalg.pinv(model.energy(s["energy_family"],protocol["target_anchors"],np.asarray(s["energy_parameters"])))
        axes[1,1].plot(de,np.linalg.norm(k,axis=1),c=color,lw=1.6,label=choice)
    axes[1,1].set_title("锚点误差放大：点拟合最优不保证可迁移");axes[1,1].set_ylabel("插值映射行向量的 L2 范数")
    axes[1,1].axhline(3,c="#888",ls=":",lw=.8);axes[1,1].legend(frameon=False,fontsize=8)
    for ax in axes.flat:ax.set_xlabel("能量 E / MeV");ax.set_xlim(0,14);ax.grid(alpha=.15)
    finish(fig,"检查演化、可识别性和剩余问题",
        "24 个新目标权重全部可见；未强制单调、非负、截止或归一化。RMS 单调性仅指所检网格上的候选组。",axes[0,0],top=.79)
    save(fig,"04_diagnostics")

    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for aware_flag,marker in [(False,"o"),(True,"s")]:
        sub=sources.loc[sources.transfer_aware==aware_flag]
        sc=axes[0].scatter(sub.source_rmse,sub.cv_rmse,c=np.log10(sub.amplification),
            s=sub.fitted_constants*1.1,cmap="viridis",vmin=0,vmax=1.5,marker=marker,alpha=.8,
            label="普通源拟合" if not aware_flag else "加入稀疏迁移训练")
    for name,color in [(chosen,ORANGE),(aware,BLUE)]:
        row=sources.loc[sources.candidate==name].iloc[0]
        axes[0].scatter([row.source_rmse],[row.cv_rmse],s=240,facecolors="none",edgecolors=color,lw=2)
    axes[0].axvline(.15,c="#888",ls=":");axes[0].axhline(.30,c="#888",ls=":")
    axes[0].set_xlabel("GEF 全量拟合 RMSE");axes[0].set_ylabel("7 折整能量留出 RMSE")
    axes[0].set_title("28 个候选：误差、稳定性、复杂度共同筛选")
    axes[0].legend(frameon=False);fig.colorbar(sc,ax=axes[0],label="log10(锚点误差放大倍数)")
    for name,color,label in [(chosen,ORANGE,"普通源拟合"),(aware,BLUE,"加入稀疏迁移训练")]:
        fold_rmse=[run.read(OUT/"source"/f/name/"fit_info.json")["held_rmse"] for f in run.FOLDS[1:]]
        axes[1].plot(e[1:-1],fold_rmse,"o-",c=color,lw=1.6,label=label)
    axes[1].set_title("每折都重新选择 Z 函数并拟合 E");axes[1].set_xlabel("留出能量 / MeV");axes[1].set_ylabel("留出 RMSE")
    axes[1].axhline(.30,c="#888",ls=":");axes[1].legend(frameon=False)
    for ax in axes:ax.grid(alpha=.15)
    finish(fig,"一阶段选择：拟合误差降低，也保留未通过的证据",
        "224 个源模型、16 次 Z 形状拟合均满足求解器停止条件；仍无候选同时达到源 RMSE≤0.15、CV≤0.30、增益≤3。",top=.78,bottom=.16)
    save(fig,"05_source_selection")

    fig,axes=plt.subplots(3,3,figsize=(15,10),sharex=True,sharey=True)
    new_source=model.source_predict(source_spec,grid(e,z)).reshape(-1,49)
    for i,ax in enumerate(axes.flat):
        ax.plot(z,new_source[i],c=BLUE,lw=1.6,label="新直接产额源模型")
        ax.scatter(z,sy[i],s=14,facecolors="white",edgecolors="#333",lw=.7,label="GEF 数据")
        ax.set_title("热能" if e[i]<.01 else f"{e[i]:g} MeV");ax.set_xlabel("电荷数 Z");ax.set_ylabel("产额 Y")
        ax.set_xlim(23,71);ax.set_ylim(-.6,22);ax.axhline(0,c="#aaa",lw=.6);ax.grid(alpha=.15)
    finish(fig,"重新学习的一阶段：直接产额 GEF 拟合",
        f"22 个 Z 标量基础项、3 个 E 函数；全量 RMSE {selected_row.source_rmse:.4f}，7 折整能量留出 RMSE {selected_row.cv_rmse:.4f}。",axes.flat[0],top=.84,bottom=.09)
    save(fig,"06_source_fit")

    rows={r["case"]:r for r in comparison};new=rows["recommended"];oldrow=rows["old"]
    report=["直接产额、奇偶分组的一阶段函数重选与优化｜2026-10-23","",
        "用户基线严格对应截图中的重拟合源组合版本 grouped_linear_recalibrated_20261023_01/grouped/smooth_1e-06；不是冻结原源版本。",
        "保持 Y=其他组贡献+奇偶候选组贡献；重新学习直接产额 Z 基础函数和低维 E 形状，无外层平方或sqrt目标损失。","",
        "设计：Z贪心搜索8/12次添加、共同优化既有形状；每个全量/留一能量折均重新搜索。学习频率>=55的完整原子对分为候选组，频率没有固定为奇偶周期。",
        "7类E表示（1个二维、6个三维）×2档Z复杂度×普通/迁移训练，共28全量候选与196留出源模型。",
        "迁移训练=GEF点损失+三个GEF锚点重建其余训练能量的损失+1e-5插值映射均方。只使用源标签；是显式训练先验，不是独立验证。",
        "初始Z优化220评价，预算受限的5个案例在E训练前统一追加最多780并保留初态；最终16/16满足停止条件。224/224 E优化满足停止条件，不意味着全局非线性最优。",
        "一阶段选择冻结后，3代表×3Z读出方式×无/1e-6目标曲率，共18目标模型，全部147标签训练，无目标留出。","",
        f"预设源门槛.15拟合/.30 CV/3增益，无候选全通过。预设折中规则先选{chosen}：源RMSE={ordinary_row.source_rmse:.6f}, CV={ordinary_row.cv_rmse:.6f}, gain={ordinary_row.amplification:.6f}。",
        f"建议继续的工作候选为配对{aware}/retained4/s1e-06：源RMSE={selected_row.source_rmse:.6f}, CV={selected_row.cv_rmse:.6f}, gain={selected_row.amplification:.6f}。",
        "该建议来自本轮配对诊断后的综合判断，保留原source-only selection.json不变，不能称为预先选出或独立验证合格。","",
        "主要比较（均同一147训练标签；总量与负值检查E=0:0.025:14、整数Z=23:71）："]
    for row in comparison:
        report.append(f"{row['label']}: RMSE={row['rmse']:.9f}; 热/0.5/14={row['rmse_thermal']:.8f}/{row['rmse_half']:.8f}/{row['rmse_fourteen']:.8f}; 总量={row['total_min']:.6f}--{row['total_max']:.6f}; minY={row['minimum_yield']:.6f}; max负值绝对和={row['maximum_negative_mass']:.6f}; 候选组RMS0/14={row['candidate_rms_0']:.6f}/{row['candidate_rms_14']:.6f}; 网格正向变化总量={row['candidate_positive_variation']:.6f}")
    report += ["",f"推荐模型E函数：g(E)=[1,E/14,exp(-{rate:.17g}*E)]，E单位MeV。指数常数由GEF学习，未设14MeV截止或硬单调。",
        "Y=f_rest(Z)^T W_rest g(E)+f_osc(Z)^T W_osc g(E)，两个4x3矩阵，共24目标权重；24/24可见，旧版24/32可见。",
        "等价式 Y=A(Z)+B(Z)*(E/14)+C(Z)*exp(-kE)，A/B/C各含其他组和奇偶候选组。每个系数函数由保存的Z原子、z_bank和权重精确定义。",
        f"复杂度：源97常数=30Z形状+66源组合+1E形状；为保留第4个Z组合，从GEF残差增加22派生系数，目标阶段冻结共119个数（旧187），再拟合24读出权重（旧32）。",
        "普通和迁移训练的主模型无目标曲率时RMSE分别0.432745/0.432331，总量198.919--201.211/199.205--201.224，说明主要改进不依赖目标平滑救场。",
        "推荐版候选组RMS在561点网格持续下降，0/14约1.535064/0.080562；没有强制单调。它是选定原子组的强度，不是唯一物理奇偶量，也未证明连续域严格单调。",
        "66读出参数能把点误差降到0.2344，但候选组回升、负值更大，故不因训练RMSE更低就选它。无平滑时不同E家庭配同一完整Z字典的点误差相同，三锚点误差不能判定E插值。",
        "完整Z字典含常数方向、E也含常数，因此无正则LS残差正交使各锚点总量匹配，且源目标总量约200，得到中间总量约200；没有后处理归一化。但失稳tanh全字典的负值仍可到-30.74，不能把总量200当演化正确的证据。","",
        "局限：仍有负产额，源RMSE和整能量留出未达到原门槛；中间能量没有目标真值。Z函数和E表示本轮都变了，不能将全部收益只归因于E降维。",
        "新结构是有实质改善的工作候选，尚未验证为完整物理预测模型。所有旧公式、截图对应模型和原源87文件/备份均保留。",
        "4测试通过，242模型各27689点独立NumPy导出误差0，源冻结与折隔离通过；六图待视觉核验。完整参数、独立公式与所有失败/对照结果已保存。"]
    (REPORT/"REPORT.txt").write_text("\n".join(report)+"\n",encoding="utf-8")
    (REPORT/"RECOMMENDED_FORMULA.txt").write_text(
        f"E in MeV; u=(Z-47)/24.\ng(E) = [1, E/14, exp(-{rate:.17g}*E)].\n"
        "Y = f_rest(Z)^T W_rest g(E) + f_osc(Z)^T W_osc g(E).\n"
        "The 22 elementary Z functions are specified by source.z. z_bank contains four GEF-derived Z combinations.\n"
        "Complete source.oscillatory_terms blocks are grouped before mixing. Remaining blocks define f_rest.\n"
        "weights reshape to (8,3): first four rows W_rest, final four W_osc. No square, clipping or normalization.\n"
        f"Exact model: {recommended_path}\nStandalone evaluation: {recommended_path.with_name('formula_numpy.py')}\n",
        encoding="utf-8")
    run.write(REPORT/"completion.json",dict(status="awaiting_visual_review",active_jobs=0,
        scientific_goal_fully_validated=False,optimization_improved=True,recommended_model=str(recommended_path.relative_to(run.ROOT))))
    shutil.copy2(Path(__file__),REPORT/"code"/Path(__file__).name)
    run.emit(dict(event="report_complete",recommended=aware,comparison=comparison,complexity=size,energy_rate=rate))


if __name__=="__main__":main()
