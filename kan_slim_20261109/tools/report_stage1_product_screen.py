"""Select the source formula, run untouched query-grid checks, plot and export."""
from pathlib import Path
from run_stage1_product_screen import (
    ROOT, OUT, DATA, source_model, load_data, grid, predict, write, emit)
from interpretability.product_symbolic import (
    SymbolicProduct, checks, numpy_predict, tensor, write_formula, matrix, n_nodes)
import hashlib
import importlib.util
import json
import shutil
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

FONT=FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
plt.rcParams.update({"font.family":FONT.get_name(),"axes.unicode_minus":False,
    "font.size":12,"axes.spines.top":False,"axes.spines.right":False,
    "savefig.facecolor":"white"})
COLORS=["#5143a7","#4689e8","#19bdb5","#49ce4b",
        "#a5cf24","#ffa333","#ef5a24","#ab2014"]
ENERGIES=np.arange(0,15,2)


def charge_plot(model, data, title, filename, extra):
    xx=grid(ENERGIES)
    y=predict(model,xx).reshape(-1,49)
    z=np.arange(23,72)
    fig,axs=plt.subplots(1,2,figsize=(15,6.6),
        gridspec_kw={"width_ratios":[3.2,1],"wspace":.17})
    for i,(e,c) in enumerate(zip(ENERGIES,COLORS)):
        label="0 MeV（近似热中子）" if e==0 else f"{e} MeV"
        for ax in axs:
            ax.plot(z,y[i],c=c,lw=1.9,ls="--" if e in [0,14] else "-",label=label)
            ref=data.loc[np.isclose(data.E,e,atol=1e-6)]
            ax.scatter(ref.Z,ref.Yield,s=13,facecolors="white",edgecolors=c,
                linewidth=.65,zorder=4)
            ax.grid(alpha=.16)
            ax.set_xlabel("电荷数 Z")
    axs[0].set_xlim(23,71);axs[0].set_ylim(-.1,21)
    axs[0].set_ylabel("电荷产额（恢复上游单位）")
    axs[1].set_xlim(43,49);axs[1].set_ylim(-.03,3.35);axs[1].set_title("谷区放大",fontsize=12)
    fig.suptitle(title,x=.08,ha="left",fontsize=20,fontweight="bold",y=.98)
    fig.text(.08,.905,extra,fontsize=12,color="#555")
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.075,.89),ncol=4,frameon=False,fontsize=11)
    fig.text(.08,.025,"线：每 2 MeV 的模型响应；空心点：相应 GEF 数据。源数据 49×9=441 点；未使用二阶段目标标签。",fontsize=11,color="#555")
    fig.subplots_adjust(top=.69,bottom=.14,left=.08,right=.98)
    fig.savefig(OUT/filename,dpi=170)
    plt.close(fig)


def residual_plot(source, formula):
    xx=grid(ENERGIES);z=np.arange(23,72)
    diff=(predict(formula,xx)-predict(source,xx)).reshape(-1,49)
    fig,axs=plt.subplots(1,2,figsize=(15,5.7),gridspec_kw={"width_ratios":[3.2,1]})
    for i,(e,c) in enumerate(zip(ENERGIES,COLORS)):
        for ax in axs:
            ax.plot(z,diff[i],c=c,lw=1.6,label=f"{e} MeV")
            ax.set_xlabel("电荷数 Z");ax.grid(alpha=.18)
    axs[0].set_xlim(23,71);axs[1].set_xlim(43,49)
    axs[0].set_ylabel("公式产额 − 数值网络产额")
    axs[1].set_title("谷区误差",fontsize=12)
    axs[0].axhline(0,c="black",lw=.6);axs[1].axhline(0,c="black",lw=.6)
    fig.suptitle("C｜完整替换误差",x=.08,ha="left",fontsize=20,fontweight="bold")
    h,l=axs[0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.075,.90),ncol=4,frameon=False)
    fig.text(.08,.025,"这里衡量的是对已学得 GEF 网络的近似误差，不是相对于独立物理真值的误差。",fontsize=11,color="#555")
    fig.subplots_adjust(top=.70,bottom=.15,left=.08,right=.98,wspace=.2)
    fig.savefig(OUT/"03_replacement_error.png",dpi=170);plt.close(fig)


def energy_plot(source, formula, data, final):
    ee=np.linspace(0,14,281)
    fig,axs=plt.subplots(2,3,figsize=(15,8))
    for ax,z in zip(axs.ravel(),[38,40,46,50,54,56]):
        xx=np.column_stack([np.full_like(ee,z),ee])
        ax.plot(ee,predict(source,xx),c="#444",lw=2.8,ls="--",label="数值乘法 KAN")
        ax.plot(ee,predict(formula,xx),c="#138c8b",lw=1.7,label="替换后的解析公式")
        d=data.loc[data.Z==z]
        ax.scatter(d.E,d.Yield,facecolors="white",edgecolors="#222",s=27,zorder=5,label="GEF")
        ax.set_title(f"Z={z}｜能量曲线误差 {100*final['energy_curves'][str(z)]:.2f}%",fontsize=12)
        ax.grid(alpha=.17);ax.set_xlabel("入射能量 E / MeV");ax.set_ylabel("电荷产额")
        ax.set_xlim(0,14)
    fig.suptitle("D｜固定电荷的能量演化：数值网络与公式",x=.08,ha="left",fontsize=20,fontweight="bold")
    h,l=axs[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc="upper left",bbox_to_anchor=(.075,.93),ncol=3,frameon=False)
    fig.text(.08,.02,"曲线误差以该电荷的能量变化尺度归一化；下限为全域最大产额的 2%。这不是独立中间能量验证。",fontsize=11,color="#555")
    fig.subplots_adjust(top=.80,bottom=.10,left=.08,right=.98,hspace=.35,wspace=.27)
    fig.savefig(OUT/"04_energy_curves.png",dpi=170);plt.close(fig)


def main():
    torch.set_num_threads(1)
    if (OUT/"completion.json").exists():
        raise RuntimeError("Final query-grid audit already exists; do not reuse it for selection")
    rows=[]
    for path in sorted(OUT.glob("candidate*/selection.json")):
        row=json.loads(path.read_text())
        row["candidate"]=path.parent.name
        rows.append(row)
    source_info=json.loads((OUT/"source_metrics.json").read_text())
    eligible=[r for r in rows if r["eligible"] and source_info["rmse"]<=.10]
    if not eligible:
        raise RuntimeError("No source formula passed the predeclared selection gates")
    chosen=min(eligible,key=lambda r:(r["constants"],r["max_all49_curve_nrmse"],r["rmse"]))
    # Freeze candidate selection BEFORE opening the disjoint final query grid.
    write(OUT/"selection_decision.json",dict(candidate=chosen["candidate"],
        reason="fewest fitted constants among eligible tried candidates; ties by all49 energy-curve fidelity",
        caveat="not a proof of globally minimal complexity; adaptive optimizer continuation is documented",
        source_fit_gate_pass=source_info["rmse"]<=.10,selection=chosen))
    spec=json.loads((OUT/chosen["candidate"]/"formula.json").read_text())
    formula=SymbolicProduct.from_export(spec);source=source_model()
    final_x=grid(np.arange(.05,14,.1))
    aa=predict(source,final_x).reshape(-1,49)
    bb=predict(formula,final_x).reshape(-1,49)
    final=checks(aa,bb)
    endpoints=grid([0.,14.])
    boundary=checks(predict(source,endpoints).reshape(-1,49),
                    predict(formula,endpoints).reshape(-1,49))
    d,z,e,y=load_data()
    fit=predict(formula,d[["Z","E"]].values)
    fit_rmse=float(np.sqrt(np.mean((fit-d.Yield.values)**2)))
    accepted=bool(final["accepted"] and boundary["max_slice_nrmse"]<=.05 and
                  fit_rmse<=.15 and source_info["rmse"]<=.10)
    export=OUT/("selected_formula" if accepted else "rejected_final_formula")
    write_formula(export,spec)
    module_spec=importlib.util.spec_from_file_location("stage1_independent",export/"formula_numpy.py")
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    independent=module.yield_ze(final_x[:,0],final_x[:,1])
    err=float(np.max(abs(independent-bb.ravel())))
    np.testing.assert_allclose(independent,bb.ravel(),atol=1e-9,rtol=1e-10)
    f,g=module.factors_ze(final_x[:,0],final_x[:,1])
    np.testing.assert_allclose(np.sum(f*g,-1)**2,independent,atol=1e-11,rtol=1e-11)
    loaded=SymbolicProduct.from_export(json.loads((export/"formula.json").read_text()))
    np.testing.assert_array_equal(predict(loaded,final_x),bb.ravel())
    bank=SymbolicProduct.frozen_bank(spec)
    assert not any(p.requires_grad for p in bank.parameters())
    np.testing.assert_array_equal(predict(bank,final_x),bb.ravel())
    tx=tensor([[38.,.73],[46.,5.17],[54.,10.23]]).requires_grad_()
    grad=torch.autograd.grad(bank(tx).sum(),tx)[0][:,1].detach().numpy()
    eps=1e-5;xx=tx.detach().numpy()
    finite=(module.yield_ze(xx[:,0],xx[:,1]+eps)-module.yield_ze(xx[:,0],xx[:,1]-eps))/(2*eps)
    derivative_error=float(np.max(abs(grad-finite)))
    np.testing.assert_allclose(grad,finite,atol=2e-7,rtol=2e-6)
    dense=grid(np.linspace(0,14,141))
    ny=predict(source,dense).reshape(-1,49);sy=predict(formula,dense).reshape(-1,49)
    frequencies=[]
    for i,s in enumerate(spec["z"]):
        if "harmonic" in s["family"]:
            w=s["parameters"][-1]
            frequencies.append(dict(term=i,family=s["family"],
                normalized_frequency=w,radians_per_charge=w/24,period_charge=2*np.pi*24/w))
    # Detect denominator ranges and explicit analytic-only edge representation.
    widths={a:[float(np.exp(s["parameters"][1])) for s in spec[a]
               if len(s["parameters"])>=2] for a in ["z","e"]}
    assert all(np.isfinite(v) and v>0 for vv in widths.values() for v in vv)
    allcurves=np.sqrt(np.mean((bb-aa)**2,0))/np.maximum(aa.std(0),.02*aa.max())
    curve_table=pd.DataFrame(dict(Z=np.arange(23,72),nrmse=allcurves))
    curve_table.to_csv(OUT/"all49_energy_curve_errors.csv",index=False)
    summary=dict(status="complete",stage2_started=False,source_rows=441,target_labels_used=0,
        chosen=chosen["candidate"],full_replacement_accepted=accepted,
        source_numeric=source_info,source_formula_rmse=fit_rmse,
        fitted_formula_constants=chosen["constants"],product_branches=4,
        final_query_points=len(final_x),final_query_grid="140 new energies 0.05:0.1:13.95 times 49 integer Z",
        final_fidelity=final,boundary_max_slice_nrmse=boundary["max_slice_nrmse"],
        all49_worst_charge=int(np.arange(23,72)[np.argmax(allcurves)]),
        all49_curves_below_5percent=bool(allcurves.max()<=.05),
        source_total_range=[float(ny.sum(1).min()),float(ny.sum(1).max())],
        formula_total_range=[float(sy.sum(1).min()),float(sy.sum(1).max())],
        audit=dict(numpy_max_absolute_error=err,reload_identical=True,
            frozen_bank_identical=True,all_internal_parameters_frozen=True,
            energy_derivative_max_absolute_error=derivative_error,
            all_edges_analytic=True,spline_fallback=False,widths_positive=True,
            source_csv_unchanged=hashlib.sha256(DATA.read_bytes()).hexdigest()==
                json.loads((OUT/"protocol.json").read_text())["source_hash"]),
        learned_charge_frequencies=frequencies,
        limitations=["bounded candidate grammar and rank/square priors, not unrestricted discovery",
            "single deterministic SVD-initialized source run, no multi-seed stability claim",
            "teacher-query fidelity is not independent physical validation",
            "187-or-fewer fitted constants are not a concise unique physical law",
            "GEF itself retains alternating yields at 14 MeV; no forced high-energy disappearance",
            "factorization and branch interpretation are not unique"],
        export=str(export.relative_to(ROOT)))
    write(OUT/"final_fidelity.json",final)
    write(OUT/"all_candidates.json",rows)
    d.assign(numerical=predict(source,d[["Z","E"]].values),formula=fit).to_csv(OUT/"gef_fit.csv",index=False)
    pd.DataFrame(dict(Z=final_x[:,0],E=final_x[:,1],numerical=aa.ravel(),formula=bb.ravel())).to_csv(
        OUT/"final_query_predictions.csv",index=False)
    pd.DataFrame(dict(Z=dense[:,0],E=dense[:,1],numerical=ny.ravel(),formula=sy.ravel())).to_csv(
        OUT/"dense_predictions.csv",index=False)
    charge_plot(source,d,"A｜GEF 一阶段：数值乘法 KAN","01_numeric_gef.png",
        f"4 个乘法分支，232 个可训练参数；全量 GEF 拟合 RMSE = {source_info['rmse']:.4f}")
    charge_plot(formula,d,"B｜GEF 一阶段：完整解析公式替换","02_symbolic_gef.png",
        f"{chosen['constants']} 个拟合常数；GEF 拟合 RMSE = {fit_rmse:.4f}；完整替换验收：{'通过' if accepted else '未通过'}")
    residual_plot(source,formula)
    energy_plot(source,formula,d,final)
    diag=json.loads((OUT/"source_holdout_diagnostic.json").read_text())
    lines=[
        "GEF 一阶段公式筛选与完整替换（2026-10-20）",
        "",
        f"结论：{'通过' if accepted else '未通过'}本轮预先声明的完整替换门槛；二阶段未启动。",
        f"选中候选：{chosen['candidate']}，{chosen['constants']} 个拟合常数。",
        "这是新训练的四分支乘法 KAN 的替换，不是把旧 [2,4,2,1] 网络的失败公式改称成功。",
        "",
        "数据与结构",
        "只用 GEF 的 49 个电荷 × 9 个能量 = 441 个点；没有读取或训练 147 个二阶段目标标签。",
        "输入只有 x=(Z-47)/24、t=(E-7)/7。",
        "Y(Z,E)=[sum(r=1..4) f_r(x) g_r(t)]^2。四个乘法节点、有限秩及非负平方输出是明确的结构先验。",
        "先用自然三次边学习 f/g，再对共享函数字典做多输出逐步筛选，最后联合校准整个产额公式。",
        "本轮采用显式的有限候选语法，不是 PySR，也不是任意表达式树搜索。",
        "候选有多项式、高斯、有理式、tanh、指数、自由频率 sin/cos、包络乘振荡/线性。",
        "项数、参数和组合由数据筛选；没有奇偶输入、固定周期、双峰数、镜像约束或高能截止。",
        "当前可分离函数的乘积之和能耦合 Z/E；有限秩是限制，任意带移动峰的表达式并未做穷尽搜索。",
        "",
        "结果",
        f"数值网络 GEF RMSE: {source_info['rmse']:.8f}；解析公式 GEF RMSE: {fit_rmse:.8f}。",
        f"未用于校准的 {len(final_x)} 个网络查询点：",
        f"  全局 NRMSE: {100*final['global_nrmse']:.4f}%（门槛5%）",
        f"  最差能量切片 NRMSE: {100*final['max_slice_nrmse']:.4f}%（门槛5%）",
        f"  六条预定电荷能量曲线最大 NRMSE: {100*max(final['energy_curves'].values()):.4f}%（门槛5%）",
        f"  三阶电荷差分相对误差: {100*final['d3_relative_error']:.4f}%（门槛10%）",
        f"  扩展到全部49条能量曲线的最大 NRMSE: {100*allcurves.max():.4f}%，Z={summary['all49_worst_charge']}。",
        f"  独立 NumPy 导出最大绝对差: {err:.3g}。",
        "函数内部常数在交付 frozen_bank 中全部冻结；可按源公式复算，无样条回退。没有在目标数据上测试此接口。",
        "",
        "筛选和优化记录",
        "初始候选的常数数为122、154、187；逐边拟合误差小不代表整网合格。",
        "整体联合校准后继续使用原门槛。接近整数电荷采样别名的正弦/余弦产生病态参数；",
        "以精确 Jacobian 和参数尺度校准处理收敛问题，候选常数未在二阶段修改。",
        "较小候选亦使用了该求解器；完整记录在 all_candidates.json 和各候选 plan/history 中。",
        "追加优化是同一源试验的自适应尝试，所选公式不能被称为数学上的最简式。",
        "",
        "解释边界",
        "查询网格保真不是独立实验验证，也不是三种子统计结果。",
        f"GEF 4/10 MeV 留出诊断 RMSE={diag['model_rmse']:.6f}，线性插值={diag['linear_rmse']:.6f}；该诊断历史上已被使用。",
        "数值模型在这项诊断上仍不如线性，因此尚不能把替换成功解释为已解决能量插值的可靠性。",
        "近周期2项来自候选拟合，没有作为输入写入；整数Z存在频率/相位别名，不是唯一连续物理振荡定律。",
        "GEF 的14 MeV仍有交替结构，忠实学习GEF不会自动让它完全消失。",
        "187个左右的常数仍偏复杂；分支可重参数化，因此尚不能给每个分支贴唯一物理机制标签。",
        "",
        "图：01_numeric_gef.png、02_symbolic_gef.png、03_replacement_error.png、04_energy_curves.png。",
        "公式：selected_formula/expressions.txt、formula.json、formula_numpy.py。",
        "复现：run_stage1_product_screen.py 分阶段运行，再按各续训 plan 运行 continuation/scaled 脚本，最后运行本报告脚本。",
    ]
    (OUT/"REPORT.txt").write_text("\n".join(lines),encoding="utf-8")
    code=OUT/"code/final";code.mkdir(exist_ok=True)
    paths=[ROOT/"pipeline/src/interpretability/product_symbolic.py",
        ROOT/"pipeline/tests/test_product_symbolic.py",ROOT/"tools/run_stage1_product_screen.py",
        ROOT/"tools/continue_stage1_product_fit.py",ROOT/"tools/trust_region_stage1_product.py",Path(__file__)]
    for p in paths:
        shutil.copy2(p,code/p.name)
    summary["code_hashes"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write(OUT/"completion.json",summary)
    write(OUT/"status.json",dict(phase="complete",full_replacement_accepted=accepted,stage2_started=False))
    emit("COMPLETE",summary)


if __name__=="__main__":
    main()
