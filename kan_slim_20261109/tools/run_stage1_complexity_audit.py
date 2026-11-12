"""Audit source complexity and three-energy sampling before retraining.

Reads GEF yields and existing source formulas only. Polynomial fits are a
capacity probe with free coefficients at each integer Z, not new compact
two-input formulas and not lower bounds for arbitrary energy dictionaries.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"pipeline/output/interpretability"
SOURCE=BASE/"stage1_product_screen_20261020_01"
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/matplotlib"))
sys.path.insert(0,str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from interpretability.product_symbolic import numpy_predict
from interpretability.source_complexity import (
    expression_size, formula_energy_geometry, energy_geometry, pareto_flags)

def read(path):return json.loads(path.read_text(encoding="utf-8"))
def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2)))
def poly(e,degree):return np.polynomial.legendre.legvander((np.asarray(e)-7)/7,degree)


def run(args):
    out=BASE/args.run_id
    out.mkdir(parents=True,exist_ok=False)
    source= pd.read_csv(SOURCE/"source.csv",float_precision="round_trip")
    table=source.pivot(index="E",columns="Z",values="Yield").sort_index()
    energies,y=table.index.to_numpy(),table.to_numpy()
    dense_e=np.linspace(0,14,561)
    # Source GEF has a 0.6 MeV slice; the target design has 0.5 MeV.
    # Read only the saved design metadata, never target yield labels.
    design_path=BASE/"grouped_product_transfer_20261020_01/protocol.json"
    anchors=np.array(read(design_path)["target_provenance"]["energies"])
    assert len(anchors)==3 and np.isclose(anchors[1],.5) and np.isclose(anchors[2],14.)
    selected=read(SOURCE/"selected_formula/formula.json")
    inputs={str(SOURCE/"source.csv"):sha(SOURCE/"source.csv"),
            str(SOURCE/"selected_formula/formula.json"):sha(SOURCE/"selected_formula/formula.json"),
            str(design_path):sha(design_path)}
    rows=[]
    geometries={}
    for old in read(SOURCE/"all_candidates.json"):
        name=old["candidate"]
        path=SOURCE/name/"formula.json"
        if not path.exists():
            raise FileNotFoundError(path)
        inputs[str(path)]=sha(path)
        spec=read(path)
        size=expression_size(spec)
        geometry=formula_energy_geometry(spec,dense_e,anchors)
        geometries[name]=geometry
        pred=numpy_predict(spec,source[["Z","E"]].to_numpy())
        rows.append(dict(candidate=name,constants=size["stored_constants"],
                         z_basis=size["z"]["scalar_basis_functions"],
                         e_basis=size["e"]["scalar_basis_functions"],
                         z_atoms=size["z"]["atom_blocks"],e_atoms=size["e"]["atom_blocks"],
                         atom_tree_nodes=size["expanded_atom_tree_nodes"],
                         source_rmse=rms(pred-source.Yield.to_numpy()),
                         energy_dimension=geometry["dense_rank"],
                         energy_anchor_rank=geometry["anchor_rank"],
                         energy_nullity=geometry["invisible_directions"],
                         identifiable_l2_gain=geometry["max_identifiable_l2_gain"],
                         old_teacher_fidelity_accepted=old["accepted"]))
    objectives=["source_rmse","constants","energy_nullity"]
    for row,flag in zip(rows,pareto_flags(rows,objectives)):
        row["pareto_source_fit_size_nullity"]=flag
        row["eligible_for_unrestricted_three_energy_readout"]=(row["energy_nullity"]==0)
    pd.DataFrame(rows).to_csv(out/"candidate_complexity.csv",index=False)
    chosen_geometry=formula_energy_geometry(selected,dense_e,anchors)
    write(out/"selected_size.json",expression_size(selected))
    write(out/"energy_geometry.json",dict(energy_grid=dense_e.tolist(),anchor_energies=anchors.tolist(),
                                         selected=chosen_geometry,candidates=geometries))

    # Direct GEF probe: positive-root least squares, then square predictions.
    # Z is tabulated here. No teacher query values enter fitting or selection.
    probes=[]
    predictions=[]
    for degree in (1,2,3):
        coeff=np.linalg.lstsq(poly(energies,degree),np.sqrt(y),rcond=1e-12)[0]
        full=(poly(energies,degree)@coeff)**2
        errors=[]
        baseline_errors=[]
        fold_rmse={}
        for index in range(1,len(energies)-1):
            keep=np.arange(len(energies))!=index
            fold_coeff=np.linalg.lstsq(poly(energies[keep],degree),np.sqrt(y[keep]),rcond=1e-12)[0]
            p=(poly(energies[index:index+1],degree)@fold_coeff)[0]**2
            baseline=np.array([np.interp(energies[index],energies[keep],v) for v in y[keep].T])
            errors.append(p-y[index]);baseline_errors.append(baseline-y[index])
            fold_rmse[str(float(energies[index]))]=rms(p-y[index])
            predictions.extend(dict(degree=degree,E=float(energies[index]),Z=int(z),
                                    GEF=float(truth),prediction=float(value),linear=float(linear))
                               for z,truth,value,linear in zip(table.columns,y[index],p,baseline))
        geometry=energy_geometry(poly(dense_e,degree),poly(anchors,degree))
        probes.append(dict(degree=degree,energy_dimension=degree+1,
                           source_root_ls_yield_rmse=rms(full-y),
                           leave_one_interior_energy_rmse=rms(errors),
                           linear_leave_one_interior_energy_rmse=rms(baseline_errors),
                           per_energy_rmse=fold_rmse,
                           energy_nullity=geometry["invisible_directions"],
                           max_identifiable_l2_gain=geometry["max_identifiable_l2_gain"],
                           coefficients_at_integer_z=coeff.tolist()))
    write(out/"source_energy_probes.json",dict(source_energies=energies.tolist(),charges=table.columns.tolist(),
          method="Global least squares on sqrt(GEF yield), not optimized yield loss; free coefficients for every integer Z",
          folds="Leave one interior GEF energy out; refit coefficients from remaining GEF energies each time",
          limitation="Diagnostic model selection on reused GEF data, not independent target validation or a compact Z expression",
          models=probes))
    pd.DataFrame(predictions).to_csv(out/"source_energy_probe_holdouts.csv",index=False)

    plt.rcParams.update({"font.family":FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name(),
                         "font.size":11,"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(14,5.6))
    h=np.asarray(chosen_geometry["normalized_null_curves"])[:,0]
    axes[0].plot(dense_e,h,c="#286bb1",lw=2,label="现有四个g(E)的一个线性组合")
    axes[0].scatter(anchors,np.zeros(3),s=55,facecolors="white",edgecolors="#ad462e",zorder=5,label="三个目标能量：取值均为0")
    axes[0].axhline(0,c="#888",lw=.7)
    axes[0].set_title("现有模型：目标点看不见的能量方向")
    axes[0].set_ylabel("h(E)，全域最大绝对值归一到1")
    axes[0].legend(frameon=False,fontsize=9)
    for degree,color in [(1,"#27886c"),(2,"#a65a25")]:
        geometry=energy_geometry(poly(dense_e,degree),poly(anchors,degree))
        axes[1].plot(dense_e,geometry["identifiable_l2_gain"],lw=2,c=color,
                     label=f"{degree+1}个能量基函数（{degree}次多项式）")
    axes[1].set_title("减少到三个函数，仍可能放大锚点误差")
    axes[1].set_ylabel("潜在振幅的误差放大因子")
    axes[1].legend(frameon=False,fontsize=9)
    for ax in axes:
        ax.set_xlabel("能量 E / MeV");ax.set_xlim(-.2,14.2);ax.grid(alpha=.15)
    fig.suptitle("一阶段应同时控制表达式大小与能量可识别性",x=.075,ha="left",fontsize=18,fontweight="bold")
    fig.text(.075,.065,"左图是函数空间诊断，不是新的产额预测。右图说明0与0.5 MeV接近，三点满秩仍不等于稳定。",color="#555")
    fig.text(.075,.025,"仅使用GEF公式和能量坐标；本次未读取目标产额、未替换现有模型。",color="#555")
    fig.subplots_adjust(top=.78,bottom=.22,left=.075,right=.98,wspace=.28)
    fig.savefig(out/"01_energy_identifiability.png",dpi=160);plt.close(fig)

    write(out/"complexity_policy.json",dict(
        status="candidate_audit_implemented; source_search_redesign_not_trained",
        objectives=objectives,
        counted_complexity=["stored constants","atom blocks","scalar basis functions","expanded atom tree nodes"],
        primary_energy_budget_candidates=[2,3],
        energy_dimension_4="control only for unrestricted three-anchor transfer; needs extra restrictions or labels",
        no_guarantee_from_dimension_cap=True,
        proposed_source_search="Fit source GEF directly with complexity budgets; teacher fidelity is a secondary diagnostic",
        source_selection="Pareto fit/size/geometry plus refitted whole-energy holdouts; do not claim target validation",
        separate_z_e_budgets=True,
        no_required_specific_decay_or_cutoff=True,
        no_posthoc_relaxation_to_rename_old_failed_formula=True,
        target_yield_labels_read=0))
    selected_size=expression_size(selected)
    summary=dict(status="awaiting_visual_review",run_id=args.run_id,
                 selected_constants=selected_size["stored_constants"],
                 z_basis=selected_size["z"]["scalar_basis_functions"],
                 e_basis=selected_size["e"]["scalar_basis_functions"],
                 energy_dimension=chosen_geometry["dense_rank"],
                 invisible_energy_directions=chosen_geometry["invisible_directions"],
                 shared_invisible_readout_directions=4*chosen_geometry["invisible_directions"],
                 grouped_invisible_readout_directions=8*chosen_geometry["invisible_directions"],
                 null_anchor_max_abs=chosen_geometry["normalized_null_anchor_max_abs"],
                 candidate_rows=len(rows),target_yield_labels_read=0,
                 selected_new_formula=False)
    write(out/"completion.json",summary)
    lines=[
        "一阶段表达式复杂度与能量可识别性审计（2026-10-20）",
        "",
        "现有模型可作为经验代理，但尚不足以作为简洁物理定律或稳定迁移先验。",
        f"源式包含{selected_size['stored_constants']}个存储常数，Z字典{summary['z_basis']}个标量基函数，E字典{summary['e_basis']}个标量基函数，组合为4个g(E)。",
        "固定的187常数不是二阶段187个自由参数；二阶段外部连接16/32参数，目标可识别12/24。",
        f"四个独立g(E)在三个锚点存在{summary['invisible_energy_directions']}个不可见方向，归一化后锚点最大绝对值{summary['null_anchor_max_abs']:.3g}。",
        "令h(E)为该组合，则δS(Z,E)=u(Z)h(E)在全部147目标点精确为0，却能改变中间预测。漂移幅度受参数限制和先验影响，不能仅由项数推定。",
        "",
        "现有筛选已使用每新增常数带来的拟合收益、200常数预算、最小合格公式；不是完全没考虑复杂度。",
        "主要局限：固定四分支、以蒸馏复杂教师的保真门槛为主，且三种候选主要缩小Z字典，均保留四维E空间。",
        "旧154常数版本GEF RMSE约0.08081，187常数选中版约0.06247；旧小候选未通过全部教师保真门槛，不能改口说它已合格。",
        "",
        "本次已实现：公式大小统计、对基函数可逆换基不变的能量几何诊断、多目标Pareto候选审核。",
        "全部旧候选对任意三锚点自由连接均仍有不可见能量方向，因此本次不宣布新的胜出公式。",
        "一阶段下一轮应直接权衡GEF误差、表达式大小和整能量留出误差；2/3能量维为主要候选，4维为对照。",
        "Z/E复杂度分别计量；Z需要表达离散交替结构，不能与E按同一标准盲目删项。",
        "减少到3维只消除精确零空间，不保证稳定；0与0.5MeV很近，二次多项式的潜在振幅误差放大约10。",
        "",
        "直接GEF能量容量探针（平方根最小二乘，每个整数Z系数自由，非完整解析新公式）：",
    ]
    lines.extend(f"能量维{p['energy_dimension']}: 源点RMSE={p['source_root_ls_yield_rmse']:.6f}; 整能量留出RMSE={p['leave_one_interior_energy_rmse']:.6f}; 线性插值参考={p['linear_leave_one_interior_energy_rmse']:.6f}"
                 for p in probes)
    lines.extend(["",
        "容量探针只检查一种简单多项式能量空间，不能视为一般低维表达的最优值或下界。",
        "未读取目标产额；目标能量坐标来自既有训练协议。GEF低能切片为0.6MeV，不能替代目标0.5MeV坐标。",
        "GEF历史反复使用，本次留出是选择诊断而非最终独立验证。",
        "没有重新训练完整符号搜索或替换一阶段模型。图和本审计结论不能证明目标中间能量已可靠。",
        "方法参考：https://github.com/astroautomata/PySR/blob/master/docs/src/options.md（误差与复杂度联合选式；未引入PySR依赖）。"])
    (out/"REPORT.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    code=out/"code";code.mkdir()
    for path in [Path(__file__),ROOT/"pipeline/src/interpretability/source_complexity.py",
                 ROOT/"pipeline/tests/test_source_complexity.py"]:
        shutil.copy2(path,code/path.name)
    for path,checksum in inputs.items():
        assert sha(Path(path))==checksum
    write(out/"input_hashes.json",inputs)
    write(out/"artifacts_sha256.json",{str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()})
    print(json.dumps(dict(summary=summary,probes=[{k:p[k] for k in [
        "degree","source_root_ls_yield_rmse","leave_one_interior_energy_rmse",
        "linear_leave_one_interior_energy_rmse","max_identifiable_l2_gain"]} for p in probes]),ensure_ascii=True))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",default="stage1_complexity_audit_20261020_02")
    run(parser.parse_args())
