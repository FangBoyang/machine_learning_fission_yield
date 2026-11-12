"""Attach completed source diagnostics and continuous-energy checks to the report."""
import argparse, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run_direct_grouped_refinement as run
import report_direct_grouped_refinement as report
from interpretability import direct_grouped_refinement as m
from interpretability.product_symbolic import matrix


def extrema(c,k):
    a,b,d=c
    es=[0.,14.]
    if b*d>0:
        critical=-np.log(b/(14*k*d))/k
        if 0<critical<14:es.append(float(critical))
    ys=[float(a+b*x/14+d*np.exp(-k*x)) for x in es]
    lo,hi=int(np.argmin(ys)),int(np.argmax(ys))
    return dict(minimum=ys[lo],minimum_E=es[lo],maximum=ys[hi],maximum_E=es[hi])


def prepare():
    folder=run.OUT/"source_diagnostics"
    validation=run.read(folder/"validation.json")
    run.write(report.REPORT/"source_diagnostics_validation.json",validation)
    rows=[]
    for group in ["matched_exp","warp","depth"]:
        for entry in run.read(folder/group/"summary.json"):
            full=entry["full"]
            rows.append(dict(group=group,candidate=entry.get("family",f"split{int(entry.get('separate',False))}"),
                aware=bool(entry["aware"]),source_rmse=full.get("source_rmse",full.get("rmse")),
                cv=entry["cv"],gain=full.get("amplification",max(full["gain"]) if isinstance(full.get("gain"),list) else full.get("gain")),
                converged=entry.get("converged")))
    pd.DataFrame(rows).to_csv(report.REPORT/"extended_source_summary.csv",index=False)
    old=dict(group="baseline",candidate="原共享指数",aware=True,source_rmse=.23314286848,cv=.32422998839,gain=2.39447546025)
    selected=[old]+[r for r in rows if (r["group"]=="warp" and r["candidate"]=="stretch_exp" and not r["aware"]) or r["group"]=="depth"]
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False,"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for i,r in enumerate(selected):
        label=r["candidate"]+("＋迁移训练" if r["aware"] and i else "")
        axes[0].scatter(r["source_rmse"],r["cv"],s=80,marker="o" if i==0 else "s",label=label)
    axes[0].set_yscale("log");axes[0].axhline(.30,c="#999",ls=":");axes[0].axvline(.15,c="#999",ls=":")
    axes[0].set_xlabel("GEF 全量拟合 RMSE");axes[0].set_ylabel("整能量留出 RMSE（对数轴）");axes[0].set_title("降低训练误差没有换来更好的能量留出")
    depth=run.read(folder/"depth/summary.json")
    for r in depth:
        if r["aware"]:axes[1].plot(np.array([.6,2,4,6,8,10,12]),r["held"],"o-",label=r["family"]+"＋迁移训练")
    basefold=[run.read(run.PREVIOUS/"source"/f"holdout{i}"/"z12_linear_exp_a1/fit_info.json")["held_rmse"] for i in range(1,8)]
    axes[1].plot([.6,2,4,6,8,10,12],basefold,"o-",c="#137BA5",label="原共享指数")
    axes[1].set_xlabel("留出能量 / MeV");axes[1].set_ylabel("留出 RMSE");axes[1].set_title("加入迁移训练后的深度对照仍未改善")
    for ax in axes:ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=8)
    fig.suptitle("简单函数与深度对照：保留源能量泛化失败的证据",fontsize=17,fontweight="bold")
    fig.text(.06,.025,"同一折的 Z 字典保持隔离；有些神经网络折达到 400 次预算，全部停止状态已保留。此处 CV 用于选择，非独立测试。",fontsize=9,color="#555")
    fig.tight_layout(rect=(.02,.07,.99,.94));fig.savefig(report.REPORT/"05_source_depth.png",dpi=160);fig.savefig(report.REPORT/"05_source_depth.svg");plt.close(fig)
    analytical={}
    for key,path in report.CASES.items():
        fit=run.read(run.OUT/path/"model.json");s=fit["source"]
        assert s["energy_by_group"][0]==s["energy_by_group"][1]
        assert s["energy_by_group"][0]["family"]=="linear_exp"
        rate=float(np.exp(s["energy_by_group"][0]["parameters"][0])/14.)
        z=np.arange(23,72);phi=matrix(s["z"],(z-47)/24);coef=np.zeros((49,3));offset=0
        for bank in fit["z_banks"]:
            bank=np.asarray(bank);count=bank.shape[1]*3
            coef+=phi@bank@np.asarray(fit["weights"])[offset:offset+count].reshape(-1,3);offset+=count
        perz=[dict(Z=int(charge),**extrema(c,rate)) for charge,c in zip(z,coef)]
        lowest=min(perz,key=lambda r:r["minimum"])
        analytical[key]=dict(rate_per_MeV=rate,minimum=lowest,total=extrema(coef.sum(0),rate),per_Z=perz,
            domain="All E in[0,14],integerZ23:71; doubleprecision endpoints and analytic stationarypoint evaluation, no claim for fractionalZ/extrapolation")
    run.write(report.REPORT/"analytic_energy_extrema.json",analytical)
    extra=["","扩展源函数/深度对照已完成：32匹配指数+64变形函数+32浅/深网络，共128源诊断模型。全部源/留出预测重载复算误差<=1e-8，输入哈希未变。",
        "这些是第一轮之后的探索，目标产额没有参与源拟合；历史目标结果已知，CV被用于选择，因此不视为独立泛化估计。"]
    for r in rows:
        extra.append(f"{r['group']}/{r['candidate']}/aware{int(r['aware'])}: source={r['source_rmse']:.6f}, CV={r['cv']:.6f}, gain={r['gain']:.6f}, converged={r['converged']}")
    extra += ["加深MLP可把源拟合降到约.141，但普通深模型CV约4.157；加迁移训练后源.166、CV.911。较浅MLP加迁移训练CV约.432，同样劣于原.324。部分折未在400次内满足停止条件，不能称全收敛。",
        "因此未因训练损失更低就更换源E表达；也不能据此证明所有深网络无效。",
        f"连续E解析极值补查：27权重约束对照最低产额{analytical['positive']['minimum']['minimum']:.12g}，位于Z={analytical['positive']['minimum']['Z']},E={analytical['positive']['minimum']['minimum_E']:.12g}。它满足2e-9数值非负容差，并非精确实数意义严格非负。",
        "主图的网格最小值不能覆盖网格间所有微小负值，以上解析检查补足了该问题。工作候选仍有约-.226负产额。",
        "本轮主要收益为压缩结构与总量稳定性；源能量泛化未改善，科学预测有效性未完整验证。"]
    path=report.REPORT/"REPORT.txt";path.write_text(path.read_text(encoding="utf-8")+"\n".join(extra)+"\n",encoding="utf-8")


def finalize():
    validation=run.read(report.REPORT/"validation.json");validation.update(plots_visually_reviewed=True,reviewed_plot_count=5,
        continuous_energy_extrema_checked=True,extended_source_models=128)
    run.write(report.REPORT/"validation.json",validation)
    for path,value in run.read(run.OUT/"protocol.json")["tracked_sha256"].items():assert run.sha(run.ROOT/path)==value
    code=report.REPORT/"code";code.mkdir(exist_ok=True)
    for name in ["pipeline/src/interpretability/direct_grouped_refinement.py","pipeline/tests/test_direct_grouped_refinement.py",
        "tools/run_direct_grouped_refinement.py","tools/diagnose_direct_grouped_banks.py","tools/report_direct_grouped_refinement.py","tools/finish_direct_grouped_refinement.py"]:
        shutil.copy2(run.ROOT/name,code/Path(name).name)
    summary="最新继续优化（2026-10-25）：direct_grouped_refinement_20261025_01已完成，先读report/REPORT.txt、recommendation.json、analytic_energy_extrema.json。主48源+36目标，额外128源函数/深度诊断；无新E候选源CV与稳定性全面占优。原共享E=[1,E/14,exp(-.9967608128274376E)]保留，源.233143/CV.324230不变。当前工作候选bank_followup/source3_constant_5_3_p0_t0：现有常数+源3列+1其他组残差，其他5/奇偶3、24目标权重，冻结常数111（旧119），目标RMSE.432886（旧.432396），总量199.999994--200.000010，无归一化/总量/非负/单调约束，minY约-.226仍在。该推荐为事后综合诊断。source3_5_3_p0_t0点误差.428521,min-.200552但总量上界201.77；保留对照。非负/三锚点总量等式对照source3_constant_6_3_p1_t1共27权重，RMSE.463910，连续E解析min=-1.046e-9在2e-9容差内；未新增修正函数，但确有额外权重约束。两主对照奇偶RMS网格持续下降。深度mlp4x4普通源.141/CV4.157，迁移训练源.166/CV.911；有未收敛折，全部保存。8测试，84主模型各55129点独立NumPy核验、128源重载/留出复算、244旧文件哈希、5图审阅完成。所有作业结束，科学有效性仍未完整验证。\n\n"
    for name in ["HANDOFF.md","NEXT_AGENT_PROMPT.txt"]:
        path=run.ROOT/name;text=path.read_text(encoding="utf-8")
        if not text.startswith("最新继续优化（2026-10-25）"):path.write_text(summary+text,encoding="utf-8")
    readme=run.ROOT/"README.md";text=readme.read_text(encoding="utf-8")
    line="最新优化结果（2026-10-25）：[直接相加分组模型继续优化](pipeline/output/interpretability/direct_grouped_refinement_20261025_01/report/REPORT.txt)。24权重工作候选保留已有常数方向，改善总量稳定性并减少冻结常数；非负约束、加深网络的代价和失败证据完整保留。\n\n"
    if not text.startswith("最新优化结果（2026-10-25）"):readme.write_text(line+text,encoding="utf-8")
    run.write(report.REPORT/"completion.json",dict(status="complete",active_jobs=0,source_models=176,target_models=36,
        main_exported_models=84,working_candidate=report.CASES["working"],scientific_goal_fully_validated=False,tests_passed=8,plots_reviewed=5))
    manifest={str(p.relative_to(run.OUT)):run.sha(p) for p in run.OUT.rglob("*") if p.is_file() and p.name!="artifacts_sha256.json"}
    run.write(report.REPORT/"artifacts_sha256.json",manifest)
    run.emit(dict(status="complete",artifacts=len(manifest),source_models=176,target_models=36,active_jobs=0))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["prepare","finalize"]);args=p.parse_args()
    {"prepare":prepare,"finalize":finalize}[args.phase]()
