"""Plot saved JENDL models on identical Z/E axes; no refitting."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
import json, hashlib, importlib.util, shutil
import optimize_jendl_basis_release as run
from optimize_jendl_basis_release import m, grid
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = run.ROOT / "pipeline/output/interpretability/jendl_energy_comparison_20261025_01"
LABELS = {"old24":"原版 24 权重", "old30":"上轮 30 权重", "working36":"本轮 36 权重", "positive36":"36 权重 + 非负约束"}
STYLE = {
    "old24":dict(color="#858D95", linestyle="--", linewidth=1.7, zorder=2),
    "old30":dict(color="#C38A36", linestyle="-.", linewidth=1.5, zorder=3),
    "working36":dict(color="#087DAA", linestyle="-", linewidth=2.0, zorder=5),
    "positive36":dict(color="#31866D", linestyle=":", linewidth=1.9, zorder=4),
}


def legend(fig, data=False):
    handles=[Line2D([0],[0],label=LABELS[k],**STYLE[k]) for k in LABELS]
    if data:handles.append(Line2D([0],[0],label="JENDL 训练点",marker="o",linestyle="none",
        markerfacecolor="white",markeredgecolor="#222",markersize=5))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.945),ncol=len(handles),frameon=False,fontsize=10)


def save(fig, name, title, footer, data=False):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    legend(fig,data)
    fig.text(.06,.018,footer,fontsize=10,color="#555")
    fig.tight_layout(rect=(.025,.045,.99,.89))
    fig.savefig(OUT/(name+".png"),dpi=170)
    fig.savefig(OUT/(name+".svg"))
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=False)
    rec=run.read(run.OUT/"report/recommendation.json")
    paths={"old24":run.OUT/"models/release_none/model.json",
           "old30":run.OUT/"models/release_06/model.json",
           "working36":run.OUT/rec["working_model"],
           "positive36":run.OUT/rec["constrained_alternative"]["path"]}
    models={k:run.read(p) for k,p in paths.items()}
    t=pd.read_csv(run.OUT/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    z=np.sort(t.Z.unique());e=np.linspace(0,14,1401);query=grid(e,z)
    y,parts,validation={},{},{}
    export=[]
    for key,model in models.items():
        y[key]=m.target_predict(model,query).reshape(len(e),len(z))
        parts[key]=[v.reshape(len(e),len(z)) for v in m.target_components(model,query)]
        info=run.read(paths[key].with_name("fit_info.json"))
        assert info["success"]
        rmse=float(np.sqrt(np.mean((m.target_predict(model,t[["Z","E"]].to_numpy())-t.Yield.to_numpy())**2)))
        assert abs(rmse-info["rmse"])<1e-10
        spec=importlib.util.spec_from_file_location("saved_formula",paths[key].with_name("formula_numpy.py"))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        err=float(np.max(np.abs(module.yield_ze(query[:,0],query[:,1])-y[key].ravel())))
        assert err<1e-9
        assert np.max(np.abs(sum(parts[key])-y[key]))<1e-9
        validation[key]=dict(model_path=str(paths[key]),model_sha256=run.sha(paths[key]),
                             rmse=rmse,export_max_error=err,points=len(query))
        export.append(pd.DataFrame(dict(model=key,Z=query[:,0],E=query[:,1],Yield=y[key].ravel(),
            Rest=parts[key][0].ravel(),Osc=parts[key][1].ravel())))
    pd.concat(export,ignore_index=True).to_csv(OUT/"energy_predictions.csv",index=False)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"font.size":10,
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path"})
    fig,axes=plt.subplots(3,3,figsize=(16,11.5),sharex=True,sharey=True)
    for ax,en in zip(axes.flat,[0,.5,2,4,6,8,10,12,14]):
        i=int(round(en/.01))
        for key in LABELS:ax.plot(z,y[key][i],**STYLE[key])
        points=t[np.isclose(t.E,en,atol=1e-6,rtol=0)]
        if len(points):ax.scatter(points.Z,points.Yield,s=19,facecolors="white",edgecolors="#222",lw=.8,zorder=7)
        ax.set_title("E ≈ 0 MeV（热中子）" if en==0 else f"E = {en:g} MeV",fontsize=12)
        ax.set_xlim(23,71);ax.set_ylim(-.7,22.5);ax.set_xticks([25,35,45,55,65])
        ax.set_xlabel("电荷数 Z");ax.set_ylabel("电荷产额 Y");ax.axhline(0,c="#aaa",lw=.5);ax.grid(alpha=.15)
    save(fig,"01_energy_slices","相同坐标下对比：0–14 MeV 的产额分布演化",
         "四个模型直接加载，未重新训练或归一化。仅热中子、0.5、14 MeV 有 JENDL 训练点；其他能量为模型推断。",True)
    fig,axes=plt.subplots(2,3,figsize=(15.5,8.5))
    for ax,charge in zip(axes.flat,[38,39,46,50,54,55]):
        j=int(np.where(z==charge)[0][0])
        for key in LABELS:ax.plot(e,y[key][:,j],**STYLE[key])
        points=t[t.Z==charge]
        ax.scatter(points.E,points.Yield,s=27,facecolors="white",edgecolors="#222",lw=1,zorder=7)
        ax.set_title(f"Z = {charge}",fontsize=12);ax.set_xlim(-.15,14.2)
        ax.set_xlabel("能量 E / MeV");ax.set_ylabel("电荷产额 Y");ax.grid(alpha=.15)
    save(fig,"02_fixed_Z_energy","固定 Z 对比：左右峰与谷区的连续能量曲线",
         "Z38/39 与 Z54/55 为相邻电荷数，便于比较奇偶起伏；Z46/50 为谷区与峰间过渡。曲线平滑不代表已获独立验证。",True)
    fig,axes=plt.subplots(2,2,figsize=(14.5,8.5))
    right=(z>=51)&(z<=59)
    for key in LABELS:
        osc=parts[key][1]
        values=[np.sqrt(np.mean(osc**2,axis=1)),np.sqrt(np.mean(osc[:,right]**2,axis=1)),
                y[key].min(axis=1),y[key].sum(axis=1)-200]
        for ax,value in zip(axes.flat,values):ax.plot(e,value,**STYLE[key])
    titles=["全 Z 范围：奇偶候选组 RMS","右峰 Z51–59：奇偶候选组 RMS","尾部：每个能量下的最小产额","总产额与 200 的差"]
    for ax,title in zip(axes.flat,titles):
        ax.set_title(title,fontsize=12);ax.set_xlim(0,14);ax.set_xlabel("能量 E / MeV");ax.grid(alpha=.15)
    axes[0,0].set_ylabel("RMS");axes[0,1].set_ylabel("RMS")
    axes[0,1].axvspan(1.92,3.611,color="#087DAA",alpha=.07,zorder=0)
    axes[0,1].text(2.8,2.2,"本轮右峰小回升区间",fontsize=9,color="#087DAA",ha="center")
    axes[1,0].axhline(0,c="#aaa",lw=.7);axes[1,0].set_ylabel("最小 Y")
    axes[1,1].set_ylabel("ΣY − 200")
    save(fig,"03_odd_and_totals","整体奇偶衰减、局部回升与尾部负值的对照",
         "奇偶候选组是模型内的函数分组，不是唯一物理分解。整体 RMS 下降不等于每个峰区都单调下降。")
    for key,path in paths.items():assert run.sha(path)==validation[key]["model_sha256"]
    run.write(OUT/"validation.json",dict(models=validation,no_refit=True,no_normalization=True,
        all_axes_shared_within_energy_slices=True,energy_range=[0,14],integer_Z_range=[23,71],
        plots_reviewed=False))
    lines=["能量演化对照图｜2026-10-25","",
        "01_energy_slices.png/svg：同一Z/Y坐标，热中子、0.5、2、4、6、8、10、12、14MeV产额分布。",
        "02_fixed_Z_energy.png/svg：Z38、39、46、50、54、55的连续能量曲线，叠加JENDL训练点。",
        "03_odd_and_totals.png/svg：全域/右峰奇偶RMS、最小产额、总产额偏差。",
        "energy_predictions.csv：4模型在1401个能量×49整数Z的直接查询值及两组贡献。","",
        "统一颜色：灰虚线=原24；橙点划线=上轮30；蓝实线=本轮36；绿点线=同36加非负和三个锚点总量等式约束。",
        "非负对照读取已收敛budget20版本，在2e-9容差内非负；没有引用12轮未达容差的旧结果。",
        "未进行任何重训练、插值数据替代或归一化；全部147个参考点都是训练点，中间能量无独立JENDL真值。","模型："]
    lines.extend(f"{key}: {path}" for key,path in paths.items())
    (OUT/"README.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    print(json.dumps(dict(status="plots_created",output=str(OUT),models=validation)),flush=True)


if __name__=="__main__":main()
