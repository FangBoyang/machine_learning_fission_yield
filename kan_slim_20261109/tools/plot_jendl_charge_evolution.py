"""Plot one charge's saved-model energy evolution, with a low-energy zoom."""
from pathlib import Path
import argparse, importlib.util, shutil
import plot_jendl_energy_comparison as comparison
from plot_jendl_energy_comparison import run, np, pd, plt, LABELS, STYLE


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--z",type=int,default=52)
    args=parser.parse_args()
    charge=args.z
    if charge not in range(23,72):raise ValueError("Saved models cover integer Z=23..71")
    out=comparison.OUT/f"Z{charge}"
    out.mkdir(exist_ok=False)
    metadata=run.read(comparison.OUT/"validation.json")
    target=pd.read_csv(run.OUT/"target.csv",float_precision="round_trip")
    points=target[target.Z==charge].sort_values("E")
    assert len(points)==3
    energy=np.linspace(0,14,1401)
    data=pd.DataFrame(dict(E=energy,Z=charge))
    anchors=points[["Z","E","Yield"]].copy()
    for key,item in metadata["models"].items():
        path=Path(item["model_path"])
        assert run.sha(path)==item["model_sha256"]
        spec=importlib.util.spec_from_file_location("saved_formula",path.with_name("formula_numpy.py"))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        data[key]=module.yield_ze(charge,energy)
        anchors[key]=module.yield_ze(charge,points.E.to_numpy())
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"font.size":11,
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path"})
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.7),gridspec_kw={"width_ratios":[1.35,1]})
    for ax,limit,title in zip(axes,[14,4],["完整能区：0–14 MeV","低能放大：0–4 MeV"]):
        keep=energy<=limit
        for key in LABELS:ax.plot(energy[keep],data.loc[keep,key],**STYLE[key])
        selected=points[points.E<=limit+1e-6]
        ax.scatter(selected.E,selected.Yield,s=42,facecolors="white",edgecolors="#222",linewidth=1.2,zorder=7)
        ax.set_xlim(-.03*limit,limit+.03*limit)
        ax.set_title(title,fontsize=13);ax.set_xlabel("能量 E / MeV");ax.set_ylabel("电荷产额 Y");ax.grid(alpha=.17)
    fig.suptitle(f"Z = {charge}：四个版本的能量演化对比",fontsize=18,fontweight="bold",y=.985)
    comparison.legend(fig,data=True)
    fig.text(.06,.025,"圆点为 JENDL 训练数据；曲线直接来自已保存模型，未重新拟合或归一化。中间能量没有独立目标真值。",fontsize=10,color="#555")
    fig.tight_layout(rect=(.02,.065,.99,.86))
    for extension in ["png","svg"]:fig.savefig(out/f"Z{charge}_energy_evolution.{extension}",dpi=180)
    plt.close(fig)
    data.to_csv(out/"energy_predictions.csv",index=False)
    anchors.to_csv(out/"anchor_comparison.csv",index=False)
    run.write(out/"validation.json",dict(Z=charge,models=metadata["models"],no_refit=True,
        no_normalization=True,model_files_unchanged=True,energy_points=len(energy),plot_reviewed=False))
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    print(anchors.to_string(index=False))
    print(str(out.resolve()))


if __name__=="__main__":main()
