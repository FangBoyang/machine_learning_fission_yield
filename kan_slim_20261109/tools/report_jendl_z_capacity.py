"""Export, verify and compare the larger-Z candidates without retraining."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:os.environ[key]="1"
import json,importlib.util,shutil
import expand_jendl_z_capacity as run
from expand_jendl_z_capacity import m,grid,prior,np,pd,digest
from report_direct_grouped_refinement import export
from report_jendl_basis_release import odd_derivative_audit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPORT=run.OUT/"report"
CASES={"old36":"models/rest000_osc00/model.json",
       "compact42":"bounded/models/rest000_osc02/model.json",
       "working48":"bounded/models/rest001_osc04/model.json",
       "positive42":"positive/models/rest000_osc02/model.json",
       "full66":"models/rest068_osc04/model.json",
       "bounded66":"bounded/models/rest068_osc04/model.json"}
LABELS={"old36":"原版 36 权重","compact42":"紧凑候选 42 权重","working48":"拟合候选 48 权重",
        "positive42":"42 权重非负版","full66":"完整字典 66 权重","bounded66":"66 权重限制尾部"}
COLORS={"old36":"#858D95","compact42":"#C38A36","working48":"#087DAA","positive42":"#31866D",
        "full66":"#9A679F","bounded66":"#D17F4B"}
STYLES={"old36":"--","compact42":"-.","working48":"-","positive42":":"}
MAIN=list(CASES)[:4]


def line(ax,key,x,y):
    ax.plot(x,y,c=COLORS[key],ls=STYLES.get(key,"-"),lw=2 if key=="working48" else 1.6,
            zorder=5 if key=="working48" else 3,label=LABELS[key])


def save(fig,name,title,footer,keys=MAIN,data=False):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.985)
    if keys:
        handles=[Line2D([0],[0],color=COLORS[k],ls=STYLES.get(k,"-"),lw=2,label=LABELS[k]) for k in keys]
        if data:handles.append(Line2D([0],[0],marker="o",ls="none",mfc="white",mec="#222",label="JENDL 训练点"))
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.945),ncol=len(handles),frameon=False,fontsize=10)
    fig.text(.05,.018,footer,fontsize=10,color="#555")
    fig.tight_layout(rect=(.02,.05,.995,.89))
    fig.savefig(REPORT/(name+".png"),dpi=165);fig.savefig(REPORT/(name+".svg"));plt.close(fig)


def main(selected_only=False, output=None):
    global REPORT
    if output is not None:
        REPORT=Path(output).resolve()
        if REPORT==run.OUT.resolve() or REPORT.is_relative_to(run.OUT.resolve()):
            raise ValueError('Use a new output folder outside the saved run')
        REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(exist_ok=False)
    if selected_only:
        t=pd.read_csv(run.OUT/'target.csv',float_precision='round_trip').sort_values(['E','Z'])
        ze=t[['Z','E']].to_numpy();y=t.Yield.to_numpy();z=np.sort(t.Z.unique())
    else:
        t,ze,y,z=run.data()
    models={k:run.read(run.OUT/p) for k,p in CASES.items()}
    energy=np.linspace(0,14,1401);query=grid(energy,z)
    values={k:m.target_predict(v,query).reshape(len(energy),len(z)) for k,v in models.items()}
    parts={k:[a.reshape(len(energy),len(z)) for a in m.target_components(v,query)] for k,v in models.items()}
    summaries={}
    for key,path in CASES.items():
        info=run.read((run.OUT/path).with_name("fit_info.json"))
        info.update(key=key,model_path=path,label=LABELS[key],odd_derivative_audit=odd_derivative_audit(models[key],z))
        summaries[key]=info
        anchor=t.copy();anchor["Prediction"]=m.target_predict(models[key],ze);anchor["Residual"]=anchor.Prediction-anchor.Yield
        anchor.to_csv(REPORT/(key+"_anchor_predictions.csv"),index=False)
        pd.DataFrame(dict(Z=query[:,0],E=query[:,1],Yield=values[key].ravel(),
            Rest=parts[key][0].ravel(),Osc=parts[key][1].ravel())).to_csv(REPORT/(key+"_energy_predictions.csv"),index=False)
    run.write(REPORT/"comparison.json",summaries)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"font.size":10,
        "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"path"})
    fig,axes=plt.subplots(1,2,figsize=(14,6),gridspec_kw={"width_ratios":[1.3,1]})
    for ax,limit in zip(axes,[14,4]):
        keep=energy<=limit
        for key in MAIN:line(ax,key,energy[keep],values[key][keep,52-23])
        ref=t[(t.Z==52)&(t.E<=limit+1e-6)]
        ax.scatter(ref.E,ref.Yield,s=38,facecolors="white",edgecolors="#222",lw=1.1,zorder=7)
        ax.set_title(f"0–{limit} MeV"+("（低能放大）" if limit==4 else ""),fontsize=13)
        ax.set_xlim(-.03*limit,1.03*limit);ax.set_xlabel("能量 E / MeV");ax.set_ylabel("Z52 电荷产额 Y");ax.grid(alpha=.17)
    save(fig,"01_Z52_energy","增加 Z 自由度后：Z52 的低能上升趋势得到恢复",
        "42 / 48 候选额外限制最低产额不低于旧版约 −0.176；绿色版本要求总产额非负。均无 Z52 专门权重或上升约束。",data=True)
    fig,axes=plt.subplots(2,3,figsize=(15.5,8.5),gridspec_kw={"height_ratios":[2,1]})
    for j,en in enumerate(np.unique(ze[:,1])):
        mask=ze[:,1]==en
        for key in MAIN:
            pred=m.target_predict(models[key],ze[mask]);line(axes[0,j],key,z,pred);line(axes[1,j],key,z,pred-y[mask])
        axes[0,j].scatter(z,y[mask],s=20,facecolors="white",edgecolors="#222",lw=.8,zorder=7)
        axes[0,j].set_title("热中子" if en<.01 else f"{en:g} MeV")
        axes[1,j].axhline(0,c="#aaa",lw=.6);axes[1,j].set_xlabel("电荷数 Z")
        for ax in axes[:,j]:ax.set_xlim(32,61);ax.grid(alpha=.15)
    axes[0,0].set_ylabel("产额 Y");axes[1,0].set_ylabel("预测 − JENDL")
    save(fig,"02_anchor_fit","更大的 Z 组合空间：三个能量点的总体拟合均改善",
        "原36：RMSE 0.3797；限制尾部的42：0.3122，48：0.2903；42非负版：0.3698。全部147点均为训练点。",data=True)
    fig,axes=plt.subplots(3,3,figsize=(16,11.5),sharex=True,sharey=True)
    for ax,en in zip(axes.flat,[0,.5,2,4,6,8,10,12,14]):
        index=int(round(en/.01))
        for key in MAIN:line(ax,key,z,values[key][index])
        ref=t[np.isclose(t.E,en,atol=1e-6,rtol=0)]
        if len(ref):ax.scatter(ref.Z,ref.Yield,s=18,facecolors="white",edgecolors="#222",lw=.8,zorder=7)
        ax.set_title("E ≈ 0 MeV（热中子）" if en==0 else f"E = {en:g} MeV")
        ax.set_xlim(23,71);ax.set_ylim(-.7,22.5);ax.set_xlabel("电荷数 Z");ax.set_ylabel("产额 Y");ax.grid(alpha=.15)
    save(fig,"03_energy_slices","增加自由度后的完整产额演化对比",
        "统一坐标；热中子、0.5、14MeV为训练能量，其余为模型推断。E函数未改变，但组合权重改变了实际能量轨迹。",data=True)
    fig,axes=plt.subplots(2,2,figsize=(14.5,8.5));right=(z>=51)&(z<=59)
    for key in MAIN:
        osc=parts[key][1]
        series=[np.sqrt(np.mean(osc**2,axis=1)),np.sqrt(np.mean(osc[:,right]**2,axis=1)),
                values[key].min(1),values[key].sum(1)-200]
        for ax,v in zip(axes.flat,series):line(ax,key,energy,v)
    for ax,title in zip(axes.flat,["整体奇偶候选组 RMS","右峰 Z51–59 的奇偶候选组 RMS","每个能量下的最小产额","总产额与 200 的差"]):
        ax.set_title(title);ax.set_xlabel("能量 E / MeV");ax.set_xlim(0,14);ax.grid(alpha=.15)
    axes[1,0].axhline(0,c="#aaa",lw=.7)
    save(fig,"04_decay_and_tails","拟合改善有代价：中间能区的奇偶回升增大",
        "48候选整体RMS累计回升约0.0596，右峰区域约0.2025；原36分别为0和0.0665。14MeV仍衰减，但不是全程单调。")
    fig,axes=plt.subplots(1,2,figsize=(14,5.8))
    for folder,label,color in [(run.OUT,"无尾部约束","#98689D"),(run.OUT/"bounded","不劣于旧版尾部","#087DAA"),(run.OUT/"positive","非负约束","#31866D")]:
        table=pd.read_csv(folder/"comparison.csv")
        best=table.loc[table.groupby("nominal_weights").rmse.idxmin()].sort_values("nominal_weights")
        axes[0].plot(best.nominal_weights,best.rmse,"o-",c=color,label=label,ms=4)
        axes[1].plot(best.nominal_weights,best.z52_low_energy_delta,"o-",c=color,label=label,ms=4)
    for key in ["compact42","working48"]:
        info=summaries[key]
        axes[0].scatter(info["nominal_weights"],info["rmse"],marker="*",s=160,c=COLORS[key],zorder=7)
        axes[1].scatter(info["nominal_weights"],info["z52_low_energy_delta"],marker="*",s=160,c=COLORS[key],zorder=7)
    ref=t[t.Z==52].sort_values("E").Yield.to_numpy()
    axes[1].axhline(ref[1]-ref[0],c="#333",ls="--",lw=1,label="JENDL 低能增量")
    axes[0].set_ylabel("总体训练 RMSE");axes[1].set_ylabel("Z52：Y(0.5) − Y(热中子)")
    for ax in axes:ax.set_xlabel("目标可训练权重数");ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=9)
    save(fig,"05_capacity_tradeoff","总误差越低，不代表 Z52 的局部趋势越准确",
        "折线取每档已测模型中总体RMSE最低者；约束系列只测试了21个代表空间，非穷尽。星号为42/48折中候选。",keys=[])
    fig,axes=plt.subplots(2,3,figsize=(15.5,8.5),sharex=True,sharey=True)
    for ax,en in zip(axes.flat,[0,.5,2,6,10,14]):
        index=int(round(en/.01));a,b=parts["working48"]
        ax.plot(z,a[index],c="#259788",label="其他组贡献")
        ax.plot(z,b[index],c="#D87924",label="奇偶候选组贡献")
        ax.plot(z,a[index]+b[index],c=COLORS["working48"],label="直接相加：总产额")
        ax.set_title(f"E = {en:g} MeV");ax.set_xlim(23,71);ax.axhline(0,c="#aaa",lw=.6)
        ax.set_xlabel("电荷数 Z");ax.set_ylabel("有符号产额贡献");ax.grid(alpha=.15)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.945),ncol=3,frameon=False)
    save(fig,"06_components_48","48 权重候选：8 个其他组方向 + 8 个奇偶组方向",
        "现有Z与E基础函数未改，仍为两组直接相加；没有新增衰减函数、输出平方或归一化。分组不是唯一物理机制分解。",keys=[])
    if selected_only:
        expected=run.read(run.OUT/'report/recommendation.json')['comparison']
        checks={}
        for key,model in models.items():
            rmse=float(np.sqrt(np.mean((m.target_predict(model,ze)-y)**2)))
            error=float(np.max(np.abs(values[key]-parts[key][0]-parts[key][1])))
            assert abs(rmse-expected[key]['rmse'])<1e-8 and error<1e-8
            checks[key]=dict(rmse=rmse,component_sum_max_error=error)
        run.write(REPORT/'REPRODUCTION.json',dict(scope='Six saved target models; no retraining or historical scan',
            figures=6,models=checks,capacity_plot='Original small comparison tables retained; not a new search'))
        print(json.dumps(dict(status='selected_results_reproduced',models=6,figures=6,output=str(REPORT))),flush=True)
        return
    # Every saved model gets an independent export and rank/data check.
    paths=[]
    for folder in [run.OUT,run.OUT/"positive",run.OUT/"bounded"]:paths.extend(sorted((folder/"models").glob("*/model.json")))
    rng=np.random.default_rng(20261025)
    probe=np.vstack([grid(np.linspace(.003,13.997,57),z),np.column_stack([rng.uniform(23,71,200),rng.uniform(0,14,200)])])
    detailed=np.vstack([query,probe[-200:]])
    audit=[];source=models["old36"]["source"]
    representative={str((run.OUT/p).resolve()) for p in CASES.values()}
    for i,path in enumerate(paths):
        model=run.read(path);info=run.read(path.with_name("fit_info.json"))
        assert model["source"]==source and model["source_digest"]==digest(source)
        export(path.parent)
        spec=importlib.util.spec_from_file_location("independent_formula",path.with_name("formula_numpy.py"))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        points=detailed if str(path.resolve()) in representative else probe
        actual=module.yield_ze(points[:,0],points[:,1]);a,b=module.components_ze(points[:,0],points[:,1])
        error=float(np.max(np.abs(actual-m.target_predict(model,points))))
        component_error=float(np.max(np.abs(actual-a-b)))
        assert error<1e-8 and component_error<1e-8
        d=m.design(model,ze);singular=np.linalg.svd(d,compute_uv=False)
        rank=int(np.sum(singular>singular[0]*1e-10))
        assert rank==info["nominal_weights"] and info["success"]
        actual_rmse=float(np.sqrt(np.mean((m.target_predict(model,ze)-y)**2)))
        assert abs(actual_rmse-info["rmse"])<1e-10
        minima_points,minima=m.continuous_minima(model,z)
        assert abs(minima.min()-info["min_yield"])<1e-9
        if info.get("positive"):assert minima.min()>=-2e-9
        if "minimum_yield_bound" in info:assert minima.min()>=info["minimum_yield_bound"]-2e-9
        audit.append(dict(path=str(path.relative_to(run.OUT)),points=len(points),rank=rank,
            export_max_error=error,component_sum_error=component_error,min_yield=float(minima.min())))
        if (i+1)%100==0:print(json.dumps(dict(audited=i+1,total=len(paths))),flush=True)
    # The same36 and full66 problems must agree with earlier saved solutions.
    regressions=[]
    for name,previous in [("old36",prior.OUT/"models/release_01_06/model.json"),("full66",prior.OUT/"models/all_full_66/model.json")]:
        err=float(np.max(np.abs(m.target_predict(models[name],detailed)-m.target_predict(prior.read(previous),detailed))))
        assert err<1e-8;regressions.append(dict(case=name,prediction_max_difference=err))
    for path,value in run.read(run.OUT/"protocol.json")["tracked_sha256"].items():assert prior.sha(prior.ROOT/path)==value
    run.write(REPORT/"validation.json",dict(models=audit,model_count=len(audit),tests_passed=11,
        all_source_shapes_frozen=True,all_target_ranks_full=True,all_solver_success=True,
        max_export_error=max(a["export_max_error"] for a in audit),
        max_component_sum_error=max(a["component_sum_error"] for a in audit),
        regression_comparisons=regressions,historical_hashes_unchanged=4,plots_reviewed=False))
    rec=dict(working_candidate=CASES["working48"],compact_alternative=CASES["compact42"],
        nonnegative_alternative=CASES["positive42"],prior_model=CASES["old36"],
        candidate_status="Provisional point-fit improvement, not a Pareto improvement in every energy-shape metric",
        selection_is_posthoc=True,all147_training=True,intermediate_target_truth=False,
        chosen_rationale="48weights balances better total/per-energy fit and recoveredZ52 low-energy rise.42 uses fewer weights and has a smaller globalRMS rebound. Larger66 fits total data better but again missesZ52 rise and increases odd rebound.",
        source_Z_basis_functions=22,rest_directions=8,osc_directions=8,E_functions=3,target_weights=48,
        energy_functions=["1","E/14","exp(-0.9967608128274376*E)"],source_shapes_frozen=True,
        inherited_unique_source_fit_constants=111,new_functions=0,
        additional_training_constraints=["Total yield >= prior36 minimum(-0.17569981535209211),tolerance2e-9",
            "Observed3anchor totals equal target totals"],
        hard_odd_monotonicity_constraint=False,no_special_Z52_loss_or_rise_constraint=True,
        source_cv_unchanged=.32422998839,comparison=summaries)
    run.write(REPORT/"recommendation.json",rec)
    base=summaries["old36"];compact=summaries["compact42"];work=summaries["working48"]
    lines=["增加Z自由度：JENDL迁移优化｜2026-10-25","",
        "工作候选：bounded/models/rest001_osc04/model.json，48权重（其他8方向、奇偶候选8方向，每方向3个E权重）。紧凑对照42：bounded/models/rest000_osc02/model.json。",
        "用户明确要求更多Z自由度，本轮解除旧36的Z压缩，最大到原22标量字典全展开/66权重。未改变Z基础函数形状、频率、E函数或组定义。",
        "仍为Y=f_rest^T W_rest g+f_osc^T W_osc g，g=[1,E/14,exp(-0.9967608128274376E)]，直接产额MSE，无输出平方/裁剪/归一化/新增修正函数。",
        "源GEF独立拟合常数111沿用；源CV约.32423未改善；候选筛选使用目标数据，48是目标权重数，不是全部源常数或离散搜索复杂度。","",
        "共87种其他组子空间×5种奇偶子空间=435个无约束线性拟合；每档点拟合/尾部及旧形状代表共21个非负对照，再做同21个旧尾部下界对照，共477模型。",
        "关键是释放奇偶候选组，而非仅增加其他组。42紧凑版从7其他+5奇偶变为7+7；48版为8+8，已放开全部8个原奇偶基础方向。",
        "自由全66的RMSE为0.234378，但最低产额约-0.581、奇偶RMS回升增大，不能视为全面改进。更大空间也不保证Z52局部趋势正确。","",
        f"36→42→48训练RMSE：{base['rmse']:.9f}→{compact['rmse']:.9f}→{work['rmse']:.9f}；相对36分别降低{100*(1-compact['rmse']/base['rmse']):.2f}%/{100*(1-work['rmse']/base['rmse']):.2f}%。",
        f"热/0.5/14MeV RMSE：旧36 {base['per_energy_rmse']}；42 {compact['per_energy_rmse']}；48 {work['per_energy_rmse']}。三能量整体误差均改善，不代表每个Z点均改善。",
        f"Z52参考 {work['z52_reference']}；旧36 {base['z52_predictions']}；42 {compact['z52_predictions']}；48 {work['z52_predictions']}。",
        f"Z52热到0.5MeV变化：参考+0.23995855，旧36 {base['z52_low_energy_delta']:.9f}，42 {compact['z52_low_energy_delta']:.9f}，48 {work['z52_low_energy_delta']:.9f}。没有给Z52加权或施加上升约束，是共享模型自然拟合结果。","",
        "42/48候选额外对现有总产额权重加下界：最低不能比旧36约-0.1757更差，并匹配三个训练能量总量。这是新增训练约束，仍然允许负值，不应称非负模型。",
        "求解时借助已有常数方向把约束平移成非负问题，再把平移吸收到已有权重；没有在导出公式外添加常数补丁。",
        f"48连续E/整数Z域最小值={work['min_yield']:.12g}，总量{work['total_min']:.12f}--{work['total_max']:.12f}。非负42对照RMSE={summaries['positive42']['rmse']:.9f}，最低值在2e-9容差内非负。","",
        "代价必须保留：没有声称奇偶效应全程单调消失。整体RMS累计回升：旧36=0，42约0.01896，48约0.05961；右峰Z51--59区域累计回升：旧36约0.06647，42约0.27051，48约0.20254。",
        f"48奇偶候选组RMS从{work['osc_rms0']:.9f}到14MeV的{work['osc_rms14']:.9f}，最终约为初始的{100*work['osc_rms14']/work['osc_rms0']:.2f}%，但中间有反弹。该分组不是唯一物理奇偶机制。",
        "选择48为下一轮拟合候选是事后精度/容量/局部走势折中；42是较小容量对照。先前36与所有失败/未选中方案完整保留，不把新版本说成所有指标均优。",
        "全部147个JENDL点用于训练及选择；没有独立中间目标真值、未评估选择偏差/噪声稳定性。更好点拟合不能证明更可靠迁移。","",
        "验证：11项数值测试；全部477模型重载、独立NumPy导出、自由设计矩阵秩、训练RMSE、解析连续E最小值、固定源摘要及4历史输入哈希核对；6个展示模型加密查询。图像审阅状态见validation.json。"]
    (REPORT/"REPORT.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    code=REPORT/"code";code.mkdir()
    for path in [Path(__file__),Path(__file__).with_name("expand_jendl_z_capacity.py"),Path(__file__).with_name("constrain_jendl_z_capacity.py"),
        Path(__file__).with_name("bounded_jendl_z_capacity.py"),prior.ROOT/"pipeline/src/interpretability/direct_grouped_refinement.py",
        prior.ROOT/"pipeline/tests/test_direct_grouped_refinement.py",prior.ROOT/"pipeline/tests/test_jendl_basis_release.py"]:shutil.copy2(path,code/path.name)
    print(json.dumps(dict(status="report_generated",models=len(paths),output=str(REPORT),working48=work["rmse"],compact42=compact["rmse"])),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selected-only',action='store_true',help='Recreate only the six retained candidates and six figures')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.selected_only and args.out is None:parser.error('--selected-only requires --out with a new directory')
    main(args.selected_only,args.out)
