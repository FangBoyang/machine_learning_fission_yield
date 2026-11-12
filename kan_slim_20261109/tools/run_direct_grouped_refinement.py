"""2026-10-25 continuation: source-only comparison followed by fixed diagnostics."""
from pathlib import Path
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]: os.environ[key]="1"
import sys, json, hashlib, argparse, shutil, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
from interpretability import direct_grouped_refinement as m
from interpretability.grouped_product_transfer import grid
from interpretability.frozen_product_transfer import digest

BASE=ROOT/"pipeline/output/interpretability"
PREVIOUS=BASE/"direct_grouped_selection_20261023_01"
OUT=BASE/"direct_grouped_refinement_20261025_01"
FOLDS=["full"]+[f"holdout{i}" for i in range(1,8)]
PAIRS=[("linear_exp","linear_exp"),("linear_tanh","linear_exp"),("quadratic","linear_exp")]
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def emit(v):print(json.dumps(v,ensure_ascii=True),flush=True)
def data():
    f=pd.read_csv(PREVIOUS/"source.csv",float_precision="round_trip").pivot(index="E",columns="Z",values="Yield").sort_index()
    return f.columns.to_numpy(),f.index.to_numpy(),f.to_numpy()
def keep_for(fold,e):
    k=np.ones(len(e),dtype=bool)
    if fold!="full":k[int(fold[7:])]=False
    return k
def initialize():
    OUT.mkdir(exist_ok=False)
    tracked=list(PREVIOUS.rglob("model.json"))+[PREVIOUS/"report/REPORT.txt",PREVIOUS/"selection.json"]
    write(OUT/"protocol.json",dict(date="2026-10-25",source_families=PAIRS,source_aware=[False,True],
        source_gates=dict(rmse=.15,cv=.30,gain=3.),folds=FOLDS,
        source_selection="Minimize worst source gate ratio; within 5% prefer fewer stored constants. Include previous recommended shared basis. Freeze before this run's target fitting.",
        reuse_z="Each fold reuses only its own independently discovered z12 dictionary from prior run. No held labels enter its source shapes. CV is reused for model selection, not unbiased external validation.",
        target_banks=[dict(mode=mode,ranks=r) for mode,rs in [("retained",[(4,4)]),("pod",[(4,4),(5,3),(6,2)]),("pod_constant",[(4,4),(5,3),(6,2)])] for r in rs],
        target_smooth=1e-6,target_positivity=[False,True],
        positivity="Optional linear constraints on existing total-yield weights; adaptive numerical energy-minimum search at integer Z23:71. No clipping, normalization, hard parity cutoff or monotonic condition.",
        constant_bank="Retain the already existing constant Z atom in the compressed rest subspace, replacing a POD direction; no new dictionary atom.",
        historical_target_results_known=True,new_target_labels_for_source=0,target_test_set=False,
        tracked_sha256={str(p.relative_to(ROOT)):sha(p) for p in tracked}))
    shutil.copy2(PREVIOUS/"source.csv",OUT/"source.csv")
def sources():
    z,e,y=data();anchors=read(PREVIOUS/"protocol.json")["target_anchors"]
    for fold in FOLDS:
        k=keep_for(fold,e);atoms=read(PREVIOUS/"source"/fold/"z12.json")["atoms"]
        for pair in PAIRS:
            for aware in [False,True]:
                name="__".join(pair)+f"_a{int(aware)}";dest=OUT/"source"/fold/name
                if (dest/"fit_info.json").exists():continue
                start=time.perf_counter();spec,info=m.fit_source(atoms,z,e[k],y[k],pair,anchors,aware)
                info.update(candidate=name,fold=fold,seconds=time.perf_counter()-start)
                if fold!="full":info["held_rmse"]=float(np.sqrt(np.mean((m.source_predict(spec,grid(e[~k],z))-y[~k].ravel())**2)))
                write(dest/"model.json",spec);write(dest/"fit_info.json",info)
                emit({key:info.get(key) for key in ["candidate","fold","source_rmse","held_rmse","amplification","success","seconds"]})
def select():
    rows=[]
    for path in sorted((OUT/"source/full").glob("*/fit_info.json")):
        full=read(path);name=full["candidate"]
        folds=[read(OUT/"source"/f/name/"fit_info.json") for f in FOLDS[1:]]
        row={k:full[k] for k in ["candidate","source_rmse","amplification","fitted_constants","invisible"]}
        row.update(cv_rmse=float(np.sqrt(np.mean([f["held_rmse"]**2 for f in folds]))),converged=bool(full["success"] and all(f["success"] for f in folds)))
        rows.append(row)
    old=pd.read_csv(PREVIOUS/"source_summary.csv").set_index("candidate").loc["z12_linear_exp_a1"]
    rows.append(dict(candidate="previous_shared",source_rmse=float(old.source_rmse),cv_rmse=float(old.cv_rmse),amplification=float(old.amplification),fitted_constants=int(old.fitted_constants),invisible=0,converged=True))
    for r in rows:
        r["gate_ratio"]=max(r["source_rmse"]/.15,r["cv_rmse"]/.30,r["amplification"]/3.)
        r["qualified"]=bool(r["gate_ratio"]<=1 and r["converged"] and r["invisible"]==0)
    valid=[r for r in rows if r["converged"] and r["invisible"]==0]
    best=min(r["gate_ratio"] for r in valid)
    chosen=min((r for r in valid if r["gate_ratio"]<=best*1.05),key=lambda r:(r["fitted_constants"],r["gate_ratio"]))
    representatives=list(dict.fromkeys([chosen["candidate"],"previous_shared",min(valid,key=lambda r:r["cv_rmse"])["candidate"]]))
    write(OUT/"selection.json",dict(selected=chosen,representatives=representatives,qualified_count=sum(r["qualified"] for r in rows),frozen_before_target=True))
    pd.DataFrame(rows).to_csv(OUT/"source_summary.csv",index=False);emit(dict(event="source_selection",selected=chosen,representatives=representatives))
def metrics(fit,ze,y,z):
    de=np.linspace(0,14,561);points=grid(de,z);values=m.target_predict(fit,points).reshape(-1,len(z))
    osc=m.target_components(fit,points)[1].reshape(values.shape);rms=np.sqrt(np.mean(osc**2,axis=1))
    return dict(rmse=float(np.sqrt(np.mean((m.target_predict(fit,ze)-y)**2))),
        total_min=float(values.sum(1).min()),total_max=float(values.sum(1).max()),min_yield=float(values.min()),
        max_negative_mass=float(np.maximum(-values,0).sum(1).max()),osc_rms0=float(rms[0]),osc_rms14=float(rms[-1]),
        osc_positive_variation=float(np.maximum(np.diff(rms),0).sum()),
        **{f"rmse_{i}":float(np.sqrt(np.mean((m.target_predict(fit,ze[ze[:,1]==en])-y[ze[:,1]==en])**2))) for i,en in enumerate(np.unique(ze[:,1]))})
def transfer():
    selection=read(OUT/"selection.json");selection_sha=sha(OUT/"selection.json");protocol=read(OUT/"protocol.json")
    t=pd.read_csv(PREVIOUS/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze,y=t[["Z","E"]].to_numpy(),t.Yield.to_numpy();z,e,sy=data();rows=[]
    shutil.copy2(PREVIOUS/"target.csv",OUT/"target.csv")
    for name in selection["representatives"]:
        spec=m.adapt_source(read(PREVIOUS/"source/full/z12_linear_exp_a1/model.json")) if name=="previous_shared" else read(OUT/"source/full"/name/"model.json")
        for bank in protocol["target_banks"]:
            banks=m.make_banks(spec,z,e,sy,bank["ranks"],bank["mode"])
            for positive in protocol["target_positivity"]:
                label=f"{bank['mode']}_{bank['ranks'][0]}_{bank['ranks'][1]}_p{int(positive)}";dest=OUT/"target"/name/label
                if (dest/"fit_info.json").exists():rows.append(read(dest/"fit_info.json"));continue
                fit,info=m.fit_target(spec,banks,ze,y,grid(np.linspace(0,14,29),z),protocol["target_smooth"],positive)
                info.update(metrics(fit,ze,y,z));info.update(candidate=name,bank=label,path=str(dest.relative_to(OUT)),selection_sha256=selection_sha)
                write(dest/"model.json",fit);write(dest/"fit_info.json",info);rows.append(info)
                emit({k:info[k] for k in ["candidate","bank","success","rmse","total_min","total_max","min_yield","osc_positive_variation"]})
    assert sha(OUT/"selection.json")==selection_sha
    pd.DataFrame(rows).to_csv(OUT/"target_summary.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["init","source","select","transfer"]);args=p.parse_args()
    {"init":initialize,"source":sources,"select":select,"transfer":transfer}[args.phase]()
