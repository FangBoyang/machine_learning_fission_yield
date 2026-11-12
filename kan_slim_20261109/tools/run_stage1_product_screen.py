"""Only stage 1: source learning, analytic screening, full replacement gates."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
sys.path.insert(0, str(ROOT/"pipeline/src"))
import numpy as np
import pandas as pd
import torch
from interpretability.product_symbolic import (
    ProductSource, SymbolicProduct, fit_source, search_dictionary, calibrate,
    checks, numpy_predict, write_formula, tensor, matrix)

OUT = ROOT/"pipeline/output/interpretability/stage1_product_screen_20261020_01"
DATA = ROOT/"pipeline/output/interpretability/two_input_compositional_20261020_01/source.csv"


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def emit(event, data):
    print(event+" "+json.dumps(data, ensure_ascii=False), flush=True)


def grid(energies):
    e, z = np.meshgrid(energies, np.arange(23, 72), indexing="ij")
    return np.column_stack([z.ravel(), e.ravel()])


def predict(m, x):
    with torch.no_grad():
        return m(tensor(x)).numpy()


def initialize():
    OUT.mkdir(exist_ok=False)
    shutil.copy2(DATA, OUT/"source.csv")
    write(OUT/"protocol.json", dict(stage="source_only", target_labels_accessed=0,
        source_rows=441, inputs=["Z", "E"], rank=4,
        architecture="Y=(sum_r f_r((Z-47)/24)*g_r((E-7)/7))^2; numerical natural cubic edges",
        architecture_prior="rank four, factorized multiplication nodes, generic square positivity; no fixed peaks, symmetry, frequency, damping or cutoff",
        scope="a first small product-KAN pilot, not unrestricted MultKAN graph discovery; shifted/composed two-variable graphs remain a later alternative",
        training="SVD sqrt-y initialization, then full-data GEF point/root loss and SVD gauge fixing",
        symbolic_search="bounded block grammar; forward multi-output variable projection, choose gain per added constant, record all candidates; jointly calibrate whole symbolic graph on source queries",
        candidate_families=["constant","powers 1..5","Gaussian","positive rational","tanh",
            "exponential","free-frequency sin/cos","Gaussian times linear",
            "Gaussian times sin/cos","rational times sin/cos"],
        division="literal quotient with positive 1+u^2 or exp(logwidth) denominator; no protected division",
        numerical_fit_gate_rmse=.10, symbolic_fit_gate_rmse=.15,
        replacement_gates=dict(global_nrmse=.05, every_energy_slice_nrmse=.05,
            fixed_z=[38,40,46,50,54,56], fixed_z_curve_nrmse=.05, d3_relative_error=.10),
        max_terms=dict(z=12,e=7), compact_constant_budget=200,
        distillation_fit_energy="0:0.2:14", selection_energy="0.1:0.2:13.9",
        final_fidelity_energy="0.05:0.1:13.95, not used in fitting",
        selection="smallest recorded formula satisfying all selection gates and source-fit gates; final grid checked after selection",
        physical_validation="none; teacher-query fidelity is not independent physical validation",
        source_energy_holdout="4 and 10 MeV refits reported only as historically reused diagnostics",
        parity="no parity input, period constraint or parity optimization loss; D3 only an acceptance diagnostic",
        source_hash=hashlib.sha256(DATA.read_bytes()).hexdigest(),
        prior_experiments_unchanged=True))
    (OUT/"code").mkdir()
    for p in [Path(__file__), ROOT/"pipeline/src/interpretability/product_symbolic.py"]:
        shutil.copy2(p, OUT/"code"/p.name)


def load_data():
    d = pd.read_csv(OUT/"source.csv")
    p = d.pivot(index="E", columns="Z", values="Yield")
    return d, p.columns.values, p.index.values, p.values


def source():
    d, z, e, y = load_data()
    start = time.perf_counter()
    m = ProductSource(z, e, y, rank=4)
    result = fit_source(m, d[["Z","E"]].values, d.Yield.values)
    write(OUT/"source_model.json", m.export())
    write(OUT/"source_metrics.json", result)
    emit("SOURCE", result)
    keep = ~(np.isclose(e, 4)|np.isclose(e,10))
    mh = ProductSource(z, e[keep], y[keep], rank=4)
    fit_source(mh, grid(e[keep]), y[keep].ravel())
    pred = predict(mh, grid(e[~keep]))
    baseline = np.stack([np.interp(e[~keep], e[keep], yy) for yy in y[keep].T],1)
    diagnostic = dict(held_energies=e[~keep].tolist(),
        model_rmse=float(np.sqrt(np.mean((pred-y[~keep].ravel())**2))),
        linear_rmse=float(np.sqrt(np.mean((baseline-y[~keep])**2))),
        interpretation="historically reused source diagnostic, not independent validation")
    write(OUT/"source_holdout_diagnostic.json", diagnostic)
    write(OUT/"source_holdout_model.json", mh.export())
    emit("SOURCE_DIAGNOSTIC", diagnostic)
    write(OUT/"status.json",dict(phase="source_complete", seconds=time.perf_counter()-start))


def source_model():
    return ProductSource.from_export(json.loads((OUT/"source_model.json").read_text()))


def search(axis):
    m = source_model()
    if axis == "z":
        x = np.linspace(-1, 1, 49)
        with torch.no_grad():
            y = m.z(tensor(x)).numpy()
        xs = ys = None
        max_terms, frequency = 12, 80.
    else:
        x = np.linspace(-1, 1, 141)
        xs = (x[:-1]+x[1:])/2
        with torch.no_grad():
            y = m.e(tensor(x)).numpy()
            ys = m.e(tensor(xs)).numpy()
        max_terms, frequency = 7, 18.
    snapshots, candidates = search_dictionary(x, y, max_terms=max_terms,
        max_frequency=frequency, axis=axis, selection_x=xs, selection_y=ys,
        progress=lambda r: emit("SEARCH",r))
    write(OUT/f"search_{axis}.json", dict(snapshots=snapshots,candidates=candidates))


def screen():
    m = source_model()
    zs = json.loads((OUT/"search_z.json").read_text())["snapshots"]
    es = json.loads((OUT/"search_e.json").read_text())["snapshots"]
    select_x = grid(np.arange(.1,14,.2))
    a = predict(m, select_x).reshape(-1,49)
    rows = []
    for iz, z in enumerate(zs):
        for ie, e in enumerate(es):
            s = SymbolicProduct(z,e,4)
            b = predict(s,select_x).reshape(-1,49)
            c = checks(a,b)
            n = sum(p.numel() for p in s.parameters())
            rows.append(dict(z_terms=iz+1,e_terms=ie+1,constants=n,**c))
    write(OUT/"unrefined_screen.json",rows)
    # A bounded three-candidate calibration screen, chosen before fitting:
    # progressively larger charge dictionaries with full available E search.
    picks = [(min(6,len(zs)),len(es)),(min(9,len(zs)),len(es)),(len(zs),len(es))]
    write(OUT/"calibration_candidates.json",[dict(z_terms=z,e_terms=e) for z,e in picks])
    for row in sorted(rows,key=lambda r:r["rmse"])[:5]:
        emit("UNREFINED",row)


def refine(index):
    m = source_model()
    pick = json.loads((OUT/"calibration_candidates.json").read_text())[index]
    zs = json.loads((OUT/"search_z.json").read_text())["snapshots"]
    es = json.loads((OUT/"search_e.json").read_text())["snapshots"]
    s = SymbolicProduct(zs[pick["z_terms"]-1],es[pick["e_terms"]-1],4)
    dest=OUT/f"candidate{index+1}"
    dest.mkdir(exist_ok=False)
    trace=calibrate(s,m,grid(np.arange(0,14.001,.2)),
        progress=lambda r:emit(f"CALIBRATE_{index+1}",r))
    write_formula(dest,s.export())
    write(dest/"history.json",trace)
    xx=grid(np.arange(.1,14,.2))
    result=checks(predict(m,xx).reshape(-1,49),predict(s,xx).reshape(-1,49))
    d,_,_,_=load_data()
    rmse=float(np.sqrt(np.mean((predict(s,d[["Z","E"]].values)-d.Yield.values)**2)))
    result.update(**pick,constants=sum(p.numel() for p in s.parameters()),
        source_fit_rmse=rmse, source_fit_pass=rmse<=.15)
    result["eligible"]=bool(result["accepted"] and rmse<=.15 and result["constants"]<=200)
    write(dest/"selection.json",result)
    emit(f"REFINED_{index+1}",result)


def main():
    parser=ArgumentParser()
    parser.add_argument("phase",choices=["init","source","search_z","search_e","screen","refine"])
    parser.add_argument("--index",type=int,default=0)
    a=parser.parse_args()
    torch.set_num_threads(1)
    if a.phase=="init":initialize()
    elif a.phase=="source":source()
    elif a.phase.startswith("search_"):search(a.phase[-1])
    elif a.phase=="screen":screen()
    elif a.phase=="refine":refine(a.index)


if __name__=="__main__":
    main()
