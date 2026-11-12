"""Re-evaluate all saved source-only diagnostics and write compact audit."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
from interpretability.product_symbolic import matrix
from interpretability.direct_grouped_selection import groups,energy
from _scratch_source_diag_utils import OUT,BASE,save,sha
def read(p):return json.loads(p.read_text(encoding='utf-8'))
table=pd.read_csv(BASE/'source.csv').pivot(index='E',columns='Z',values='Yield').sort_index();z,e,y=table.columns.to_numpy(),table.index.to_numpy(),table.to_numpy()
def custom_energy(family,ee,p):
    u=np.asarray(ee)/14;one=np.ones_like(u)
    if family=='poly_exp':return np.column_stack([one,u+p[1]*u*(1-u),np.exp(-np.exp(p[0])*u)])
    if family=='stretch_exp':return np.column_stack([one,u,np.exp(-np.exp(p[0])*u**np.exp(p[1]))])
    if family=='power_exp':return np.column_stack([one,u**np.exp(p[1]),np.exp(-np.exp(p[0])*u)])
    if family=='hill':return np.column_stack([one,u,1/(1+np.exp(p[0])*u**np.exp(p[1]))])
    return energy(family,ee,p)
records=[]
for path in OUT.glob('*/*/*/model.json'):
    spec=read(path);info=read(path.with_name('fit_info.json'));fold=read(path.with_name('fold.json'))
    keep=np.array([ee in fold['train_energies'] for ee in e]);raw=matrix(spec['z'],(z-47)/24);coef=np.array(spec['z_coeff']);p=np.array(spec['energy_parameters'])
    def predict(ee):
        if spec.get('separate',False):
            return sum(custom_energy('linear_exp',ee,p[k:k+1])@coef[ii].T@raw[:,ii].T for k,ii in enumerate(groups(spec)))
        return custom_energy(spec['energy_family'],ee,p)@coef.T@raw.T
    rmse=np.sqrt(np.mean((predict(e[keep])-y[keep])**2));expected=info.get('rmse',info.get('source_rmse'))
    error=abs(float(rmse)-expected)
    held_error=0 if keep.all() else abs(float(np.sqrt(np.mean((predict(e[~keep])-y[~keep])**2)))-info['held_rmse'])
    assert error<1e-8 and held_error<1e-8,(path,error,held_error)
    assert fold['source_csv_sha256']==sha(BASE/'source.csv')
    assert fold['z_dictionary_sha256']==sha(BASE/'source'/path.parent.parent.name/'z12.json')
    records.append(dict(model=str(path.relative_to(OUT)),source_metric_error=error,held_metric_error=held_error))
input_hashes=True
for p in OUT.glob('*/protocol.json'):
    assert all(sha(ROOT/path)==hashvalue for path,hashvalue in read(p)['input_sha256'].items())
save(OUT/'validation.json',dict(passed=True,models=len(records),max_source_metric_error=max(x['source_metric_error'] for x in records),max_held_metric_error=max(x['held_metric_error'] for x in records),historical_source_inputs_unchanged=True,source_only=True,target_labels_read=False,records=records))
original=read(BASE/'source/full/z12_linear_exp_a1/model.json');raw=matrix(original['z'],(z-47)/24);coef=np.linalg.lstsq(raw,y.T,rcond=1e-11)[0]
decomp={}
for name,ii in zip(['rest','oscillatory_candidate'],groups(original)):
    value=(raw[:,ii]@coef[ii]).T;u,s,vt=np.linalg.svd(value,full_matrices=False)
    decomp[name]=dict(rms_by_energy=np.sqrt(np.mean(value*value,axis=1)).tolist(),rank3_floor=float(np.sqrt(sum(s[3:]**2)/y.size)))
save(OUT/'source_capacity.json',dict(energies=e.tolist(),decomposition=decomp,caveat='Least-squares projections on the selected Z dictionary; oscillatory candidate grouping is not a unique physical odd-even decomposition.'))
shutil.copy2(ROOT/'tools/_scratch_source_diag_utils.py',OUT/'_scratch_source_diag_utils.py')
shutil.copy2(__file__,OUT/Path(__file__).name)
depth_log=OUT.parent/'source_diagnostics_depth.log'
if depth_log.exists():depth_log.rename(OUT/'depth.log')
text='''Additional source-only diagnostics, 2026-10-25

These are post-first-pass explorations, not an untouched model-selection test set.
All fits use the historical GEF source.csv and each held-energy fold's own independently
learned Z dictionary. No target yield file was opened. Source and dictionary hashes,
train energies, held energy, optimizer bounds/starts and start convergence are saved.
There are 128 saved source models: matched_exp 32, warp 64, depth 32.

Main conclusion: none of these added candidates establishes a stable source-CV improvement.
Separate group rates modestly improve source fit but not LOO. Stretched exponential
without source replay lowers CV to 0.2941 but its interpolation gain is 26.58.
Adding the existing sparse-source objective lowers gain but erases that benefit.
Polynomial and power slow warps and Hill decay also fail to improve stable LOO.

Compact-depth control retains exactly three E outputs [1,network_output_1,network_output_2].
mlp4 has 16 shape parameters; mlp4x4 has 36. Both use two seeded starts and a maximum
400 evaluations per start. All full-data selected fits report solver success; several
held-energy fits/start trials still reach budget, recorded honestly in fit_info.json.
The preliminary 200-evaluation scout was rerun from the same two starts at 400;
the persisted depth models are the 400-budget diagnostic, not a continuation.

Depth summary (source RMSE / seven-fold CV / max interpolation gain):
mlp4 ordinary:  0.143319 / 9.925038 / 11.263265
mlp4 aware:     0.184129 / 0.432419 / 2.553859
mlp4x4 ordinary:0.140993 / 4.157153 / 20.048258
mlp4x4 aware:   0.166181 / 0.910543 / 3.709646

The conditional source projection shows that the selected oscillatory Z group already
has GEF amplitude rebounds near 8 and 14 MeV. This is not a uniquely physical separation;
it explains why aggressively lowering source fit error need not enforce the desired
target energy evolution. No claim about intermediate target truth is made.

validation.json independently re-evaluates persisted raw-Z coefficients and every
reported full/held source RMSE. Historical source inputs remain unchanged.
'''
(OUT/'README.txt').write_text(text,encoding='utf-8')
print(json.dumps(dict(models=len(records),validated=True,output=str(OUT))))
