"""Read-only source-only diagnosis: separate energy banks per Z group."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name] = '1'
from pathlib import Path
import sys, json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from interpretability.direct_grouped_selection import groups, energy
from interpretability.product_symbolic import matrix
from interpretability.separable_exploration import condition_columns
from _scratch_source_diag_utils import protocol,case,finish
BASE=ROOT/'pipeline/output/interpretability/direct_grouped_selection_20261023_01'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
table=pd.read_csv(BASE/'source.csv').pivot(index='E',columns='Z',values='Yield').sort_index()
z,e,y=table.columns.to_numpy(),table.index.to_numpy(),table.to_numpy()
anchors=np.array(read(BASE/'protocol.json')['target_anchors'])
rows=[]
protocol('matched_exp',dict(separate=[False,True],aware=[False,True],lograte_bounds=[-4,5],starts=dict(shared=[[0],[3]],separate=[[0,0],[3,3],[0,3],[3,0]]),budget=200,loss='Joint linear source solve; sparse joint linear anchor source task, unitweight; gain1e-5 mean acrossgroups'))
for fold in ['full']+[f'holdout{i}' for i in range(1,8)]:
    keep=np.ones(len(e),bool)
    if fold!='full': keep[int(fold[7:])]=False
    et,yt=e[keep],y[keep]
    atoms=read(BASE/'source'/fold/'z12.json')['atoms']
    spec=read(BASE/'source'/fold/'z12_linear_exp_a1/model.json')
    ids=groups(spec)
    raw=matrix(atoms,(z-47)/24)
    transforms=[condition_columns(raw[:,ii]) for ii in ids]
    phis=[raw[:,ii]@tr for ii,tr in zip(ids,transforms)]
    sparse=np.array([0,1,len(et)-1]); query=np.array([i for i in range(len(et)) if i not in sparse])
    def design(ee,p,separate):
        return np.hstack([np.einsum('zi,ej->ezij',phi,energy('linear_exp',ee,p[k:k+1] if separate else p)).reshape(len(ee)*len(z),-1) for k,phi in enumerate(phis)])
    for separate in [False,True]:
      for aware in [False,True]:
        def calc(p,details=False):
            a=design(et,p,separate)
            coef=np.linalg.lstsq(a,yt.ravel(),rcond=1e-11)[0]
            pred=(a@coef).reshape(yt.shape)
            anchor_a=design(et[sparse],p,separate)
            sparse_coef=np.linalg.lstsq(anchor_a,yt[sparse].ravel(),rcond=1e-11)[0]
            sparse_pred=(design(et[query],p,separate)@sparse_coef).reshape(len(query),len(z))
            maps=[energy('linear_exp',np.linspace(0,14,57),p[k:k+1] if separate else p)@np.linalg.pinv(energy('linear_exp',anchors,p[k:k+1] if separate else p)) for k in range(2)]
            residual=[((pred-yt)/(20*np.sqrt(yt.size))).ravel()]
            if aware:
                residual += [((sparse_pred-yt[query])/(20*np.sqrt(yt[query].size))).ravel(),np.sqrt(1e-5/(maps[0].size*2))*np.concatenate([m.ravel() for m in maps])]
            return (coef,pred,sparse_pred,maps) if details else np.concatenate(residual)
        starts=[[0],[3]] if not separate else [[0,0],[3,3],[0,3],[3,0]]
        results=[least_squares(calc,np.array(p,dtype=float),bounds=(-4,5),max_nfev=200,ftol=1e-9,xtol=1e-9,gtol=1e-10) for p in starts]
        fit=min(results,key=lambda r:r.cost)
        coef,pred,sparse_pred,maps=calc(fit.x,True)
        row=dict(fold=fold,separate=separate,aware=aware,k=(np.exp(fit.x)/14).tolist(),rmse=float(np.sqrt(np.mean((pred-yt)**2))),sparse_rmse=float(np.sqrt(np.mean((sparse_pred-yt[query])**2))),gain=[float(np.linalg.norm(m,axis=1).max()) for m in maps],success=bool(fit.success),nfev=fit.nfev)
        if fold!='full': row['held_rmse']=float(np.sqrt(np.mean((design(e[~keep],fit.x,separate)@coef-y[~keep].ravel())**2)))
        else: row['per_energy_rmse']=np.sqrt(np.mean((pred-yt)**2,axis=1)).tolist()
        row['starts']=[dict(initial=p,result=r.x.tolist(),success=bool(r.success),nfev=r.nfev,optimality=float(r.optimality),objective=float(2*r.cost)) for p,r in zip(starts,results)]
        rawcoef=np.zeros((raw.shape[1],3));offset=0
        for ii,tr,phi in zip(ids,transforms,phis):
            rawcoef[ii]=tr@coef[offset:offset+phi.shape[1]*3].reshape(-1,3);offset+=phi.shape[1]*3
        save_spec=dict(output='identity',z=atoms,z_coeff=rawcoef.tolist(),oscillatory_terms=spec['oscillatory_terms'],energy_family='linear_exp',energy_parameters=fit.x.tolist(),separate=separate,transfer_aware=aware)
        case('matched_exp',fold,f'separate{int(separate)}_a{int(aware)}',save_spec,row,et,None if fold=='full' else e[~keep][0])
        rows.append(row);print(json.dumps(row),flush=True)
summaries=[]
for separate in [False,True]:
 for aware in [False,True]:
    selected=[r for r in rows if r['separate']==separate and r['aware']==aware]
    summary=dict(summary=True,separate=separate,aware=aware,full=selected[0],cv=float(np.sqrt(np.mean([r['held_rmse']**2 for r in selected[1:]]))),held=[r['held_rmse'] for r in selected[1:]]);summaries.append(summary);print(json.dumps(summary),flush=True)
finish('matched_exp',rows,summaries,__file__)
