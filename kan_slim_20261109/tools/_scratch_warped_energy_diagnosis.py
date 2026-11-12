"""Source-only, existing fold dictionaries; no persisted fitted models."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from interpretability.product_symbolic import matrix
from interpretability.separable_exploration import condition_columns
from _scratch_source_diag_utils import protocol,case,finish
BASE=ROOT/'pipeline/output/interpretability/direct_grouped_selection_20261023_01'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
table=pd.read_csv(BASE/'source.csv').pivot(index='E',columns='Z',values='Yield').sort_index();z,e,y=table.columns.to_numpy(),table.index.to_numpy(),table.to_numpy()
anchors=np.array(read(BASE/'protocol.json')['target_anchors'])
def energy(family,e,p):
    u=np.asarray(e)/14;one=np.ones_like(u)
    if family=='poly_exp':return np.column_stack([one,u+p[1]*u*(1-u),np.exp(-np.exp(p[0])*u)])
    if family=='stretch_exp':return np.column_stack([one,u,np.exp(-np.exp(p[0])*u**np.exp(p[1]))])
    if family=='power_exp':return np.column_stack([one,u**np.exp(p[1]),np.exp(-np.exp(p[0])*u)])
    if family=='hill':return np.column_stack([one,u,1/(1+np.exp(p[0])*u**np.exp(p[1]))])
rows=[]
protocol('warp',dict(families=['poly_exp','stretch_exp','power_exp','hill'],aware=[False,True],bounds=dict(lograte=[-4,5],logpower=np.log([.3,3]).tolist(),poly_q=[-3,3]),starts=dict(poly_exp=[[0,0],[3,0],[2,1],[2,-1]],other=[[0,0],[3,0],[2,float(np.log(2))],[2,float(np.log(.5))]]),budget=300,loss='Direct-yield MSE plus sparse source replay unitweight and gain1e-5 when aware'))
for fold in ['full']+[f'holdout{i}' for i in range(1,8)]:
    keep=np.ones(len(e),bool)
    if fold!='full':keep[int(fold[7:])]=False
    et,yt=e[keep],y[keep];atoms=read(BASE/'source'/fold/'z12.json')['atoms']
    raw=matrix(atoms,(z-47)/24);transform=condition_columns(raw);phi=raw@transform;ce=np.linalg.lstsq(phi,yt.T,rcond=1e-11)[0]
    sparse=np.array([0,1,len(et)-1]);query=np.array([i for i in range(len(et)) if i not in sparse])
    for family in ['poly_exp','stretch_exp','power_exp','hill']:
     for aware in [False,True]:
      def calc(p,details=False):
        g=energy(family,et,p);c=np.linalg.lstsq(g,ce.T,rcond=1e-11)[0].T;pred=g@c.T@phi.T
        sparsepred=energy(family,et[query],p)@np.linalg.pinv(g[sparse],rcond=1e-11)@yt[sparse]
        mapping=energy(family,np.linspace(0,14,57),p)@np.linalg.pinv(energy(family,anchors,p),rcond=1e-11)
        residual=[((pred-yt)/(20*np.sqrt(yt.size))).ravel()]
        if aware:residual += [((sparsepred-yt[query])/(20*np.sqrt(yt[query].size))).ravel(),np.sqrt(1e-5/mapping.size)*mapping.ravel()]
        return (c,pred,mapping,sparsepred) if details else np.concatenate(residual)
      bounds=([-4,-3],[5,3]) if family=='poly_exp' else ([-4,np.log(.3)],[5,np.log(3)])
      initials=[[0,0],[3,0],[2,1],[2,-1]] if family=='poly_exp' else [[0,0],[3,0],[2,np.log(2)],[2,np.log(.5)]]
      results=[least_squares(calc,np.array(p,dtype=float),bounds=bounds,max_nfev=300,ftol=1e-10,xtol=1e-10,gtol=1e-10) for p in initials]
      fit=min(results,key=lambda r:r.cost);c,pred,mapping,sparsepred=calc(fit.x,True)
      row=dict(fold=fold,family=family,aware=aware,p=fit.x.tolist(),rmse=float(np.sqrt(np.mean((pred-yt)**2))),gain=float(np.linalg.norm(mapping,axis=1).max()),sparse_rmse=float(np.sqrt(np.mean((sparsepred-yt[query])**2))),success=bool(fit.success))
      if fold!='full':row['held_rmse']=float(np.sqrt(np.mean((energy(family,e[~keep],fit.x)@c.T@phi.T-y[~keep])**2)))
      else:row['per_energy_rmse']=np.sqrt(np.mean((pred-yt)**2,axis=1)).tolist()
      row['starts']=[dict(initial=p,result=r.x.tolist(),success=bool(r.success),nfev=r.nfev,optimality=float(r.optimality),objective=float(2*r.cost)) for p,r in zip(initials,results)]
      spec=dict(output='identity',z=atoms,z_coeff=(transform@c).tolist(),energy_family=family,energy_parameters=fit.x.tolist(),transfer_aware=aware)
      case('warp',fold,f'{family}_a{int(aware)}',spec,row,et,None if fold=='full' else e[~keep][0])
      rows.append(row);print(json.dumps(row),flush=True)
summaries=[]
for family in ['poly_exp','stretch_exp','power_exp','hill']:
 for aware in [False,True]:
    rr=[r for r in rows if r['family']==family and r['aware']==aware]
    summary=dict(summary=True,family=family,aware=aware,full=rr[0],cv=float(np.sqrt(np.mean([r['held_rmse']**2 for r in rr[1:]]))),held=[r['held_rmse'] for r in rr[1:]]);summaries.append(summary);print(json.dumps(summary),flush=True)
finish('warp',rows,summaries,__file__)
