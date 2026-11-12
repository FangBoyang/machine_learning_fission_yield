"""Source-only existing fold dictionaries, compact shallow/deep control."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
from interpretability.direct_grouped_selection import fit_source, source_predict
from interpretability.grouped_product_transfer import grid
from _scratch_source_diag_utils import protocol,case,finish
BASE=ROOT/'pipeline/output/interpretability/direct_grouped_selection_20261023_01'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
table=pd.read_csv(BASE/'source.csv').pivot(index='E',columns='Z',values='Yield').sort_index();z,e,y=table.columns.to_numpy(),table.index.to_numpy(),table.to_numpy()
anchors=np.array(read(BASE/'protocol.json')['target_anchors']);rows=[]
protocol('depth',dict(families=['mlp4','mlp4x4'],aware=[False,True],budget=400,starts='normal(0,.65), seed21 and53',parameter_bounds=[-8,8],output='constant plus two network outputs',loss='Original fit_source direct-yield objective; sparse-source replay unitweight and gain1e-5 for aware'))
for fold in ['full']+[f'holdout{i}' for i in range(1,8)]:
    keep=np.ones(len(e),bool)
    if fold!='full':keep[int(fold[7:])]=False
    atoms=read(BASE/'source'/fold/'z12.json')['atoms']
    for family in ['mlp4','mlp4x4']:
     for aware in [False,True]:
      start=time.perf_counter()
      spec,info=fit_source(atoms,z,e[keep],y[keep],family,anchors,aware,budget=400)
      row={k:info[k] for k in ['source_rmse','sparse_source_rmse','amplification','success','nfev','fitted_constants','e_shape_constants']}
      row.update(fold=fold,family=family,aware=aware,seconds=time.perf_counter()-start,starts=info['starts'])
      if fold!='full':row['held_rmse']=float(np.sqrt(np.mean((source_predict(spec,grid(e[~keep],z))-y[~keep].ravel())**2)))
      case('depth',fold,f'{family}_a{int(aware)}',spec,dict(info=info,**row),e[keep],None if fold=='full' else e[~keep][0])
      rows.append(row);print(json.dumps(row),flush=True)
summaries=[]
for family in ['mlp4','mlp4x4']:
 for aware in [False,True]:
    rr=[r for r in rows if r['family']==family and r['aware']==aware]
    summary=dict(summary=True,family=family,aware=aware,full=rr[0],cv=float(np.sqrt(np.mean([r['held_rmse']**2 for r in rr[1:]]))),held=[r['held_rmse'] for r in rr[1:]],converged=sum(r['success'] for r in rr));summaries.append(summary);print(json.dumps(summary),flush=True)
finish('depth',rows,summaries,__file__)
