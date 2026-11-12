"""Exact output-coordinate decomposition of a pair of charge-yield formulas.

The local fluctuation term is a defined filter residual, not automatically a
discovered odd-even law. This avoids matching arbitrary hidden-node gauges.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def smooth_charge(values):
    values=np.asarray(values,float)
    if values.ndim!=1 or len(values)<3:raise ValueError('Need one complete charge curve')
    padded=np.pad(values,(1,1),mode='edge')
    return (padded[:-2]+2*padded[1:-1]+padded[2:])/4


def decompose(frame,scratch,gef):
    s,g=np.asarray(scratch,float),np.asarray(gef,float)
    if len(s)!=len(frame) or len(g)!=len(frame) or not np.isfinite([s,g]).all():
        raise ValueError('Invalid comparison arrays')
    if np.any(s<0) or np.any(g<0):raise ValueError('Charge yields must be nonnegative')
    out=frame[['Z','E','split','Yield']].reset_index(drop=True).copy()
    out['scratch']=s;out['gef']=g
    for col in ['normalization','smooth_shape','local_fluctuation']:out[col]=0.
    for energy,group in out.groupby('E'):
        order=group.sort_values('Z').index.to_numpy()
        z=out.loc[order,'Z'].to_numpy()
        if not np.all(np.diff(z)==1):raise ValueError('Decomposition needs consecutive integer Z')
        ys,yg=s[order],g[order];ns,ng=ys.sum(),yg.sum()
        if min(ns,ng)<=0:raise ValueError('Empty predicted charge distribution')
        ps,pg=ys/ns,yg/ng;delta_p=pg-ps
        mean_n=(ng+ns)/2
        out.loc[order,'normalization']=(ng-ns)*(pg+ps)/2
        out.loc[order,'smooth_shape']=mean_n*smooth_charge(delta_p)
        out.loc[order,'local_fluctuation']=mean_n*(delta_p-smooth_charge(delta_p))
    out['delta']=out.gef-out.scratch
    np.testing.assert_allclose(out[['normalization','smooth_shape','local_fluctuation']].sum(axis=1),out.delta,atol=1e-12,rtol=1e-12)
    return out


def score_components(table):
    rows=[]
    for energy in [None]+sorted(table.E.unique().tolist()):
        energy_mask=np.ones(len(table),bool) if energy is None else table.E.eq(energy).to_numpy()
        for split in ['train','validation','all']:
            mask=energy_mask & (np.ones(len(table),bool) if split=='all' else table.split.eq(split).to_numpy())
            if not mask.any():continue
            selected=table.loc[mask];error=selected.scratch-selected.Yield;delta=selected.delta
            actual_gain=float(np.mean(error**2-(selected.gef-selected.Yield)**2))
            gains=[]
            for component in ['normalization','smooth_shape','local_fluctuation']:
                c=selected[component]
                gain=float(np.mean(-2*error*c-c*delta))
                gains.append(gain)
                rows.append(dict(E='all' if energy is None else energy,split=split,n=len(selected),
                                 component=component,component_rms=float(np.sqrt(np.mean(c*c))),
                                 mse_gain= gain,total_mse_gain=actual_gain))
            np.testing.assert_allclose(sum(gains),actual_gain,atol=1e-12,rtol=1e-12)
    return pd.DataFrame(rows)
