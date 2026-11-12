"""Figures and explicit extension-gate assessment for thermal charge models."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from interpretability.thermal_charge import d3
from interpretability.charge_pilot import sha256


def run(args):
    run=ROOT/'pipeline/output/interpretability'/args.run_id
    out=run/'analysis';out.mkdir(exist_ok=False)
    metrics=pd.read_csv(run/'metrics.csv')
    target=pd.read_csv(run/'target.csv')
    source=pd.read_csv(run/'source.csv')
    pred=pd.read_csv(run/'predictions.csv')
    global_scores=pd.read_csv(run/'symbolic/global_scores.csv')
    local=pd.read_csv(run/'symbolic_local_refined/scores.csv')
    reference=target.Yield.to_numpy();z=target.Z.to_numpy()
    colors=dict(cold='#3974af',source='#777777',warm='#cd4936')
    labels=dict(cold='Cold start',source='GEF pretrained',warm='Warm + JENDL')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.facecolor':'white'})
    def finish(fig,name):
        fig.savefig(out/f'{name}.png',dpi=180,bbox_inches='tight')
        fig.savefig(out/f'{name}.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for ax,(grid,lo,hi,title) in zip([axes[0,0],axes[0,1],axes[0,2],axes[1,0]],
        [(48,28,64,'One edge, 53 parameters'),(48,32,43,'Light-fragment charge region'),
         (48,49,60,'Heavy-fragment charge region'),(12,28,64,'Resolution control: 17 parameters')]):
        ax.plot(z,reference,'k.-',lw=1,ms=5,label='JENDL')
        val=target.split.eq('validation')
        ax.scatter(z[val],reference[val],facecolors='white',edgecolors='k',s=65,zorder=5,label='Validation charges')
        for arm in ['cold','source','warm']:
            f=pred[(pred.grid==grid)&(pred.arm==arm)].pivot(index='seed',columns='Z',values='prediction')
            ax.plot(f.columns,f.mean(),color=colors[arm],lw=1.6,label=labels[arm])
            ax.fill_between(f.columns,f.min(),f.max(),color=colors[arm],alpha=.17)
        ax.set(xlim=(lo,hi),xlabel='Charge Z',ylabel='Yield (restored units)',title=title)
        ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8,loc='upper right')
    ax=axes[1,1];dz=np.arange(32,58)+1.5
    ax.plot(dz,d3(reference),'k.-',label='JENDL')
    for arm in ['cold','source','warm']:
        ys=pred[(pred.grid==48)&(pred.arm==arm)].pivot(index='seed',columns='Z',values='prediction').to_numpy()
        ds=np.array([d3(y) for y in ys])
        ax.plot(dz,ds.mean(axis=0),color=colors[arm],label=labels[arm])
        ax.fill_between(dz,ds.min(axis=0),ds.max(axis=0),color=colors[arm],alpha=.17)
    ax.set(xlabel='D3 window center',ylabel='Alternating third difference',title='Local staggering diagnostic')
    ax.axhline(0,color='k',lw=.5);ax.grid(alpha=.15)
    ax=axes[1,2]
    for arm in ['cold','warm']:
        h=pd.read_csv(run/f'grid48/seed1/{arm}_history.csv')
        for key,ls in [('train_rmse','--'),('validation_rmse','-')]:
            ax.plot(h.step,h[key],ls,color=colors[arm],label=f'{labels[arm]} {key.split("_")[0]}',lw=1.2)
    ax.set(xlabel='Target optimizer step',ylabel='RMSE (restored units)',title='Seed 1: fitting vs validation',xscale='symlog',yscale='log')
    ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.suptitle('Thermal neutron charge yields | 41 train + 8 validation | bands: 3-seed range',fontsize=14)
    finish(fig,'thermal_cold_warm')

    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for col,(lo,hi) in enumerate([(32,43),(49,60)]):
        p=run/f'symbolic_local_refined/seed1/warm/Z{lo}_{hi}'
        c=pd.read_csv(p/'continuous.csv');i=pd.read_csv(p/'intervention.csv')
        s=local[(local.seed==1)&(local.arm=='warm')&(local.region==f'Z{lo}_{hi}')].iloc[0]
        ax=axes[0,col]
        ax.plot(c.Z,c.native,color=colors['warm'],label='Native KAN')
        ax.plot(c.Z,c.formula,'--',color='#6b4a9e',label='Local edge formula')
        ax.scatter(i.Z,i.reference,color='k',s=20,label='JENDL',zorder=4)
        ax.set(xlabel='Charge Z',ylabel='Yield (restored units)',title=f'Z={lo}..{hi}: period {s.period:.3f}, edge NRMSE {100*s.edge_nrmse:.2f}%')
        ax.legend(fontsize=9);ax.grid(alpha=.15)
        ax=axes[1,col]
        ax.plot(i.Z,i.native,'o-',color=colors['warm'],label='Native KAN')
        ax.plot(i.Z,i.without_component,'o-',color='#2d9187',label='Native edge minus fitted harmonic')
        ax.scatter(i.Z,i.reference,color='k',s=18,label='JENDL',zorder=4)
        ax.set(xlabel='Integer charge Z',ylabel='Yield (restored units)',title='Component removal keeps the original fit residual')
        ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.suptitle('Local parity candidates from the learned edge | warm start, fixed seed 1',fontsize=14)
    finish(fig,'thermal_local_parity')

    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,arm in zip(axes,['cold','warm']):
        p=pd.read_csv(run/'symbolic/integer_predictions.csv')
        p=p[(p.seed==1)&(p.arm==arm)]
        ax.plot(p.Z,p.native,'o-',color=colors[arm],label='Native KAN')
        ax.plot(p.Z,p.symbolic,'--',color='#6b4a9e',label='Global formula candidate')
        ax.scatter(z,reference,color='k',s=14,label='JENDL',zorder=3)
        row=global_scores[(global_scores.seed==1)&(global_scores.arm==arm)].iloc[0]
        ax.set(xlim=(28,64),xlabel='Charge Z',ylabel='Yield (restored units)',
            title=f'{labels[arm]}: global NRMSE {100*row.global_nrmse:.1f}% - gate failed')
        ax.legend(fontsize=8);ax.grid(alpha=.15)
    finish(fig,'thermal_global_formula_candidates')

    gate=[]
    for seed in [1,2,3]:
        for arm in ['cold','warm']:
            m=metrics[(metrics.grid==48)&(metrics.seed==seed)&(metrics.arm==arm)].iloc[0]
            s=global_scores[(global_scores.seed==seed)&(global_scores.arm==arm)].iloc[0]
            entry=dict(seed=seed,arm=arm,validation_pass=bool(m.validation_nrmse<=.10),
                data_staggering_pass=bool(m.d3_relative_rmse<=.20),global_formula_pass=bool(s.accepted))
            entry['all_pass']=entry['validation_pass'] and entry['data_staggering_pass'] and entry['global_formula_pass']
            gate.append(entry)
    gate=pd.DataFrame(gate);gate.to_csv(out/'AZ_extension_gate.csv',index=False)
    metrics.groupby(['grid','arm'])[['train_rmse','validation_rmse','all_nrmse','d3_relative_rmse']].agg(['mean','std']).to_csv(out/'model_summary.csv')
    local.groupby(['arm','region'])[['period','edge_nrmse','yield_nrmse','d3_relative_fidelity','candidate','regional_yield_formula_pass']].agg(['mean','std']).to_csv(out/'local_summary.csv')
    result=dict(status='complete',figures=[p.name for p in out.glob('*.png')],
        AZ_extension_ready=bool(gate.groupby('arm').all_pass.sum().max()>=2),
        AZ_extension_executed=False,
        reason='Warm charge predictions improve, but global symbolic fidelity and reference D3 gates fail',
        network_points=49,target_training_points=41,target_validation_points=8,
        units='Restored upstream yield units, no normalization',
        source_hashes={str(p.relative_to(run)):sha256(p) for p in [run/'metrics.csv',run/'symbolic/global_scores.csv',run/'symbolic_local_refined/scores.csv']})
    (out/'manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);args=p.parse_args()
    if Path(args.run_id).name!=args.run_id or any(c in args.run_id for c in '/\\:'):raise ValueError('Invalid run ID')
    torch.set_num_threads(1);run(args)
