"""Inspect intermediate-energy predictions of saved paired charge KANs."""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import torch
from interpretability.charge_pilot import load_checkpoint,predict,sha256


def encoded(frame,transform):
    lo,hi=np.array(transform['lower']),np.array(transform['upper'])
    return torch.tensor(2*(frame[['Z','E']].to_numpy()-lo)/(hi-lo)-1,dtype=torch.float64)


def savefig(fig,out,name):
    for extension in ['png','svg']:fig.savefig(out/f'{name}.{extension}',dpi=180)
    plt.close(fig)


def main(args):
    torch.set_num_threads(2)
    src=ROOT/'pipeline/output/interpretability'/args.training_run
    out=ROOT/'pipeline/output/interpretability'/args.run_id
    out.mkdir(parents=True,exist_ok=args.render_existing)
    m=json.loads((src/'manifest.json').read_text());assert m['status']=='complete'
    target=pd.read_csv(src/'target_charge_data.csv');gef=pd.read_csv(src/'gef_charge_data.csv')
    e0=m['transform']['lower'][1]
    snapshots=np.array([e0,.5,2.,4.,6.,8.,10.,12.,14.])
    energy=np.unique(np.r_[np.linspace(e0,14,281),snapshots,gef.E.unique()])
    coordinates=pd.MultiIndex.from_product([energy,np.arange(23,72)],names=['E','Z']).to_frame(index=False)
    rows=[];hashes={str(src.relative_to(ROOT)/name):sha256(src/name) for name in ['manifest.json','target_charge_data.csv','gef_charge_data.csv']}
    if args.render_existing:
        saved=json.loads((out/'manifest.json').read_text())
        assert saved['training_run']==args.training_run and saved['status']=='complete'
        hashes=saved['inputs'];assert all(sha256(ROOT/p)==v for p,v in hashes.items())
        prediction=pd.read_csv(out/'energy_predictions.csv',float_precision='round_trip')
    else:
        for seed in m['seeds']:
            for arm in ['scratch','gef']:
                for hidden,stage in [(6,'dense_h6'),(3,'pruned_h3'),(2,'pruned_h2')]+([(6,'gef_pretrained_h6')] if arm=='gef' else []):
                    path=src/f'seed{seed}'/arm/f'{stage}.pth';hashes[str(path.relative_to(ROOT))]=sha256(path)
                    model,metadata=load_checkpoint(path)
                    prediction,raw=predict(model,encoded(coordinates,metadata['transform']),metadata['transform'])
                    rows.append(coordinates.assign(prediction=prediction,raw=raw,seed=seed,arm=arm,hidden=hidden,stage=stage))
                    print(f'predicted seed={seed} arm={arm} stage={stage}',flush=True)
        prediction=pd.concat(rows,ignore_index=True);prediction.to_csv(out/'energy_predictions.csv',index=False)
    grouped=prediction.groupby(['stage','arm','E','Z']).prediction.agg(['mean','min','max','std']).reset_index()
    grouped.to_csv(out/'energy_prediction_summary.csv',index=False)
    probes=[];descriptions=[]
    for (seed,arm,hidden,stage),part in prediction.groupby(['seed','arm','hidden','stage']):
        matched=gef[['Z','E','Yield']].merge(part[['Z','E','prediction']],on=['Z','E'],validate='one_to_one')
        assert len(matched)==len(gef),'Missing source energy coordinates in retention comparison'
        # These source-theory points participated in GEF pretraining. They test
        # retention, not independent physical accuracy.
        for name,mask in [('intermediate_2_to_12',matched.E.between(1,13)),('all_source',np.ones(len(matched),bool))]:
            q=matched.loc[mask];y=q.Yield.to_numpy();p=q.prediction.to_numpy()
            probes.append(dict(seed=seed,arm=arm,hidden=hidden,stage=stage,scope=name,n=len(q),
                rmse=np.sqrt(np.mean((p-y)**2)),nrmse=np.sqrt(np.mean((p-y)**2))/np.std(y)))
        for e,curve in part.groupby('E'):
            curve=curve.sort_values('Z');z=curve.Z.to_numpy();y=curve.prediction.to_numpy();total=y.sum()
            descriptions.append(dict(seed=seed,arm=arm,hidden=hidden,stage=stage,E=e,total=total,
                centroid=np.dot(z,y)/total if total>0 else np.nan,
                valley_fraction=y[(z>=44)&(z<=48)].sum()/total if total>0 else np.nan,
                peak_light=y[(z>=32)&(z<=44)].max(),peak_heavy=y[(z>=49)&(z<=60)].max(),
                negative_raw_fraction=np.mean(curve.raw<0)))
    pd.DataFrame(probes).to_csv(out/'gef_retention_scores.csv',index=False)
    pd.DataFrame(descriptions).to_csv(out/'energy_observables.csv',index=False)
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((v for v in ['Microsoft YaHei','SimHei','Noto Sans CJK SC'] if v in fonts),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'svg.fonttype':'path',
        'axes.spines.top':False,'axes.spines.right':False})
    colors={'scratch':'#1769aa','gef':'#c25432'}
    selected_z=[38,40,46,50,54,56]
    for hidden,stage in [(6,'dense_h6'),(3,'pruned_h3'),(2,'pruned_h2')]:
        fig,axes=plt.subplots(3,3,figsize=(12.8,10),sharex=True,sharey=True)
        for ax,e in zip(axes.flat,snapshots):
            for arm,label in [('scratch','从头训练'),('gef','GEF 热启动')]:
                q=grouped[(grouped.stage==stage)&(grouped.arm==arm)&(grouped.E==e)].sort_values('Z')
                ax.plot(q.Z,q['mean'],color=colors[arm],lw=1.6,label=label)
                ax.fill_between(q.Z,q['min'],q['max'],color=colors[arm],alpha=.14)
            q=target[np.isclose(target.E,e,rtol=0,atol=1e-5)]
            if len(q):ax.scatter(q.Z,q.Yield,s=9,c='black',label='JENDL 参考',zorder=5)
            q=gef[np.isclose(gef.E,e,rtol=0,atol=1e-5)]
            if len(q):ax.plot(q.Z,q.Yield,'--',color='#6c6c6c',lw=1,label='GEF 源理论')
            ax.set_title('热中子' if e<1e-5 else f'{e:g} MeV');ax.grid(alpha=.15)
        for ax in axes[-1]:ax.set_xlabel('电荷数 Z')
        for ax in axes[:,0]:ax.set_ylabel('电荷产额（原始单位）')
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,.028),fontsize=9)
        fig.suptitle(f'中间能量的电荷分布｜{hidden} 个隐藏节点，{hidden*3} 条边',fontsize=15)
        fig.text(.5,.012,'实线为三种子均值，阴影为种子范围；GEF 点参与过预训练，中间能量没有完整 JENDL 参考。',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.065,1,.955));savefig(fig,out,f'charge_intermediate_h{hidden}')
        fig,axes=plt.subplots(2,3,figsize=(12.8,7.6),sharex=True)
        for ax,z in zip(axes.flat,selected_z):
            for arm,label in [('scratch','从头训练'),('gef','GEF 热启动')]:
                q=grouped[(grouped.stage==stage)&(grouped.arm==arm)&(grouped.Z==z)].sort_values('E')
                ax.plot(q.E,q['mean'],color=colors[arm],lw=1.7,label=label)
                ax.fill_between(q.E,q['min'],q['max'],color=colors[arm],alpha=.14)
            q=target[target.Z==z];ax.scatter(q.E,q.Yield,s=28,c='black',label='JENDL 参考',zorder=6)
            q=gef[gef.Z==z];ax.plot(q.E,q.Yield,'o--',color='#686868',ms=3,lw=1,label='GEF 源理论')
            for e in [e0,.5,14]:ax.axvline(e,color='#888888',lw=.7,ls=':')
            ax.set_title(f'Z = {z}');ax.grid(alpha=.15);ax.set_xlim(0,14)
        for ax in axes[-1]:ax.set_xlabel('入射中子能量 E / MeV')
        for ax in axes[:,0]:ax.set_ylabel('电荷产额（原始单位）')
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,.025),fontsize=9)
        fig.suptitle(f'固定电荷数后的能量演化｜{hidden} 个隐藏节点，{hidden*3} 条边',fontsize=15)
        fig.text(.5,.008,'阴影为三个种子的范围；目标训练仅约束热中子、0.5 和 14 MeV，虚线是 GEF 理论趋势。',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.075,1,.95));savefig(fig,out,f'energy_sections_h{hidden}')
    # The total is deliberately shown without forcing normalization.
    obs=pd.DataFrame(descriptions);fig,axes=plt.subplots(1,3,figsize=(13,4.9),sharey=True)
    for ax,hidden in zip(axes,[6,3,2]):
        stage='dense_h6' if hidden==6 else f'pruned_h{hidden}'
        for arm,label in [('scratch','从头训练'),('gef','GEF 热启动')]:
            q=obs[(obs.stage==stage)&(obs.arm==arm)].groupby('E').total.agg(['mean','min','max']).reset_index()
            ax.plot(q.E,q['mean'],color=colors[arm],label=label);ax.fill_between(q.E,q['min'],q['max'],color=colors[arm],alpha=.14)
        q=target.groupby('E').Yield.sum();ax.scatter(q.index,q,c='black',s=25,label='JENDL 总量')
        q=gef.groupby('E').Yield.sum();ax.plot(q.index,q,'--',color='#666666',label='GEF 总量')
        ax.set(title=f'{hidden*3} 条边',xlabel='E / MeV');ax.grid(alpha=.15)
    axes[0].set_ylabel('所有 Z 的产额总和');axes[-1].legend(fontsize=9)
    fig.suptitle('能量演化中的总量漂移｜未做逐能量强制归一化',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.93));savefig(fig,out,'total_energy')
    assert all(sha256(ROOT/p)==v for p,v in hashes.items())
    manifest=dict(status='complete',training_run=args.training_run,inputs=hashes,energies=len(energy),
        prediction_rows=len(prediction),reference_scope='GEF intermediate energies are source training theory, not an independent test',
        checkpoints_unchanged=True,source_sha256=sha256(__file__))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');shutil.copy2(__file__,out/'analysis_source.py')
    scores=pd.DataFrame(probes);print(scores[scores.scope=='intermediate_2_to_12'].groupby(['stage','arm']).rmse.agg(['mean','std']).to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--training-run',default='w_charge_transfer_20261018_01');p.add_argument('--run-id',required=True)
    p.add_argument('--render-existing',action='store_true',help='Regenerate plots and summaries from saved predictions without querying networks again')
    args=p.parse_args()
    for name in [args.training_run,args.run_id]:
        if Path(name).name!=name or any(c in name for c in '/\\:'):raise ValueError('Invalid run ID')
    main(args)
