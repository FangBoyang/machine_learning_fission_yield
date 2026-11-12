"""Summarize the paired charge experiment and exact formula differences.

No reference labels are fitted here. The decomposition is an explicit choice
of output coordinates, not a causal attribution to hidden nodes.
"""
from pathlib import Path
import argparse
import importlib.util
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
from interpretability.charge_pilot import load_checkpoint,prepare_arrays,predict,sha256,d3_values
from interpretability.charge_formula import evaluate_formula,native_samples
from interpretability.charge_contribution import decompose,score_components
from interpretability.symbolic import evaluate

COLORS={'scratch':'#1769aa','gef':'#c25432'}
COMPONENTS=['normalization','smooth_shape','local_fluctuation']
LABELS=['总产额变化','平滑形状变化','局部起伏变化']


def energy_label(e):return '热中子' if e<1e-5 else f'{e:g} MeV'


def leaves(spec,path=''):
    if spec['kind']=='sum':
        for index,term in enumerate(spec['terms']):yield from leaves(term,f'{path}/{index}')
    else:yield path,spec


def observables(frame,values,**metadata):
    rows=[];d3=d3_values(frame,values)
    for energy,group in frame.groupby('E'):
        index=group.index.to_numpy();z=group.Z.to_numpy();y=values[index]
        total=y.sum();mean=np.dot(z,y)/total
        rows.append(dict(**metadata,E=energy,total=total,centroid=mean,
            width=np.sqrt(np.dot((z-mean)**2,y)/total),
            valley_fraction=y[(z>=44)&(z<=48)].sum()/total,
            z50_fraction=y[(z>=49)&(z<=51)].sum()/total,
            d3_rms=np.sqrt(np.mean(d3.loc[d3.E.eq(energy),'D3']**2))))
    return rows


def savefig(fig,folder,name):
    for suffix in ['png','svg']:fig.savefig(folder/f'{name}.{suffix}',dpi=175)
    plt.close(fig)


def main(args):
    torch.set_num_threads(2)
    train=ROOT/'pipeline/output/interpretability'/args.training_run
    symbolic=ROOT/'pipeline/output/interpretability'/args.formula_run
    out=ROOT/'pipeline/output/interpretability'/args.run_id
    out.mkdir(parents=True,exist_ok=False)
    inputs=[train/'manifest.json',train/'metrics.csv',train/'predictions.csv',train/'target_charge_data.csv']
    for arm in ['scratch','gef']:
        inputs += [symbolic/arm/name for name in ['manifest.json','formula.json','formula_numpy.py']]
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in inputs}
    train_manifest=json.loads((train/'manifest.json').read_text(encoding='utf-8'))
    assert train_manifest['status']=='complete'
    frame=pd.read_csv(train/'target_charge_data.csv')
    pred=pd.read_csv(train/'predictions.csv');metrics=pd.read_csv(train/'metrics.csv')
    scores=[];curves=[];physical=observables(frame,frame.Yield.to_numpy(),representation='reference',seed=0,arm='reference',hidden=0)
    selected=metrics[metrics.stage.isin(['dense_h6','pruned_h3','pruned_h2'])].copy()
    selected.to_csv(out/'matched_metrics.csv',index=False)
    metric_summary=selected.groupby(['hidden','arm']).agg(
        seeds=('seed','count'),val_rmse_mean=('validation_rmse','mean'),val_rmse_std=('validation_rmse','std'),
        d3_rmse_mean=('d3_rmse','mean'),d3_rmse_std=('d3_rmse','std'),
        total_error_mean=('max_total_relative_error','mean')).reset_index()
    metric_summary.to_csv(out/'metric_summary.csv',index=False)
    native_primary={}
    for seed in sorted(pred.seed.unique()):
        for hidden,stage in [(6,'dense_h6'),(3,'pruned_h3'),(2,'pruned_h2')]:
            values={}
            for arm in ['scratch','gef']:
                part=pred[(pred.seed==seed)&(pred.arm==arm)&(pred.stage==stage)]
                joined=frame[['Z','E']].merge(part[['Z','E','prediction']],on=['Z','E'],validate='one_to_one')
                values[arm]=joined.prediction.to_numpy()
                physical += observables(frame,values[arm],representation='native',seed=int(seed),arm=arm,hidden=hidden)
            table=decompose(frame,values['scratch'],values['gef'])
            table=table.assign(representation='native',seed=seed,hidden=hidden);curves.append(table)
            scores.append(score_components(table).assign(representation='native',seed=seed,hidden=hidden))
            if seed==args.seed and hidden==args.hidden:native_primary=values
    formulas={};symbolic_values={};fidelity={};terms=[];standalone_errors={}
    for arm in ['scratch','gef']:
        manifest=json.loads((symbolic/arm/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['status']=='complete'
        checkpoint=Path(manifest['checkpoint'])
        assert checkpoint==train/f'seed{args.seed}'/arm/f'pruned_h{args.hidden}.pth'
        assert sha256(checkpoint)==manifest['checkpoint_sha256']
        formula=json.loads((symbolic/arm/'formula.json').read_text(encoding='utf-8'));formulas[arm]=formula
        values=evaluate_formula(formula,frame.Z,frame.E);symbolic_values[arm]=values
        spec=importlib.util.spec_from_file_location(f'{arm}_export',symbolic/arm/'formula_numpy.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        standalone=module.yield_ze(frame.Z.to_numpy(),frame.E.to_numpy())
        np.testing.assert_allclose(standalone,values,atol=1e-12,rtol=1e-12)
        standalone_errors[arm]=float(np.max(abs(standalone-values)))
        fidelity[arm]=manifest['scores']
        physical += observables(frame,values,representation='symbolic',seed=args.seed,arm=arm,hidden=args.hidden)
        for edge,specification in formula['edges'].items():
            for term_id,term in leaves(specification):
                row=dict(arm=arm,edge=edge,term_id=term_id,kind=term['kind'],
                         coefficients=len(term['coefficients']),nonlinear_constants=len(term['parameters']))
                if edge.startswith('L0_I0_'):
                    scale=24*term['scale'];center=47+24*term['center'];p=term['parameters']
                    if term['kind'] in ['harmonic','harmonic_gaussian']:
                        row['period_in_Z']=2*np.pi*scale/p[0]
                    if term['kind'] in ['gaussian','gaussian_sum','harmonic_gaussian']:
                        pairs=(p[1:3] if term['kind']=='harmonic_gaussian' else p)
                        row['gaussian_centers_Z']=json.dumps([center+scale*c for c in pairs[::2]])
                        row['gaussian_widths_Z']=json.dumps([scale*w for w in pairs[1::2]])
                terms.append(row)
    formula_table=decompose(frame,symbolic_values['scratch'],symbolic_values['gef'])
    formula_table=formula_table.assign(representation='symbolic',seed=args.seed,hidden=args.hidden)
    curves.append(formula_table);scores.append(score_components(formula_table).assign(representation='symbolic',seed=args.seed,hidden=args.hidden))
    curves=pd.concat(curves,ignore_index=True);scores=pd.concat(scores,ignore_index=True)
    curves.to_csv(out/'contribution_curves.csv',index=False);scores.to_csv(out/'contribution_scores.csv',index=False)
    pd.DataFrame(physical).to_csv(out/'physical_observables.csv',index=False)
    pd.DataFrame(terms).to_csv(out/'formula_terms.csv',index=False)
    native_table=decompose(frame,native_primary['scratch'],native_primary['gef'])
    approximation=[]
    for split in ['validation','all']:
        mask=np.ones(len(frame),bool) if split=='all' else frame.split.eq(split).to_numpy()
        for name in ['delta']+COMPONENTS:
            actual=native_table[name].to_numpy()[mask];proxy=formula_table[name].to_numpy()[mask]
            rms=float(np.sqrt(np.mean(actual**2)));error=float(np.sqrt(np.mean((proxy-actual)**2)))
            approximation.append(dict(split=split,component=name,native_rms=rms,formula_error_rms=error,
                                      error_to_signal=error/rms if rms else None))
    pd.DataFrame(approximation).to_csv(out/'contribution_fidelity.csv',index=False)
    fonts={font.name for font in font_manager.fontManager.ttflist}
    font=next((name for name in ['Microsoft YaHei','SimHei','Noto Sans CJK SC'] if name in fonts),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'path'})
    energies=sorted(frame.E.unique())
    fig,axes=plt.subplots(1,3,figsize=(13.8,4.8),sharey=True)
    for ax,energy in zip(axes,energies):
        mask=frame.E.eq(energy).to_numpy();z=frame.Z[mask]
        ax.plot(z,frame.Yield[mask],color='#222222',marker='.',ms=4,lw=1,label='JENDL 参考')
        for arm,label in [('scratch','从头训练'),('gef','GEF 热启动')]:
            ax.plot(z,native_primary[arm][mask],color=COLORS[arm],lw=1.7,label=label+'网络')
            ax.plot(z,symbolic_values[arm][mask],color=COLORS[arm],ls='--',alpha=.8,lw=1.2,label=label+'公式')
        validation=mask&frame.split.eq('validation').to_numpy()
        ax.scatter(frame.Z[validation],frame.Yield[validation],s=45,facecolors='none',edgecolors='black',label='验证点',zorder=5)
        ax.set(title=energy_label(energy),xlabel='电荷数 Z',xlim=(23,71));ax.grid(alpha=.15)
    axes[0].set_ylabel('电荷产额（原始单位）');axes[-1].legend(fontsize=8)
    fig.suptitle(f'两种初始化下的电荷分布与完整边公式｜{args.hidden} 个隐藏节点，seed {args.seed}',fontsize=14)
    fig.text(.5,.015,'A 已求和；公式只拟合网络查询。验证点用于模型选择，未构成独立测试。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.93));savefig(fig,out,'charge_comparison')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.8))
    for ax,column,title in zip(axes,['validation_rmse','d3_rmse'],['产额验证 RMSE','局部交替起伏 D3 的 RMSE']):
        for seed in sorted(selected.seed.unique()):
            for arm,label in [('scratch','从头训练'),('gef','GEF 热启动')]:
                part=selected[(selected.seed==seed)&(selected.arm==arm)].sort_values('hidden')
                ax.plot(part.edges,part[column],'-o',color=COLORS[arm],alpha=.6,lw=1.2,ms=4,
                        label=label if seed==1 else None)
        ax.set(title=title,xlabel='活跃边数',xticks=[6,9,18]);ax.grid(alpha=.15);ax.legend(fontsize=9)
    fig.suptitle('剪枝会改变 GEF 的收益｜三组相同初始化、划分和目标训练预算',fontsize=13)
    fig.text(.5,.015,'每条线是一组种子；D3 使用原产额三阶差分，含曲率影响，不能单独证明配对机制。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.93));savefig(fig,out,'size_comparison')
    fig,axes=plt.subplots(3,3,figsize=(13,9.5),sharex=True)
    for j,energy in enumerate(energies):
        mask=frame.E.eq(energy).to_numpy()
        for i,(component,label) in enumerate(zip(COMPONENTS,LABELS)):
            ax=axes[i,j];ax.axhline(0,color='#999999',lw=.7)
            ax.plot(frame.Z[mask],native_table.loc[mask,component],color='#273d51',label='原网络差异',lw=1.6)
            ax.plot(frame.Z[mask],formula_table.loc[mask,component],color='#b16623',ls='--',label='公式差异',lw=1.3)
            if i==0:ax.set_title(energy_label(energy))
            if j==0:ax.set_ylabel(label+'\n（产额单位）')
            if i==2:ax.set_xlabel('电荷数 Z')
            ax.grid(alpha=.12)
    axes[0,-1].legend(fontsize=9)
    fig.suptitle('GEF 版减去从头训练版：严格可加的三个变化项',fontsize=15)
    fig.text(.5,.015,'分解由总量和固定平滑算子定义；局部起伏不是自动发现的奇偶项，平滑形状也不等于壳效应。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));savefig(fig,out,'formula_contributions')
    # Plot every native and final symbolic edge in its actual coordinate.
    x,_,_,_=prepare_arrays(frame)
    for arm in ['scratch','gef']:
        model,_=load_checkpoint(train/f'seed{args.seed}'/arm/f'pruned_h{args.hidden}.pth')
        samples=native_samples(model,x,501)
        fig,axes=plt.subplots(args.hidden,3,figsize=(12,3.1*args.hidden+1),squeeze=False)
        edge_rows=[]
        for record in samples:
            layer,i,j=record['layer'],record['input'],record['output'];key=f'L{layer}_I{i}_O{j}'
            column=i if layer==0 else 2;row=j if layer==0 else i;u=record['x']
            physical_x=47+24*u if layer==0 and i==0 else (u+1)*7 if layer==0 else u
            value=evaluate(formulas[arm]['edges'][key],u)
            ax=axes[row,column];ax.plot(physical_x,record['y'],color='#273d51',label='原网络边')
            ax.plot(physical_x,value,'--',color='#b16623',label='最终公式边');ax.set_title(key)
            ax.set_xlabel('Z' if column==0 else 'E / MeV' if column==1 else '隐藏变量');ax.grid(alpha=.15)
            edge_rows.extend(dict(edge=key,x_native=float(a),x_physical=float(b),native=float(c),symbolic=float(d))
                             for a,b,c,d in zip(u,physical_x,record['y'],value))
        axes[0,-1].legend(fontsize=9)
        fig.suptitle(('从头训练' if arm=='scratch' else 'GEF 热启动')+'：六条真实边及组合校正后的符号边',fontsize=14)
        fig.tight_layout(rect=(0,0,1,.94));savefig(fig,out,f'edges_{arm}')
        pd.DataFrame(edge_rows).to_csv(out/f'edges_{arm}.csv',index=False)
    aggregate=scores[(scores.representation=='native')&(scores.E.astype(str)=='all')&(scores.split=='validation')]
    gain_summary=aggregate.groupby(['hidden','component']).agg(mean_mse_gain=('mse_gain','mean'),
        std_mse_gain=('mse_gain','std'),positive_seeds=('mse_gain',lambda x:int((x>0).sum()))).reset_index()
    gain_summary.to_csv(out/'gain_summary.csv',index=False)
    errors={}
    for representation,table in [('native',native_table),('symbolic',formula_table)]:
        errors[representation]=float(np.max(abs(table[COMPONENTS].sum(axis=1)-table.delta)))
    assert all(sha256(ROOT/path)==digest for path,digest in hashes.items())
    assert all(sha256(ROOT/path)==digest for path,digest in train_manifest['inputs'].items())
    manifest=dict(status='complete',training_run=args.training_run,formula_run=args.formula_run,
        seed=args.seed,hidden=args.hidden,inputs=hashes,source_sha256=sha256(__file__),
        formula_fidelity=fidelity,standalone_max_errors=standalone_errors,
        decomposition_max_errors=errors,source_hashes_unchanged=True,
        interpretation='Exact output-coordinate identity; filter terms are not discovered physical laws or causal effects',
        independent_reference_test=False)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copy2(__file__,out/'summary_source.py')
    shutil.copy2(ROOT/'pipeline/src/interpretability/charge_contribution.py',out/'charge_contribution_source.py')
    print(metric_summary.to_string(index=False));print(gain_summary.to_string(index=False))
    print(pd.DataFrame(approximation).to_string(index=False))
    print(json.dumps(dict(status='complete',folder=str(out)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--training-run',required=True)
    p.add_argument('--formula-run',required=True);p.add_argument('--run-id',required=True)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--hidden',type=int,default=2)
    args=p.parse_args()
    for name in [args.training_run,args.formula_run,args.run_id]:
        if Path(name).name!=name or any(c in name for c in '/\\:'):raise ValueError('Invalid run ID')
    main(args)
