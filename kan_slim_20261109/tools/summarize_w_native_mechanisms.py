"""Join completed W native-symbolic runs and matched component diagnostics."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
from interpretability.audit import write_json, sha256


def execute(sources, component_run, run_id):
    if Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('run-id must be one directory name')
    out=ROOT/'pipeline/output/interpretability'/run_id
    out.mkdir(exist_ok=False)
    collected={k:[] for k in ['edge_fits','replacement_tests','baseline_observables','latent_coordinate_maps','selected_edges','native_attenuations']}
    models, modules, contracts, inputs=[],[],[],{}
    for source in sources:
        source=ROOT/'pipeline/output/interpretability'/source
        manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['status']=='complete'
        inputs[str(source.relative_to(ROOT))]=sha256(source/'manifest.json')
        for model in manifest['models']:
            models.append(model)
            folder=source/model['model_id']
            for name in collected:
                collected[name].append(pd.read_csv(folder/f'{name}.csv').assign(model_id=model['model_id'],seed=model['seed']))
            modules.extend(dict(model_id=model['model_id'],seed=model['seed'],**r) for r in json.loads((folder/'composed_modules.json').read_text(encoding='utf-8')))
            contracts.append(dict(model_id=model['model_id'],**json.loads((folder/'normalization_contract.json').read_text(encoding='utf-8'))))
    assert len({m['model_id'] for m in models})==len(models)
    tables={k:pd.concat(v,ignore_index=True) for k,v in collected.items()}
    for name, table in tables.items():table.to_csv(out/f'{name}.csv',index=False)
    model_table=pd.DataFrame(models);model_table.to_csv(out/'models.csv',index=False)
    write_json(out/'composed_modules.json',modules);write_json(out/'normalization_contracts.json',contracts)
    fits=tables['edge_fits']
    layer_counts=fits.groupby(['layer']).agg(n_fitted=('edge_id','size'),n_qualified=('qualified_local_formula','sum')).reset_index()
    layer_counts.to_csv(out/'counts_by_layer.csv',index=False)
    zfits=fits[(fits.layer==0)&(fits.input==0)]
    zfits.to_csv(out/'all_first_layer_Z_edges.csv',index=False)
    components=ROOT/'pipeline/output/interpretability'/component_run
    cm=json.loads((components/'manifest.json').read_text(encoding='utf-8'));assert cm['status']=='complete'
    inputs[str(components.relative_to(ROOT))]=sha256(components/'manifest.json')
    edits=pd.read_csv(components/'component_controls.csv');effects=pd.read_csv(components/'observable_changes.csv')
    selection=tables['selected_edges'];selection=selection[selection.role.eq('candidate')]
    comparisons=[]
    rms=lambda v:float(np.sqrt(np.mean(np.asarray(v,float)**2)))
    for (model_id,edge_id,component),g in edits.groupby(['model_id','edge_id','component']):
        descriptors=effects[(effects.model_id==model_id)&(effects.edge_id==edge_id)&(effects.component==component)]
        targets=selection[(selection.model_id==model_id)&(selection.edge_id==edge_id)].metric.unique()
        for target in targets:
            view=descriptors[descriptors.metric.eq(target)]
            if target=='charge_odd_even':view=view[view.E<1]
            values={kind:rms(h.delta) for kind,h in view.groupby('kind')}
            nominal=g[g.kind.eq('component_5pct')].iloc[0]
            control_max=max(values['constant_plus'],values['constant_minus'])
            numerator=values['component_5pct']
            shape_gain=numerator/nominal.validation_output_nrmse if nominal.validation_output_nrmse>1e-10 else np.nan
            gains=[]
            for kind in ['constant_plus','constant_minus']:
                distortion=g.loc[g.kind.eq(kind),'validation_output_nrmse'].item()
                if distortion>1e-10:gains.append(values[kind]/distortion)
            relative_gain=shape_gain/max(gains) if gains and max(gains)>1e-12 else np.nan
            adjacent=np.nan
            if target in ['shell_Z50','shell_N82']:
                neighbors=['shifted_Z44','shifted_Z56'] if target=='shell_Z50' else ['shifted_N76','shifted_N88']
                local=descriptors[(descriptors.kind=='component_5pct')&descriptors.metric.isin(neighbors)]
                adjacent=max(rms(h.delta) for _,h in local.groupby('metric'))
            comparisons.append(dict(model_id=model_id,seed=int(nominal.seed),edge_id=edge_id,component=component,target=target,
                target_effect_rms=numerator,control_effect_max=control_max,
                effect_over_constant_control=numerator/control_max if control_max>1e-12 else np.nan,
                effect_per_output_change_over_control=relative_gain,
                output_nrmse=float(nominal.validation_output_nrmse),total_relative_change=float(nominal.maximum_total_relative_change),
                adjacent_band_effect_max=adjacent,target_over_adjacent=numerator/adjacent if adjacent>1e-12 else np.nan,
                signed_mean_effect=float(view.loc[view.kind.eq('component_5pct'),'delta'].mean()),
                evidence='Exploratory target-selected local component; ratios are not physical mechanism proof'))
    compare=pd.DataFrame(comparisons);compare.to_csv(out/'small_component_target_comparisons.csv',index=False)
    joint=tables['replacement_tests'];joint=joint[joint.scenario.eq('all_qualified_edges_joint')]
    summary=dict(status='running',sources=sources,component_source=component_run,inputs=inputs,
                 n_models=len(models),n_edges=len(fits),n_qualified_edges=int(fits.qualified_local_formula.sum()),
                 n_modules=len(modules),n_qualified_modules=sum(m.get('qualified_module',False) for m in modules),
                 n_joint_network_preserved=int(joint.network_preserved.sum()),
                 n_first_Z_edges=len(zfits),n_first_Z_near_period_two=int(zfits.period_physical.between(1.8,2.2).sum()),
                 n_small_component_edits=len(edits),all_restore_exact=all(m['restored_max_abs']==0 for m in models+cm['models']),
                 source_hash=sha256(__file__))
    write_json(out/'manifest.json',summary)
    figures(out,model_table,fits,joint,tables['baseline_observables'],compare)
    examples(out, sources, components)
    summary['status']='complete'
    write_json(out/'manifest.json',summary)
    print(json.dumps(summary,indent=2))
    return out


def figures(out,models,fits,joint,baseline,comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font='Microsoft YaHei' if 'Microsoft YaHei' in fonts else 'DejaVu Sans'
    plt.rcParams.update({'font.sans-serif':[font,'DejaVu Sans'],'axes.unicode_minus':False,'svg.fonttype':'path'})
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained')
    x=models.seed.to_numpy();ax=axes[0]
    ax.bar(x,models.n_edges,color='#dbe5ed',label='检验边数')
    ax.bar(x,models.n_qualified_edges,color='#176fa3',label='通过局部公式与网络保真')
    ax.set(xlabel='W 微调种子',ylabel='边数',title='原网络边的符号替换');ax.set_xticks(x);ax.legend(fontsize=8)
    ax=axes[1];z=fits[(fits.layer==0)&(fits.input==0)&fits.period_physical.notna()]
    for seed,g in z.groupby('seed'):
        ax.scatter(np.repeat(seed,len(g)),g.period_physical,s=15,alpha=.55,color='#176fa3')
    ax.axhspan(1.8,2.2,color='#ce674a',alpha=.25,label='周期 2 邻域')
    ax.set(xlabel='W 微调种子',ylabel='所选谐波的周期（Z 单位）',title='第一层 Z 边：不能把谐波都称为奇偶');ax.set_xticks(x);ax.legend(fontsize=8)
    ax=axes[2]
    energies=sorted(baseline.E.unique())
    for seed,g in baseline[baseline.metric.eq('total_over_reference')].groupby('seed'):
        g=g.sort_values('E');ax.plot(range(3),g.value,'o-',lw=1,label=f'W{seed}')
    ax.axhline(1,color='black',ls='--',lw=1)
    ax.set_xticks(range(3),['热中子','0.5','14']);ax.set(xlabel='入射中子能量（MeV）',ylabel='观测域预测总产额 / 参考总产额',title='总量接近参考，但没有严格归一化')
    ax.legend(ncol=3,fontsize=8)
    fig.savefig(out/'native_mechanisms_summary.png',dpi=180);fig.savefig(out/'native_mechanisms_summary.svg');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    colors=plt.get_cmap('tab10').colors
    for ax,target,label in zip(axes,['charge_odd_even','shell_Z50','shell_N82'],['电荷奇偶','Z=50 候选壳区','N=82 候选壳区']):
        g=comparisons[(comparisons.target==target)&(comparisons.component!='constant')]
        for seed,h in g.groupby('seed'):
            ax.scatter(h.output_nrmse,h.effect_over_constant_control,label=f'W{seed}',color=colors[int(seed)-1],alpha=.7,s=35)
        ax.axhline(1,color='black',ls='--',lw=1);ax.axvline(.05,color='grey',ls=':',lw=1)
        ax.set(title=label,xlabel='相对原网络的产额扰动 NRMSE',ylabel='目标变化 / 匹配常数对照的最大变化')
        ax.grid(alpha=.2)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],color=colors[s-1],marker='o',ls='',label=f'W{s}') for s in sorted(models.seed)]
    axes[0].legend(handles=handles,ncol=2,fontsize=7)
    fig.suptitle('非恒定分量减弱 5%；保留原边函数拟合残差；比值大于 1 仍需核对绝对效应',fontsize=11)
    fig.savefig(out/'component_specificity.png',dpi=180);plt.close(fig)


def examples(out, sources, components):
    """Illustrative accepted energy edge and two exploratory shell candidates."""
    import matplotlib.pyplot as plt
    model_folders={}
    for source in sources:
        folder=ROOT/'pipeline/output/interpretability'/source
        manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        model_folders.update({m['model_id']:folder/m['model_id'] for m in manifest['models']})
    targets=[(1,'L0_I2_O6',None),(4,'L1_I7_O6','harmonic'),(6,'L1_I15_O12','gaussian')]
    changes=pd.read_csv(components/'observable_changes.csv')
    fig,axes=plt.subplots(2,3,figsize=(14,7.4),layout='constrained')
    examples_data=[]
    for column,(seed,edge,component) in enumerate(targets):
        name=f'w{seed}_ft_235UALL_power';folder=model_folders[name]
        curves=pd.read_csv(folder/'native_symbolic_curves.csv');curves=curves[curves.edge_id.eq(edge)]
        if curves.empty:
            raise ValueError(f'Missing example curve: {name}/{edge}')
        if seed==1:
            # Invert the saved E input affine, not a newly fitted data relation.
            import sympy as sp
            contract=json.loads((folder/'normalization_contract.json').read_text(encoding='utf-8'))
            E=sp.Symbol('E');affine=sp.sympify(contract['input_formulas']['E_norm'],locals={'E':E})
            x=(curves.x-float(affine.subs(E,0)))/float(sp.diff(affine,E))
            xlabel='入射中子能量 E（MeV）'
        else:
            x=curves.x;xlabel='隐藏节点输入 h（不是 Z 或 N）'
        if not np.isfinite(np.asarray(x,float)).all():
            raise ValueError(f'Nonfinite example axis: {name}/{edge}')
        ax=axes[0,column]
        ax.plot(x,curves.native,color='#202934',lw=1.8,label='原网络边函数')
        ax.plot(x,curves.symbolic,'--',color='#1875ad',lw=1.5,label='符号近似')
        ax.set(title=f'W{seed} · {edge}',xlabel=xlabel,ylabel='边函数输出');ax.legend(fontsize=8)
        ax=axes[1,column]
        if seed==1:
            ax.plot(x,curves.symbolic-curves.native,color='#1875ad')
            ax.axhline(0,color='grey',ls=':',lw=1)
            ax.set(title='能量边：符号近似的点对点误差',xlabel=xlabel,ylabel='符号值 − 原边函数值')
            ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
        else:
            g=changes[(changes.model_id==name)&changes.edge_id.eq(edge)&changes.component.eq(component)&changes.metric.eq('shell_Z50')]
            for shift,kind,label,color in [(-.24,'component_5pct','分量减弱 5%','#1875ad'),(0,'constant_plus','同 RMS 常数 +','#ce7a4a'),(.24,'constant_minus','同 RMS 常数 −','#7a8594')]:
                row=g[g.kind.eq(kind)].sort_values('E')
                ax.bar(np.arange(3)+shift,100*row.delta,width=.22,label=label,color=color)
            ax.axhline(0,color='grey',lw=.8)
            ax.set_xticks(range(3),['热中子','0.5','14'])
            ax.set(title=f'{"谐波" if component=="harmonic" else "高斯"}分量扰动：Z≈50 区域份额',xlabel='入射中子能量（MeV）',ylabel='区域份额变化（百分点）')
            ax.legend(fontsize=7)
            examples_data.append(g)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('真实边函数 → 符号近似 → 回到原网络检验；两个壳区例子仍是探索性候选',fontsize=12)
    fig.savefig(out/'native_edge_examples.png',dpi=180);fig.savefig(out/'native_edge_examples.svg');plt.close(fig)
    pd.concat(examples_data,ignore_index=True).to_csv(out/'shell_example_effects.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',nargs='+',required=True)
    parser.add_argument('--components',required=True)
    parser.add_argument('--run-id',required=True)
    a=parser.parse_args()
    print(execute(a.sources,a.components,a.run_id))
