"""Jointly calibrate edge-derived fixed-Z formulas to frozen model queries.

The shared energy shifts stay fixed. Each section's output-edge constants are
calibrated, with a thermal anchor and an edge-fidelity penalty. No reference
yield is used in fitting.
"""
from pathlib import Path
import argparse
import copy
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
import sympy as sp
import torch
from interpretability.charge_pilot import load_checkpoint,predict,sha256
from interpretability.charge_formula import AnalyticEdge
from interpretability.charge_energy import numpy_shifts,section_yield,export_numpy
from interpretability.symbolic import fidelity,evaluate,expression


def main(args):
    torch.set_num_threads(2)
    src=ROOT/'pipeline/output/interpretability'/args.source_run
    out=ROOT/'pipeline/output/interpretability'/args.run_id;out.mkdir(parents=True,exist_ok=False)
    fonts={f.name for f in font_manager.fontManager.ttflist};font=next((s for s in ['Microsoft YaHei','SimHei','Noto Sans CJK SC'] if s in fonts),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False})
    for arm in ['gef','scratch']:
        folder=out/arm;folder.mkdir();spec=json.loads((src/arm/'energy_formula.json').read_text())
        model,saved=load_checkpoint(spec['checkpoint']);tr=saved['transform']
        assert sha256(spec['checkpoint'])==spec['checkpoint_sha256']
        for p in model.parameters():p.requires_grad_(False)
        start_spec=copy.deepcopy(spec);scores=[];curves=[];edge_diagnostics=[]
        en=(np.arange(141)+.37)*2/141-1
        assessment=np.linspace(-1,1,282);physical=tr['lower'][1]+(assessment+1)/2*(tr['upper'][1]-tr['lower'][1])
        for z,section in spec['sections'].items():
            z=int(z);base=np.array(section['hidden_origin']);h=torch.tensor(base[None,:]+numpy_shifts(spec,en),dtype=torch.float64)
            q=torch.tensor(np.column_stack([np.full(len(en),(z-47)/24),en]),dtype=torch.float64)
            y,f=predict(model,q,tr);ty=torch.tensor(y,dtype=torch.float64);tf=torch.tensor(f,dtype=torch.float64)
            _,f0=predict(model,torch.tensor([[(z-47)/24,-1.]],dtype=torch.float64),tr)
            base_t=torch.tensor(base,dtype=torch.float64)
            edges=torch.nn.ModuleList([AnalyticEdge(s) for s in section['output_edges']])
            # Calibration points for each native output edge are fixed and
            # separate from the physical reference data.
            calibration=[]
            for j in range(spec['hidden']):
                x=torch.linspace(float(h[:,j].min()),float(h[:,j].max()),101,dtype=torch.float64)
                query=base_t[None,:].repeat(len(x),1);query[:,j]=x
                with torch.no_grad():native=model.act_fun[1](query)[2][:,0,j]
                calibration.append((x,native,max(float(native.std()),.03)))
            def predicted(hidden):
                raw=spec['output_scale']*sum(edge(hidden[:,j])-edge(base_t[j].reshape(1))[0] for j,edge in enumerate(edges))+float(f0[0])
                return raw,tr['yield_scale']*raw.clamp_min(0).square()
            def objective():
                raw,yhat=predicted(h)
                residual=((yhat-ty)/max(float(ty.std()),.03)).square().mean()
                residual=residual+.1*((raw-tf)/max(float(tf.std()),.03)).square().mean()
                residual=residual+.002*sum(((edge(x)-native)/scale).square().mean() for edge,(x,native,scale) in zip(edges,calibration))
                return residual
            best=copy.deepcopy(edges.state_dict());best_loss=float('inf');history=[]
            def keep(step):
                nonlocal best,best_loss
                with torch.no_grad():loss=float(objective())
                history.append(dict(step=step,teacher_loss=loss))
                if np.isfinite(loss) and loss<best_loss:best_loss=loss;best=copy.deepcopy(edges.state_dict())
            keep(0);optimizer=torch.optim.Adam(edges.parameters(),lr=.001)
            for step in range(1,args.steps+1):
                optimizer.zero_grad();loss=objective();loss.backward();torch.nn.utils.clip_grad_norm_(edges.parameters(),2.);optimizer.step()
                for edge in edges:edge.project()
                if step%20==0:keep(step)
            edges.load_state_dict(best)
            optimizer=torch.optim.LBFGS(edges.parameters(),lr=.3,max_iter=10,line_search_fn='strong_wolfe',history_size=20)
            for step in range(30):
                def closure():optimizer.zero_grad();loss=objective();loss.backward();return loss
                optimizer.step(closure)
                for edge in edges:edge.project()
                keep(args.steps+step+1)
            edges.load_state_dict(best);section['output_edges']=[edge.export() for edge in edges]
            with torch.no_grad():section['output_bias']=float(f0[0])-spec['output_scale']*sum(float(edge(base_t[j].reshape(1))[0]) for j,edge in enumerate(edges))
            pd.DataFrame(history).to_csv(folder/f'Z{z}_joint_history.csv',index=False)
            query=torch.tensor(np.column_stack([np.full(len(assessment),(z-47)/24),assessment]),dtype=torch.float64)
            native,_=predict(model,query,tr);symbolic=section_yield(spec,z,physical)
            score=fidelity(native,symbolic);score.update(Z=z,accepted=score['normalized_rmse']<=.05,
                initial_nrmse=fidelity(native,section_yield(start_spec,z,physical))['normalized_rmse'],
                thermal_abs_error=float(abs(native[0]-symbolic[0])))
            scores.append(score);curves.append(pd.DataFrame(dict(Z=z,E=physical,native=native,symbolic=symbolic,initial=section_yield(start_spec,z,physical))))
            for j,(edge,(x,original,_)) in enumerate(zip(edges,calibration)):
                edge_diagnostics.append(dict(Z=z,node=j,**fidelity(original.numpy(),evaluate(edge.export(),x.numpy()))))
            print(json.dumps(dict(arm=arm,**score)),flush=True)
        (folder/'energy_formula.json').write_text(json.dumps(spec,indent=2),encoding='utf-8');export_numpy(folder)
        pd.DataFrame(scores).to_csv(folder/'section_scores.csv',index=False);pd.DataFrame(edge_diagnostics).to_csv(folder/'local_output_edge_fidelity.csv',index=False)
        all_curves=pd.concat(curves,ignore_index=True);all_curves.to_csv(folder/'section_predictions.csv',index=False)
        module_spec=importlib.util.spec_from_file_location(arm+'_energy_export',folder/'energy_formula_numpy.py')
        module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
        independent=module.yield_at_z(all_curves.Z.to_numpy(),all_curves.E.to_numpy())
        np.testing.assert_allclose(independent,all_curves.symbolic,atol=1e-11,rtol=1e-11)
        E=sp.Symbol('E');e=2*(E-spec['lower_energy'])/(spec['upper_energy']-spec['lower_energy'])-1
        lines=['# Jointly calibrated fixed Z energy formulas','',
            'These formulas originate from frozen network edges; only output-edge constants are recalibrated to network queries.',
            'Energy shifts are shared and frozen. Each Z has its own local output formulas. This is not one global Y(Z,E).','']
        for j,(s,scale) in enumerate(zip(spec['energy_edges'],spec['hidden_scale'])):
            lines.append(f'delta_h{j+1}(E) = {sp.N(scale*(expression(s,e)-expression(s,sp.Float(-1.))),8)}\n')
        for z,section in spec['sections'].items():
            lines += [f'## Z = {z}','']
            for j,(h0,s) in enumerate(zip(section['hidden_origin'],section['output_edges'])):
                lines += [f'h{j+1} = {h0:.10g} + delta_h{j+1}(E)\n',f'psi_{j+1}(u) = {sp.N(expression(s,sp.Symbol("u")),8)}\n']
            lines += [f'Y({z},E) = {spec["yield_scale"]:.12g} * max({spec["output_scale"]:.10g} * ('+' + '.join(f'psi_{j+1}(h{j+1})' for j in range(spec['hidden']))+f') + {section["output_bias"]:.10g}, 0)**2','']
        (folder/'energy_formula.md').write_text('\n'.join(lines),encoding='utf-8')
        fig,axes=plt.subplots(2,3,figsize=(12.8,7.5),sharex=True)
        for ax,(z,part) in zip(axes.flat,all_curves.groupby('Z')):
            score=next(s for s in scores if s['Z']==z)
            ax.plot(part.E,part.native,color='#273d51',lw=1.7,label='原网络')
            ax.plot(part.E,part.symbolic,'--',color='#bc5d27',lw=1.4,label='边函数组合公式')
            ax.set_title(f'Z={z} | NRMSE {100*score["normalized_rmse"]:.1f}%');ax.grid(alpha=.15)
        for ax in axes[-1]:ax.set_xlabel('E / MeV')
        for ax in axes[:,0]:ax.set_ylabel('电荷产额（原始单位）')
        axes[0,-1].legend(fontsize=9)
        fig.suptitle(('GEF 预训练保留版' if arm=='gef' else '从头训练版')+'：从网络边得到固定 Z 的完整能量公式',fontsize=14)
        fig.text(.5,.012,'seed 1，18 边网络；仅拟合原网络查询。NRMSE 按每条能量曲线自身的标准差归一化。',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.035,1,.94))
        for ext in ['png','svg']:fig.savefig(folder/f'energy_formula_comparison.{ext}',dpi=180)
        plt.close(fig)
        assert sha256(spec['checkpoint'])==spec['checkpoint_sha256']
        manifest=dict(status='complete',source_formula=str(src/arm/'energy_formula.json'),source_formula_sha256=sha256(src/arm/'energy_formula.json'),
            checkpoint=spec['checkpoint'],checkpoint_sha256=spec['checkpoint_sha256'],teacher_only=True,
            output_constants_jointly_calibrated=True,shared_energy_functions_frozen=True,source_sha256=sha256(__file__),
            export_max_error=float(np.max(abs(independent-all_curves.symbolic))),section_scores=scores,
            note='Local section formulas; not an independent physical test or a global elementary Y(Z,E)')
        (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        shutil.copy2(__file__,folder/'refinement_source.py');shutil.copy2(ROOT/'pipeline/src/interpretability/charge_energy.py',folder/'charge_energy_source.py')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-run',default='w_charge_energy_formulas_20261018_01');p.add_argument('--run-id',required=True);p.add_argument('--steps',type=int,default=600)
    args=p.parse_args()
    for name in [args.source_run,args.run_id]:
        if Path(name).name!=name or any(c in name for c in '/\\:'):raise ValueError('Invalid run ID')
    main(args)
