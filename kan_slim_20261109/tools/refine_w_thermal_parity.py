"""One bounded local-grammar refinement after the cubic background failed."""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.thermal_charge import load_checkpoint,edge_values
from interpretability.thermal_symbolic import fit_local,evaluate,native_intervention
from interpretability.symbolic import fidelity
from interpretability.charge_pilot import sha256
from extract_w_thermal_charge import export,local_d3


def run(args):
    run=ROOT/'pipeline/output/interpretability'/args.run_id
    out=run/'symbolic_local_refined';out.mkdir(exist_ok=False)
    target=pd.read_csv(run/'target.csv',float_precision='round_trip')
    manifest=dict(status='running',teacher_only=True,background_degree=5,amplitude_degree=2,
        complexity=13,frequency_bounds=[.2,4.5],seeds=[1,2,3],arms=['cold','source','warm'],
        domains=[[32,43],[49,60]],reason='Cubic backgrounds left roughly 10 percent native-edge error',
        limits='One pre-specified richer local grammar; no residual fitting, no JENDL label gradients',
        gates=dict(edge_nrmse=.05,period_interval=[1.8,2.2]),
        distinction='Local parity candidate gate differs from full yield formula and AZ extension gates',
        completed=[],checkpoint_hashes={})
    def write():
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    write()
    shutil.copy2(__file__,out/'refinement_source.py')
    shutil.copy2(ROOT/'pipeline/src/interpretability/thermal_symbolic.py',out/'thermal_symbolic_source.py')
    rows,checks,controls=[],[],[]
    for seed in manifest['seeds']:
        for arm in manifest['arms']:
            path=run/f'grid48/seed{seed}/{arm}.pth'
            manifest['checkpoint_hashes'][str(path.relative_to(ROOT))]=sha256(path)
            model,saved=load_checkpoint(path);tr=saved['transform'];scale=tr['yield_scale']
            for lo,hi in manifest['domains']:
                zf=lo+(np.arange(256)+.31)/256*(hi-lo)
                zs=lo+(np.arange(127)+.51)/127*(hi-lo)
                zc=lo+(np.arange(503)+.73)/503*(hi-lo)
                spec,alts=fit_local(zf,edge_values(model,zf),zs,edge_values(model,zs),degree=5,amplitude_degree=2)
                raw=edge_values(model,zc);sym=evaluate(spec,zc);comp=evaluate(spec,zc,True)
                edge_error=fidelity(raw,sym)['normalized_rmse']
                yield_error=fidelity(scale*np.maximum(raw,0)**2,scale*np.maximum(sym,0)**2)['normalized_rmse']
                z=np.arange(lo,hi+1);ir=edge_values(model,z);ic=evaluate(spec,z,True)
                original,removed,change=native_intervention(ir,ic,scale)
                symbolic_y=scale*np.maximum(evaluate(spec,z),0)**2
                before,after=local_d3(z,original),local_d3(z,removed)
                sd=local_d3(z,symbolic_y)
                td=target.loc[target.Z.between(lo,hi),'Yield'].to_numpy();rd=local_d3(z,td)
                rms=float(np.sqrt(np.mean(ic**2)));control_changes=[]
                for name,component in [('constant_plus',np.full_like(ir,rms)),('constant_minus',np.full_like(ir,-rms)),
                    ('shift_half_charge',evaluate(spec,z+.5,True)),('shift_one_charge',evaluate(spec,z+1.,True))]:
                    component=component*rms/max(float(np.sqrt(np.mean(component**2))),1e-12)
                    _,yp,_=native_intervention(ir,component,scale)
                    dv=local_d3(z,yp)
                    change_rms=float(np.sqrt(np.mean((before-dv)**2)))
                    if name.startswith('constant'):control_changes.append(change_rms)
                    controls.append(dict(seed=seed,arm=arm,region=f'Z{lo}_{hi}',control=name,
                        component_rms=float(np.sqrt(np.mean(component**2))),d3_change_rms=change_rms,
                        reference_d3_rmse=float(np.sqrt(np.mean((dv-rd)**2)))))
                period=2*np.pi/spec['omega'] if spec['harmonic'] else None
                null=next(s for s in alts if not s['harmonic'])
                row=dict(seed=seed,arm=arm,region=f'Z{lo}_{hi}',domain=[lo,hi],complexity=spec['complexity'],
                    period=period,omega=spec['omega'],edge_nrmse=edge_error,yield_nrmse=yield_error,
                    integer_yield_nrmse=fidelity(original,symbolic_y)['normalized_rmse'],
                    d3_relative_fidelity=float(np.sqrt(np.mean((sd-before)**2))/max(float(np.sqrt(np.mean(before**2))),1e-12)),
                    null_edge_nrmse=fidelity(raw,evaluate(null,zc))['normalized_rmse'],
                    component_rms=rms,residual_to_component_rms=float(np.sqrt(np.mean((raw-sym)**2))/max(float(np.sqrt(np.mean(comp**2))),1e-12)),
                    candidate=bool(edge_error<=.05 and period is not None and 1.8<=period<=2.2),
                    native_d3_rms=float(np.sqrt(np.mean(before**2))),removed_d3_rms=float(np.sqrt(np.mean(after**2))),
                    d3_change_rms=float(np.sqrt(np.mean((before-after)**2))),
                    specificity_ratio=float(np.sqrt(np.mean((before-after)**2)))/max(max(control_changes),1e-12),
                    native_reference_d3_rmse=float(np.sqrt(np.mean((before-rd)**2))),
                    removed_reference_d3_rmse=float(np.sqrt(np.mean((after-rd)**2))),
                    clamp_inactive_on_integers=bool(np.all(ir>=0) and np.all(ir-ic>=0)))
                row['regional_yield_formula_pass']=bool(row['candidate'] and yield_error<=.05 and row['integer_yield_nrmse']<=.05 and row['d3_relative_fidelity']<=.10)
                folder=out/f'seed{seed}/{arm}/Z{lo}_{hi}'
                error=export(folder,spec,tr,row)
                (folder/'candidates.json').write_text(json.dumps(alts,indent=2))
                check_z=lo+(np.arange(257)+.19)/257*(hi-lo)
                check_error=fidelity(edge_values(model,check_z),evaluate(spec,check_z))['normalized_rmse']
                checks.append(dict(seed=seed,arm=arm,region=row['region'],numpy_export_max_error=error,
                    second_shifted_grid_edge_nrmse=check_error))
                pd.DataFrame(dict(Z=z,native_raw=ir,component_raw=ic,native=original,without_component=removed,
                    contribution=change,symbolic=symbolic_y,reference=td)).to_csv(folder/'intervention.csv',index=False)
                pd.DataFrame(dict(Z=zc,native_raw=raw,formula_raw=sym,component_raw=comp,
                    native=scale*np.maximum(raw,0)**2,formula=scale*np.maximum(sym,0)**2)).to_csv(folder/'continuous.csv',index=False)
                rows.append(row)
                pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
                pd.DataFrame(controls).to_csv(out/'controls.csv',index=False)
                manifest['completed'].append(dict(seed=seed,arm=arm,region=row['region']));write()
                print(json.dumps(row),flush=True)
    assert all(sha256(ROOT/p)==h for p,h in manifest['checkpoint_hashes'].items())
    manifest.update(status='complete',checkpoint_hashes_unchanged=True);write()
    (out/'validation.json').write_text(json.dumps(dict(checks=checks,checkpoint_hashes_unchanged=True),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);args=p.parse_args()
    if Path(args.run_id).name != args.run_id or any(c in args.run_id for c in '/\\:'):raise ValueError('Invalid run ID')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run(args)
