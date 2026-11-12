"""Extract bounded elementary formulas from saved thermal KAN edge parameters."""
from pathlib import Path
import argparse
import importlib.util
import inspect
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.thermal_charge import load_checkpoint, edge_values, d3, scores
from interpretability.thermal_symbolic import (fit_global, fit_local, evaluate, basis,
    native_intervention, explicit_lines)
from interpretability.charge_pilot import sha256
from interpretability.symbolic import fidelity


def export(folder, spec, transform, checks):
    folder.mkdir(parents=True, exist_ok=False)
    formula = dict(spec=spec, transform=transform, checks=checks)
    (folder/'formula.json').write_text(json.dumps(formula, indent=2), encoding='utf-8')
    text = '"""Independent NumPy-only elementary formula; see fidelity in formula.json."""\n'
    text += 'from pathlib import Path\nimport json\nimport numpy as np\n'
    text += inspect.getsource(basis)+'\n'+inspect.getsource(evaluate)+'\n'
    text += "FORMULA=json.loads(Path(__file__).with_name('formula.json').read_text(encoding='utf-8'))\n"
    text += "def yield_z(Z):\n    raw=evaluate(FORMULA['spec'], Z)\n    return FORMULA['transform']['yield_scale']*np.maximum(raw, 0)**2\n"
    (folder/'formula_numpy.py').write_text(text, encoding='utf-8')
    lines = ['# Native thermal edge formula candidate', '',
             'The fitted target is the native numerical edge, not JENDL yield labels.',
             'Acceptance and validity domain are recorded in formula.json. Coefficients below are rounded.', '',
             '```text', *explicit_lines(spec),
             f"Y(Z)={transform['yield_scale']:.12g}*max(f_symbolic(Z),0)**2", '```', '',
             'For a native-edge intervention retain the fitted residual:',
             'r(Z)=f_native(Z)-B(Z)-C(Z), Y_without_C=S*max(B+r,0)^2.',
             'This residual-retaining intervention is not a fully symbolic yield formula.']
    (folder/'formula.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    module = importlib.util.spec_from_file_location('thermal_export', folder/'formula_numpy.py')
    loaded = importlib.util.module_from_spec(module); module.loader.exec_module(loaded)
    z = np.linspace(checks['domain'][0], checks['domain'][1], 317)+1e-8
    expected = transform['yield_scale']*np.maximum(evaluate(spec, z), 0)**2
    error = float(np.max(np.abs(loaded.yield_z(z)-expected)))
    np.testing.assert_allclose(loaded.yield_z(z), expected, atol=1e-12, rtol=1e-12)
    return error


def local_d3(z, y):
    return np.array([(-1.)**int(z[i])*np.dot([1,-3,3,-1], y[i:i+4])/8 for i in range(len(z)-3)])


def run(args):
    run = ROOT/'pipeline/output/interpretability'/args.run_id
    out = run/'symbolic'; out.mkdir(exist_ok=False)
    target = pd.read_csv(run/'target.csv', float_precision='round_trip')
    manifest = dict(status='running', grid=48, seeds=args.seeds, arms=['cold','source','warm'],
        teacher_only=True, fitting_targets='Actual numerical edge including fixed node affine',
        continuous_fit_queries=512, continuous_selection_queries=257, continuous_assessment_queries=1009,
        frequency_range_radians_per_charge=[.2,4.5], fixed_pi=False,
        global_grammar='affine plus 1 to 4 Gaussian envelopes, optionally modulated by one free shared harmonic',
        local_grammar='cubic background plus an affine-amplitude free harmonic',
        local_domains=[[32,43],[49,60]],
        gates=dict(global_yield_nrmse=.05, integer_yield_nrmse=.05, d3_relative_fidelity=.10,
                   local_edge_nrmse=.05, parity_candidate_period_range=[1.8,2.2]),
        classification='Fidelity to a trained network does not establish an independent physical law',
        completed=[], checkpoint_hashes={})
    def write():
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write()
    shutil.copy2(__file__, out/'extraction_source.py')
    shutil.copy2(ROOT/'pipeline/src/interpretability/thermal_symbolic.py', out/'thermal_symbolic_source.py')
    rows, local_rows, predictions, checks = [], [], [], []
    start = time.perf_counter()
    for seed in args.seeds:
        for arm in manifest['arms']:
            print(f'START symbolic seed={seed} arm={arm}', flush=True)
            checkpoint = run/f'grid48/seed{seed}/{arm}.pth'
            manifest['checkpoint_hashes'][str(checkpoint.relative_to(ROOT))] = sha256(checkpoint)
            model, saved = load_checkpoint(checkpoint); tr = saved['transform']; scale = tr['yield_scale']
            folder = out/f'seed{seed}/{arm}'; folder.mkdir(parents=True)
            zf = 23+(np.arange(512)+.31)/512*48
            zs = 23+(np.arange(257)+.51)/257*48
            zc = 23+(np.arange(1009)+.73)/1009*48
            spec, candidates = fit_global(zf, edge_values(model, zf), zs, edge_values(model, zs))
            (folder/'global_candidates.json').write_text(json.dumps(candidates, indent=2))
            raw = edge_values(model, zc); sr = evaluate(spec, zc)
            teacher, symbolic = scale*np.maximum(raw,0)**2, scale*np.maximum(sr,0)**2
            z = np.arange(23,72); ti = scale*np.maximum(edge_values(model,z),0)**2
            si = scale*np.maximum(evaluate(spec,z),0)**2
            td, sd = d3(ti), d3(si)
            delta = float(np.sqrt(np.mean((td-sd)**2))/max(float(np.sqrt(np.mean(td**2))),1e-12))
            global_score = fidelity(teacher,symbolic)['normalized_rmse']
            integer_score = fidelity(ti,si)['normalized_rmse']
            row = dict(seed=seed, arm=arm, complexity=spec['complexity'], harmonic=spec['harmonic'],
                period=2*np.pi/spec['omega'] if spec['harmonic'] else None,
                global_nrmse=global_score, integer_nrmse=integer_score,
                edge_nrmse=fidelity(raw,sr)['normalized_rmse'], d3_relative_fidelity=delta,
                accepted=bool(global_score<=.05 and integer_score<=.05 and delta<=.10), domain=[23,71])
            row.update({'target_'+k:v for k,v in scores(target, si).items()})
            err = export(folder/'global', spec, tr, row)
            checks.append(dict(seed=seed,arm=arm,scope='global',numpy_export_max_error=err))
            rows.append(row)
            predictions.append(pd.DataFrame(dict(Z=z,seed=seed,arm=arm,native=ti,symbolic=si)))
            pd.DataFrame(rows).to_csv(out/'global_scores.csv', index=False)
            for lo, hi in manifest['local_domains']:
                fit_z = lo+(np.arange(256)+.31)/256*(hi-lo)
                select_z = lo+(np.arange(127)+.51)/127*(hi-lo)
                check_z = lo+(np.arange(503)+.73)/503*(hi-lo)
                ls, alternatives = fit_local(fit_z, edge_values(model,fit_z), select_z, edge_values(model,select_z))
                local_name = f'Z{lo}_{hi}'
                (folder/f'{local_name}_candidates.json').write_text(json.dumps(alternatives,indent=2))
                nr = edge_values(model,check_z)
                fit_error = fidelity(nr,evaluate(ls,check_z))['normalized_rmse']
                integer_z = np.arange(lo,hi+1); ir = edge_values(model,integer_z)
                comp = evaluate(ls,integer_z,oscillation_only=True)
                original, removed, change = native_intervention(ir,comp,scale)
                rms = float(np.sqrt(np.mean(comp**2)))
                before = local_d3(integer_z, original)
                after = local_d3(integer_z, removed)
                ref = target.loc[target.Z.between(lo,hi),'Yield'].to_numpy()
                rd = local_d3(integer_z, ref)
                change_norm = float(np.sqrt(np.mean((before-after)**2)))
                controls = []
                for const in [rms,-rms]:
                    _, yy, _ = native_intervention(ir,np.full_like(ir,const),scale)
                    controls.append(float(np.sqrt(np.mean((before-local_d3(integer_z,yy))**2))))
                period = 2*np.pi/ls['omega'] if ls['harmonic'] else None
                lr = dict(seed=seed,arm=arm,region=local_name,domain=[lo,hi],
                    edge_nrmse=fit_error, complexity=ls['complexity'], period=period,
                    candidate=bool(fit_error<=.05 and period is not None and 1.8<=period<=2.2),
                    native_d3_rms=float(np.sqrt(np.mean(before**2))), removed_d3_rms=float(np.sqrt(np.mean(after**2))),
                    d3_change_rms=change_norm, constant_control_max_d3_change=max(controls),
                    specificity_ratio=change_norm/max(max(controls),1e-12),
                    native_reference_d3_rmse=float(np.sqrt(np.mean((before-rd)**2))),
                    removed_reference_d3_rmse=float(np.sqrt(np.mean((after-rd)**2))))
                null = next(s for s in alternatives if not s['harmonic'])
                lr['null_edge_nrmse'] = fidelity(nr,evaluate(null,check_z))['normalized_rmse']
                (folder/f'{local_name}_intervention.csv').write_text(pd.DataFrame(dict(Z=integer_z,
                    native_raw=ir,component_raw=comp,native=original,without_component=removed,
                    contribution=change,reference=ref)).to_csv(index=False),encoding='utf-8')
                local_rows.append(lr)
                err = export(folder/local_name,ls,tr,lr)
                checks.append(dict(seed=seed,arm=arm,scope=local_name,numpy_export_max_error=err))
            pd.DataFrame(local_rows).to_csv(out/'local_scores.csv',index=False)
            pd.concat(predictions,ignore_index=True).to_csv(out/'integer_predictions.csv',index=False)
            manifest['completed'].append(dict(seed=seed,arm=arm));write()
            print(json.dumps(row),flush=True)
    assert all(sha256(ROOT/p)==h for p,h in manifest['checkpoint_hashes'].items())
    manifest.update(status='complete',elapsed_seconds=time.perf_counter()-start,
                    checkpoint_hashes_unchanged=True)
    write()
    (out/'validation.json').write_text(json.dumps(dict(checks=checks,checkpoint_hashes_unchanged=True),indent=2))
    print(pd.DataFrame(rows).groupby('arm')[['global_nrmse','d3_relative_fidelity','accepted']].mean(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    args=parser.parse_args()
    if Path(args.run_id).name != args.run_id or any(c in args.run_id for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run(args)
