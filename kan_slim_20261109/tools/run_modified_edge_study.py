"""Bounded GEF edge-transfer trial with all 147 target labels and attribution."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from interpretability.modified_edges import (NumericalSource, compile_exact, EdgeCore,
    AnchoredModel, encode, tensor, save_model, load_model, export_standalone)
from interpretability.elementary_guided import fit
from interpretability.gef_guided import metrics, diagnostics
from interpretability.charge_depth import native_samples
from interpretability.symbolic import fit_univariate, evaluate, fidelity
from run_elementary_full_data_study import prepare


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def grid(energies, zs=np.arange(23, 72)):
    e, z = np.meshgrid(energies, zs, indexing='ij')
    return pd.DataFrame(dict(E=e.ravel(), Z=z.ravel()))


def predict(model, frame):
    with torch.no_grad():
        return model(tensor(frame[['Z', 'E']].to_numpy())).numpy()


def source_data():
    path = ROOT/'data/GEF_isomer_merged.csv'
    raw = pd.read_csv(path, float_precision='round_trip').rename(columns={'State': 'E'})
    for c in ['Z', 'A', 'E']:
        raw[c] = joblib.load(ROOT/f'data/standard_scaler{c}.pkl').inverse_transform(raw[[c]].to_numpy()).ravel()
        if c != 'E':
            np.testing.assert_allclose(raw[c], raw[c].round(), atol=1e-4, rtol=0)
            raw[c] = raw[c].round().astype(int)
    raw['Yield'] = joblib.load(ROOT/'data/yield_scaler.pkl').inverse_transform(raw[['Yield']].to_numpy()).ravel()
    result = raw.groupby(['E', 'Z'], as_index=False).Yield.sum()
    old = pd.read_csv(ROOT/'pipeline/output/interpretability/gef_guided_study_20261019_01/source.csv')
    np.testing.assert_allclose(result[['E', 'Z', 'Yield']], old[['E', 'Z', 'Yield']], atol=1e-7, rtol=1e-8)
    assert len(result) == 441 and result.E.nunique() == 9
    return result


class NativeAnchored(nn.Module):
    def __init__(self, source, anchor):
        super().__init__()
        self.baseline, self.energy = copy.deepcopy(source), copy.deepcopy(source)
        self.anchor = anchor
        self.scale = source.scale

    def components(self, ze):
        reference = torch.stack([ze[:, 0], torch.full_like(ze[:, 1], self.anchor)], -1)
        return self.baseline.raw(reference), self.energy.raw(ze)-self.energy.raw(reference)

    def forward(self, ze):
        b, d = self.components(ze)
        return self.scale*torch.nn.functional.softplus(b+d)


def compact_probe(source, frame, folder):
    """Restricted-library pilot, explicitly NOT an open expression-tree search."""
    folder.mkdir()
    samples, ranges = native_samples(source.core, encode(tensor(frame[['Z', 'E']].to_numpy())), n=241)
    affines = __import__('interpretability.charge_depth', fromlist=['folded_affines']).folded_affines(source.core)
    specs, rows = {}, []
    for r in samples:
        select = np.arange(len(r['x'])) % 3 == 1
        y = r['y']*affines[r['layer']]['scale'][r['output']]
        s, candidates = fit_univariate(r['x'][~select], y[~select], r['x'][select], y[select],
            max_degree=5, max_frequency=80., gaussian_terms=1, harmonic_with_gaussian=True,
            max_condition_number=1e10, max_component_ratio=100.)
        specs[r['key']] = s
        rows.append(dict(key=r['key'], kind=s['kind'], constants=s['complexity'],
                         selection_nrmse=s['selection']['normalized_rmse']))
        write_json(folder/(r['key']+'.json'), candidates)
    def evaluate_graph(f):
        h = encode(tensor(f[['Z', 'E']].to_numpy())).numpy()
        for l, (ni, no) in enumerate(zip([2, 4, 2], [4, 2, 1])):
            h = np.stack([sum(evaluate(specs[f'L{l}_I{i}_O{j}'], h[:, i]) for i in range(ni))
                          for j in range(no)], -1)+np.asarray(affines[l]['bias'])
        return source.scale*np.logaddexp(0., h[:, 0])
    dense = grid(np.linspace(0., 14., 141))
    py = predict(source, dense).reshape(141, 49)
    sy = evaluate_graph(dense).reshape(141, 49)
    d3 = lambda y: y[:, :-3]-3*y[:, 1:-2]+3*y[:, 2:-1]-y[:, 3:]
    checks = fidelity(py.ravel(), sy.ravel())
    checks['max_energy_slice_nrmse'] = float(np.max(np.sqrt(np.mean((sy-py)**2, 1))/np.maximum(py.std(1), .01)))
    checks['energy_curve_nrmse'] = [float(np.sqrt(np.mean((sy[:, z-23]-py[:, z-23])**2))/max(py[:, z-23].std(), .02*py.max()))
                                     for z in [38, 40, 46, 50, 54, 56]]
    checks['d3_relative_error'] = float(np.sqrt(np.mean((d3(sy)-d3(py))**2))/max(np.sqrt(np.mean(d3(py)**2)), .01))
    checks['accepted'] = bool(np.isfinite(sy).all() and max(checks['normalized_rmse'], checks['max_energy_slice_nrmse'],
        *checks['energy_curve_nrmse']) <= .05 and checks['d3_relative_error'] <= .10)
    checks['interpretation'] = 'Restricted function-family compression; not autonomous open-grammar physical discovery.'
    write_json(folder/'fidelity.json', checks)
    write_json(folder/'formula.json', dict(edges=specs, affines=affines, scale=source.scale))
    write_json(folder/'native_ranges.json', ranges)
    pd.DataFrame(rows).to_csv(folder/'edge_summary.csv', index=False)
    dense.assign(teacher=py.ravel(), symbolic=sy.ravel()).to_csv(folder/'predictions.csv', index=False)
    print('COMPACT '+json.dumps(checks), flush=True)
    return checks


def train(model, frame, folder, args, label, source=False):
    folder.mkdir(parents=True, exist_ok=True)
    callback = lambda row: print(json.dumps(dict(label=label, **row)), flush=True)
    info, history, last = fit(model, frame, np.ones(len(frame), bool), steps=args.steps,
        lbfgs=args.lbfgs, progress=callback)
    pd.DataFrame(history).to_csv(folder/'history_baseline.csv', index=False)
    baseline = dict(info, **metrics(frame, predict(model, frame), {'fit': np.ones(len(frame), bool)}))
    torch.save(model.state_dict(), folder/'baseline.pth')
    if args.refine_steps and not source:
        info, history, last = fit(model, frame, np.ones(len(frame), bool), steps=args.refine_steps,
            lbfgs=args.refine_lbfgs, lr=.003, eta_min=.0001, progress=callback)
    pd.DataFrame(history).to_csv(folder/'history.csv', index=False)
    torch.save(last, folder/'last_state.pth')
    return info, baseline


def run(args):
    out = ROOT/'pipeline/output/interpretability'/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    target, inputs, provenance = prepare()
    source_frame = source_data()
    target.to_csv(out/'target.csv', index=False)
    source_frame.to_csv(out/'source.csv', index=False)
    inputs['data/GEF_isomer_merged.csv'] = sha(ROOT/'data/GEF_isomer_merged.csv')
    manifest = dict(status='running', seeds=args.seeds, anchor=args.anchor, target_rows=147,
        source_rows=441, target_holdout=0, source_grids=args.grids, width_per_branch=[2, 4, 2, 1],
        trainable_target_parameters=122, provenance=provenance, inputs=inputs,
        optimizer=dict(steps=args.steps, lbfgs=args.lbfgs, refine_steps=args.refine_steps, refine_lbfgs=args.refine_lbfgs),
        arms={'tanh_none':['tanh','tanh'], 'relu_none':['relu','relu'], 'baseline_only':['modified','tanh'],
              'energy_only':['tanh','modified'], 'both':['modified','modified'], 'numerical_finetune':'larger-capacity reference'},
        definition='Y=20*softplus(B(Z,E*)+D(Z,E)-D(Z,E*)); attribution is in the inverse-softplus coordinate',
        modified_edge='a*f_GEF(b*x+c) with frozen exact piecewise cubic+SiLU source function; node biases trainable',
        source_selection='all 441 source labels; no independent source-energy validation in the primary run',
        target_selection='full 147-label point loss only, no GEF penalty or replay',
        compact_symbolic='separate restricted-family attempt; never silently substituted after fidelity failure',
        limitations=['GEF agreement is source retention, not physical interpolation truth',
                     'affine-adapter models transfer both function shapes and a source-informed initialization',
                     '122 trainable parameters excludes frozen source constants, all reported separately',
                     'anchor convention and two-branch architecture are imposed generic experimental structure',
                     'no independent intermediate-energy target labels; no target holdout or post-normalization'], completed=[])
    write = lambda: write_json(out/'manifest.json', manifest)
    snap = out/'code'; snap.mkdir()
    paths = [Path(__file__), ROOT/'pipeline/src/interpretability/modified_edges.py',
             ROOT/'pipeline/src/interpretability/elementary_guided.py', ROOT/'pipeline/src/interpretability/charge_depth.py',
             ROOT/'pipeline/src/interpretability/symbolic.py', ROOT/'tools/run_elementary_full_data_study.py']
    for p in paths:
        shutil.copy2(p, snap/p.name)
    manifest['code_hashes'] = {str(p.relative_to(ROOT)):sha(p) for p in paths}; write()
    scores, predictions, slices, dense_predictions, diagnostic_rows, source_scores, checks = [], [], [], [], [], [], []
    try:
        for seed in args.seeds:
            sfolder = out/f'seed{seed}'/'source'
            source = NumericalSource(seed, args.grids)
            source_info, _ = train(source, source_frame, sfolder, args, f's{seed}/source', source=True)
            torch.save(dict(config=source.config, state=source.state_dict(), metadata=source_info), sfolder/'selected.pth')
            source_prediction = predict(source, source_frame)
            sm = dict(seed=seed, **source_info, **metrics(source_frame, source_prediction, {'fit':np.ones(441,bool)}))
            source_scores.append(sm)
            source_frame.assign(prediction=source_prediction).to_csv(sfolder/'predictions.csv', index=False)
            print('SOURCE '+json.dumps(sm), flush=True)
            formula = compile_exact(source); write_json(sfolder/'exact_edges.json', formula)
            exact = AnchoredModel('modified', 'modified', seed, formula, args.anchor)
            check_frame = grid(np.linspace(0, 14, 71))
            yp, ep = predict(source, check_frame), predict(exact, check_frame)
            error = float(np.max(abs(yp-ep)))
            assert error < 1e-8
            source_check = dict(seed=seed, exact_max_absolute_error=error,
                numeric_trainable_constants=sum(p.numel() for p in source.parameters() if p.requires_grad),
                expanded_frozen_polynomial_numbers=sum(np.asarray(l['coefficients']).size+np.asarray(l['base']).size for l in formula['layers']))
            write_json(sfolder/'replacement_audit.json', source_check)
            if not args.skip_compact:
                source_check['compact'] = compact_probe(source, source_frame, sfolder/'compact')
            checks.append(source_check)
            source_slice = grid(np.arange(0,15,2)); source_slice['prediction'] = predict(source, source_slice)
            source_slice.assign(seed=seed,arm='source').to_csv(sfolder/'energy_slices.csv', index=False)
            arms = list(manifest['arms']) if not args.source_only else []
            for arm in arms:
                folder = out/f'seed{seed}'/arm
                folder.mkdir(parents=True)
                if arm == 'numerical_finetune':
                    model = NativeAnchored(source, args.anchor)
                else:
                    b, d = manifest['arms'][arm]
                    model = AnchoredModel(b, d, seed, formula, args.anchor)
                    assert sum(p.numel() for p in model.parameters()) == 122
                initial = copy.deepcopy(model.state_dict())
                torch.save(initial, folder/'initial.pth')
                initial_prediction = predict(model, target)
                target.assign(prediction=initial_prediction).to_csv(folder/'initial_predictions.csv', index=False)
                info, baseline = train(model, target, folder, args, f's{seed}/{arm}')
                p = predict(model, target)
                row = dict(seed=seed, arm=arm, **info, **metrics(target, p, {'fit':np.ones(147,bool)}),
                    baseline_rmse=baseline['fit_rmse'], initial_rmse=float(np.sqrt(np.mean((initial_prediction-target.Yield)**2))),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
                scores.append(row)
                if arm == 'numerical_finetune':
                    torch.save(dict(state=model.state_dict(), source_config=source.config, anchor=args.anchor, metadata=row), folder/'selected.pth')
                    loaded = NativeAnchored(NumericalSource(**source.config), args.anchor)
                    loaded.load_state_dict(torch.load(folder/'selected.pth', weights_only=False)['state'])
                else:
                    save_model(folder/'selected.pth', model, row)
                    loaded, _ = load_model(folder/'selected.pth')
                    export_standalone(folder, model.export())
                    spec = importlib.util.spec_from_file_location('trial_export', folder/'formula_numpy.py')
                    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
                    q = module.yield_ze(check_frame.Z.to_numpy(), check_frame.E.to_numpy())
                    np.testing.assert_allclose(q, predict(model, check_frame), atol=1e-8, rtol=1e-9)
                    frozen = ['knots', 'coefficients', 'base']
                    for key, value in initial.items():
                        if any(key.endswith('.'+v) for v in frozen):
                            assert torch.equal(value, model.state_dict()[key])
                np.testing.assert_array_equal(p, predict(loaded, target))
                predictions.append(target.assign(seed=seed, arm=arm, prediction=p))
                diagnostic_rows.extend(dict(seed=seed, arm=arm, **d) for d in diagnostics(target, p))
                for mode, energies in [('slices', np.arange(0,15,2)), ('dense', np.linspace(0,14,141))]:
                    frame = grid(energies); frame['prediction'] = predict(model, frame)
                    with torch.no_grad():
                        b, d = model.components(tensor(frame[['Z','E']].to_numpy()))
                    frame['baseline_latent'], frame['energy_latent'] = b.numpy(), d.numpy()
                    frame = frame.assign(seed=seed, arm=arm)
                    (slices if mode == 'slices' else dense_predictions).append(frame)
                pd.DataFrame(scores).to_csv(out/'metrics.csv', index=False)
                manifest['completed'].append(dict(seed=seed, arm=arm)); write()
                print('TARGET '+json.dumps(row), flush=True)
            pd.DataFrame(source_scores).to_csv(out/'source_metrics.csv', index=False)
        if scores:
            pd.concat(predictions).to_csv(out/'target_predictions.csv', index=False)
            pd.concat(slices).to_csv(out/'energy_slices.csv', index=False)
            pd.concat(dense_predictions).to_csv(out/'dense_predictions.csv', index=False)
            pd.DataFrame(diagnostic_rows).to_csv(out/'target_diagnostics.csv', index=False)
        assert all(sha(ROOT/p) == h for p,h in manifest['inputs'].items())
        assert all(sha(ROOT/p) == h for p,h in manifest['code_hashes'].items())
        write_json(out/'audit.json', dict(status='complete', source_checks=checks,
            exact_reload=True, numpy_exports_checked=not args.source_only, frozen_source_coefficients_unchanged=True,
            all_147_target_labels=True, no_target_holdout=True, input_and_code_hashes_unchanged=True))
        manifest.update(status='complete', elapsed_seconds=time.perf_counter()-start); write()
        print('COMPLETE '+str(out), flush=True)
    except Exception as error:
        manifest.update(status='failed', error=repr(error)); write(); raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[1,2,3])
    p.add_argument('--grids', type=int, nargs=3, default=[24,5,5])
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--lbfgs', type=int, default=60)
    p.add_argument('--refine-steps', type=int, default=3000)
    p.add_argument('--refine-lbfgs', type=int, default=60)
    p.add_argument('--anchor', type=float, default=14.)
    p.add_argument('--source-only', action='store_true')
    p.add_argument('--skip-compact', action='store_true')
    a = p.parse_args()
    if Path(a.run_id).name != a.run_id or any(c in a.run_id for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    run(a)
