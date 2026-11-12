"""Bounded simple-edge symbolic comparison of the preselected seed-1 models."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from interpretability.charge_depth import (load_checkpoint, encode, native_samples, folded_affines,
    AnalyticDepthKAN, evaluate_formula, export_standalone)
from interpretability.charge_pilot import predict, sha256
from interpretability.symbolic import fit_univariate, fidelity, evaluate


def extract(checkpoint, folder, steps):
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    model, saved = load_checkpoint(checkpoint)
    tr = saved['transform']
    e0, e1 = tr['lower'][1], tr['upper'][1]
    # Shifted energy grids are disjoint. Every symbolization target is a
    # query to the frozen numerical network, never a reference yield label.
    cal_e = e0+(np.arange(71)+.31)/71*(e1-e0)
    check_e = e0+(np.arange(139)+.73)/139*(e1-e0)
    zs = np.arange(23, 72)
    cal = pd.MultiIndex.from_product([cal_e, zs], names=['E', 'Z']).to_frame(index=False)
    check = pd.MultiIndex.from_product([check_e, zs], names=['E', 'Z']).to_frame(index=False)
    cx, vx = encode(cal, tr), encode(check, tr)
    ty, tf = predict(model, cx, tr)
    vy, vf = predict(model, vx, tr)
    records, ranges = native_samples(model, cx, n=241)
    manifest = dict(status='running', checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                    width=list(model.width_in), seed=1, teacher_only=True, joint_steps=steps,
                    grammar='polynomial degree <= 3, or affine background plus one harmonic/Gaussian/tanh/Lorentzian',
                    residual_terms=0, gaussian_terms=1, complexity_weight=.001,
                    calibration_points=len(cal), assessment_points=len(check),
                    energy_sections=[38, 40, 46, 50, 54, 56], fidelity_threshold=.05)
    def write():
        (folder/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write()
    try:
        specs, edge_rows = {}, []
        for r in records:
            idx = np.arange(len(r['x']))
            fit, select, hold = idx % 4 < 2, idx % 4 == 2, idx % 4 == 3
            if np.ptp(r['x']) <= 1e-12:
                spec = dict(kind='polynomial', degree=0, parameters=[], coefficients=[float(np.mean(r['y']))],
                            center=float(r['x'][0]), scale=1., complexity=1)
                candidates = [spec]
            else:
                spec, candidates = fit_univariate(r['x'][fit], r['y'][fit], r['x'][select], r['y'][select],
                    max_degree=3, max_frequency=80., complexity_weight=.001, background_degree=1,
                    gaussian_terms=1, harmonic_with_gaussian=False, max_condition_number=1e10, max_component_ratio=100.)
            specs[r['key']] = spec
            score = fidelity(r['y'][hold], evaluate(spec, r['x'][hold]))
            edge_rows.append(dict(edge=r['key'], layer=r['layer'], kind=spec['kind'], complexity=spec['complexity'],
                                  initial_nrmse=score['normalized_rmse'], initial_rmse=score['rmse']))
            (folder/f'{r["key"]}_candidates.json').write_text(json.dumps(candidates, indent=2), encoding='utf-8')
        analytic = AnalyticDepthKAN(model.width_in, specs, folded_affines(model))
        (folder/'formula_initial.json').write_text(json.dumps(analytic.export(tr), indent=2), encoding='utf-8')
        raw_target = torch.tensor(tf)
        yield_target = torch.tensor(ty)
        global_scale = max(float(np.std(ty)), 1e-8)
        # Normalize by the change along energy at each Z, with an explicit
        # floor for near-constant/tail curves instead of division by zero.
        scales = np.maximum(np.std(ty.reshape(71, 49), axis=0), .05*global_scale)
        weights = torch.tensor(np.tile(scales, 71))
        edge_cal = {}
        for r in records:
            fit = np.arange(len(r['x'])) % 4 < 2
            edge_cal[r['key']] = (torch.tensor(r['x'][fit]), torch.tensor(r['y'][fit]),
                                  max(float(np.std(r['y'][fit])), .05))
        raw_scale = max(float(np.std(tf)), .05)
        def objective():
            raw = analytic(cx)
            physical = tr['yield_scale']*raw.clamp_min(0)**(1/tr['power'])
            loss = torch.mean(((raw-raw_target)/raw_scale)**2)+torch.mean(((physical-yield_target)/weights)**2)
            edge_loss = sum(torch.mean(((analytic.edges[key](xx)-yy)/scale)**2)
                            for key, (xx, yy, scale) in edge_cal.items())/len(edge_cal)
            return loss+.01*edge_loss
        best, best_loss, history = None, float('inf'), []
        def keep(step):
            nonlocal best, best_loss
            with torch.no_grad():
                value = float(objective())
            history.append(dict(step=step, teacher_objective=value))
            if np.isfinite(value) and value < best_loss:
                best_loss = value
                best = {k: v.detach().clone() for k, v in analytic.state_dict().items()}
        keep(0)
        if best is None:
            raise FloatingPointError('Nonfinite initial formula')
        opt = torch.optim.Adam(analytic.parameters(), lr=.001)
        for step in range(1, steps+1):
            opt.zero_grad()
            loss = objective()
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(analytic.parameters(), 3.)
            opt.step()
            for edge in analytic.edges.values():
                edge.project()
            if step % 20 == 0 or step == steps:
                keep(step)
        analytic.load_state_dict(best)
        opt = torch.optim.LBFGS(analytic.parameters(), lr=.3, max_iter=10, history_size=20, line_search_fn='strong_wolfe')
        for step in range(20):
            def closure():
                opt.zero_grad()
                loss = objective()
                loss.backward()
                return loss
            opt.step(closure)
            for edge in analytic.edges.values():
                edge.project()
            keep(steps+step+1)
        analytic.load_state_dict(best)
        formula = analytic.export(tr)
        export_standalone(folder, formula)
        prediction = evaluate_formula(formula, check.Z, check.E)
        score = fidelity(vy, prediction)
        with torch.no_grad():
            direct = tr['yield_scale']*analytic(vx).clamp_min(0).numpy()**(1/tr['power'])
        np.testing.assert_allclose(prediction, direct, rtol=1e-11, atol=1e-11)
        spec = importlib.util.spec_from_file_location('standalone_depth', folder/'formula_numpy.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        exported = module.yield_ze(check.Z, check.E)
        np.testing.assert_allclose(prediction, exported, rtol=1e-12, atol=1e-12)
        section_scores = []
        for z in manifest['energy_sections']:
            mask = check.Z.eq(z).to_numpy()
            s = fidelity(vy[mask], prediction[mask])
            s.update(Z=z, accepted=bool(s['n_valid'] == s['n'] and s['normalized_rmse'] <= .05))
            section_scores.append(s)
        for r, row in zip(records, edge_rows):
            hold = np.arange(len(r['x'])) % 4 == 3
            s = fidelity(r['y'][hold], evaluate(formula['edges'][r['key']], r['x'][hold]))
            row['final_nrmse'] = s['normalized_rmse']
        pd.DataFrame(edge_rows).to_csv(folder/'edge_fits.csv', index=False)
        pd.DataFrame(history).to_csv(folder/'joint_history.csv', index=False)
        pd.DataFrame(ranges).to_csv(folder/'activation_ranges.csv', index=False)
        cal.to_csv(folder/'calibration_coordinates.csv', index=False)
        result = check.assign(teacher=vy, formula=prediction)
        result.to_csv(folder/'assessment_predictions.csv', index=False)
        pd.DataFrame(section_scores).to_csv(folder/'energy_section_scores.csv', index=False)
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.1), sharex=True)
        for ax, s in zip(axes.flat, section_scores):
            r = result[result.Z == s['Z']]
            ax.plot(r.E, r.teacher, color='#283b50', label='Numerical KAN')
            ax.plot(r.E, r.formula, '--', color='#cf5c35', label='Elementary formula')
            ax.set_title(f'Z={s["Z"]}; energy NRMSE={s["normalized_rmse"]:.1%}')
            ax.grid(alpha=.15)
        for ax in axes[-1]:
            ax.set_xlabel('E / MeV')
        for ax in axes[:, 0]:
            ax.set_ylabel('Charge yield')
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'Full graph substitution: {model.width_in} | {checkpoint.parent.name} | seed 1')
        fig.tight_layout(rect=(0, 0, 1, .95))
        for ext in ['png', 'svg']:
            fig.savefig(folder/f'formula_energy_comparison.{ext}', dpi=180)
        plt.close(fig)
        # Plot all native edges against the fitted functions; rows are grouped
        # by layer and titles retain the exact computational-graph identity.
        fig, axes = plt.subplots(3, 6, figsize=(16, 7.8))
        for ax, r in zip(axes.flat, records):
            ax.plot(r['x'], r['y'], color='#283b50', lw=1.1)
            ax.plot(r['x'], evaluate(formula['edges'][r['key']], r['x']), '--', color='#cf5c35', lw=1.)
            ax.set_title(r['key']+' / '+specs[r['key']]['kind'], fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=.15)
        fig.suptitle('Native edge (solid) and symbolic edge (dashed), after whole-graph calibration')
        fig.tight_layout(rect=(0, 0, 1, .96))
        fig.savefig(folder/'edge_formulas.png', dpi=180)
        plt.close(fig)
        manifest.update(status='complete', global_teacher_fidelity=score, section_scores=section_scores,
                        fitted_constants=sum(p.numel() for p in analytic.parameters()),
                        edge_constants=sum(s['complexity'] for s in specs.values()),
                        initial_edges_below_5pct=sum(r['initial_nrmse'] <= .05 for r in edge_rows),
                        final_edges_below_5pct=sum(r['final_nrmse'] <= .05 for r in edge_rows),
                        accepted=bool(score['n_valid'] == score['n'] and score['normalized_rmse'] <= .05
                                      and all(s['accepted'] for s in section_scores)),
                        export_max_error=float(np.max(abs(exported-direct))),
                        elapsed_seconds=time.perf_counter()-start,
                        checkpoint_unchanged=(sha256(checkpoint) == manifest['checkpoint_sha256']))
        assert manifest['checkpoint_unchanged']
        write()
        print(json.dumps(dict(folder=str(folder), fidelity=score, constants=manifest['fitted_constants'], accepted=manifest['accepted'])), flush=True)
    except Exception as error:
        manifest.update(status='failed', error=repr(error))
        write()
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-run', default='w_charge_depth_20261019_01')
    p.add_argument('--joint-steps', type=int, default=600)
    args = p.parse_args()
    if Path(args.training_run).name != args.training_run or any(c in args.training_run for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(2)
    src = ROOT/'pipeline/output/interpretability'/args.training_run
    assert json.loads((src/'manifest.json').read_text())['status'] == 'complete'
    out = src/'symbolic_seed1'
    out.mkdir(exist_ok=False)
    for path in [Path(__file__), ROOT/'pipeline/src/interpretability/charge_depth.py', ROOT/'pipeline/src/interpretability/charge_formula.py', ROOT/'pipeline/src/interpretability/symbolic.py']:
        shutil.copy2(path, out/path.name)
    for arch in ['shallow', 'deep']:
        for arm in ['scratch', 'gef']:
            extract(src/'seed1'/arch/arm/'selected.pth', out/arch/arm, args.joint_steps)
