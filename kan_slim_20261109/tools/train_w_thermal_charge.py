"""Paired thermal-only cold/warm experiments; no parity or GEF replay loss."""
from pathlib import Path
from dataclasses import asdict
import argparse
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
from interpretability.thermal_charge import (prepare, encode, make_model, save_checkpoint,
    load_checkpoint, assess, edge_values, scores)
from interpretability.charge_pilot import snapshot, sha256
from interpretability.charge_depth import state_digest, native_graph
from interpretability.charge_adaptation import FitConfig, fit


def run(args):
    out = ROOT/'pipeline/output/interpretability'/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    target, source, training, tr = prepare(ROOT)
    x, gx = encode(target.Z), encode(source.Z)
    y = torch.tensor((target.Yield.to_numpy()/tr['yield_scale'])**.5)[:, None]
    gy = torch.tensor((source.Yield.to_numpy()/tr['yield_scale'])**.5)[:, None]
    target.to_csv(out/'target.csv', index=False)
    source.to_csv(out/'source.csv', index=False)
    np.savez(out/'arrays.npz', x=x.numpy(), y=y.numpy(), gx=gx.numpy(), gy=gy.numpy(), training=training)
    source_cfg = FitConfig(adam_steps=1500, lbfgs_steps=60, lr=.008, lr_min=.0003,
                           sqrt_weight=1., physical_weight=0.)
    target_cfg = FitConfig(adam_steps=1500, lbfgs_steps=80, lr=.005, lr_min=.0002,
                           sqrt_weight=1., physical_weight=0.)
    inputs = [ROOT/'data/235UALL.csv', ROOT/'data/GEF_isomer_merged.csv', ROOT/'data/yield_scaler.pkl']
    inputs += [ROOT/'pipeline/output/interpretability/w_charge_depth_20261019_01'/name
               for name in ['target_charge_data.csv', 'gef_charge_data.csv']]
    manifest = dict(status='running', width=[1, 1], grids=args.grids, k=3, seeds=args.seeds,
        experiment='Thermal-only mass-summed W-style charge yield, matched cold and warm initial states',
        source_config=asdict(source_cfg), target_config=asdict(target_cfg), transform=tr,
        training_points=int(training.sum()), validation_points=int((~training).sum()),
        validation_Z=target.loc[~training, 'Z'].tolist(), source_points=len(source),
        input_features=['Z'], source_replay=False, parity_feature=False, forced_normalization=False,
        primary_grid=48, resolution_control_grid=12,
        resolution_note='48 intervals resolve one charge unit; the 12-interval control tests under-resolution',
        source_selection='clean source training RMSE', target_selection='JENDL validation RMSE including step 0',
        symbolic_protocol=dict(target='native numerical edge, never JENDL labels',
            frequency='free continuous frequency, never fixed pi', global_nrmse_gate=.05,
            d3_relative_fidelity_gate=.10, local_edge_nrmse_gate=.05),
        AZ_extension_gate=dict(validation_nrmse=.10, d3_relative_rmse=.20,
            symbolic_global_nrmse=.05, symbolic_d3_relative_rmse=.10,
            minimum_replicates_passing=2,
            note='Network and formula must jointly pass on at least two seeds; validation is not an independent test'),
        limitations=['Only eight target validation charges, reused for selection',
            'Fine single-edge grid has 53 numerical parameters for 41 target training observations',
            'Continuous charge curves are network interpolation, not observations at fractional nuclear charge',
            'Global raw-yield D3 is a diagnostic, not a direct pairing energy or causal mechanism'],
        inputs={str(p.relative_to(ROOT)): sha256(p) for p in inputs}, completed=[], pairs=[])
    def write():
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write()
    snap = out/'source_snapshot'; snap.mkdir()
    for p in [Path(__file__), ROOT/'pipeline/src/interpretability/thermal_charge.py',
              ROOT/'pipeline/src/interpretability/charge_adaptation.py']:
        shutil.copy2(p, snap/p.name)
    rows, predictions, histories, checks = [], [], [], []
    def record(model, grid, seed, arm, info):
        score, values = assess(model, target, tr)
        score.update(grid=grid, seed=seed, arm=arm, **info)
        rows.append(score)
        predictions.append(target.assign(prediction=values, grid=grid, seed=seed, arm=arm))
        pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
        pd.concat(predictions, ignore_index=True).to_csv(out/'predictions.csv', index=False)
        return score
    try:
        for grid in args.grids:
            for seed in args.seeds:
                folder = out/f'grid{grid}/seed{seed}'; folder.mkdir(parents=True)
                model = make_model(grid, seed)
                initial = snapshot(model)
                initial_hash = state_digest(initial)
                save_checkpoint(folder/'initial.pth', model, tr, dict(state_hash=initial_hash))
                for arm in ['cold', 'source', 'warm']:
                    if arm in ('cold', 'source'):
                        model.load_state_dict(initial)
                        assert state_digest(snapshot(model)) == initial_hash
                    start_hash = state_digest(snapshot(model))
                    save_checkpoint(folder/f'{arm}_start.pth', model, tr, dict(state_hash=start_hash))
                    print(f'START grid={grid} seed={seed} arm={arm}', flush=True)
                    hist = []
                    info, last = fit(model, gx if arm == 'source' else x, gy if arm == 'source' else y,
                        np.ones(len(source), bool) if arm == 'source' else training, tr,
                        source_cfg if arm == 'source' else target_cfg,
                        monitor='training' if arm == 'source' else 'validation', history=hist)
                    info.pop('config')
                    info['selected_equals_start'] = state_digest(snapshot(model)) == start_hash
                    score = record(model, grid, seed, arm, info)
                    save_checkpoint(folder/f'{arm}.pth', model, tr, score)
                    selected = snapshot(model)
                    model.load_state_dict(last)
                    save_checkpoint(folder/f'{arm}_last.pth', model, tr, dict(stage='last_not_selected'))
                    model.load_state_dict(selected)
                    restored, _ = load_checkpoint(folder/f'{arm}.pth')
                    probe = encode(np.linspace(23, 71, 1001))
                    with torch.no_grad():
                        actual = model(probe)[:, 0]
                        torch.testing.assert_close(actual, restored(probe)[:, 0], atol=0, rtol=0)
                        err = float((actual-native_graph(model, probe)).abs().max())
                    np.testing.assert_allclose(edge_values(model, np.linspace(23, 71, 1001)), actual.numpy(), atol=1e-13)
                    checks.append(dict(grid=grid, seed=seed, arm=arm, graph_max_error=err,
                        reload_max_error=0., finite=bool(torch.isfinite(actual).all())))
                    history = pd.DataFrame(hist).assign(grid=grid, seed=seed, arm=arm)
                    history.to_csv(folder/f'{arm}_history.csv', index=False)
                    histories.append(history)
                    pd.concat(histories, ignore_index=True).to_csv(out/'training_history.csv', index=False)
                    manifest['completed'].append(dict(grid=grid, seed=seed, arm=arm))
                    write()
                    print(json.dumps({k: score[k] for k in ['grid','seed','arm','best_step','train_rmse',
                        'validation_rmse','validation_nrmse','d3_relative_rmse']}), flush=True)
                manifest['pairs'].append(dict(grid=grid, seed=seed, initial_state_hash=initial_hash,
                    source_and_cold_initial_identical=True,
                    warm_start_equals_selected_source=True))
        assert all(sha256(ROOT/p) == h for p, h in manifest['inputs'].items())
        pd.DataFrame(rows).groupby(['grid','arm'])[['train_rmse','validation_rmse','validation_nrmse',
            'all_nrmse','d3_relative_rmse','total_relative_error']].agg(['mean','std']).to_csv(out/'summary.csv')
        manifest.update(status='complete', elapsed_seconds=time.perf_counter()-start,
                        input_hashes_unchanged=True, reference_GEF_scores=scores(target, source.Yield.to_numpy()))
        (out/'validation.json').write_text(json.dumps(dict(model_checks=checks,
            input_hashes_unchanged=True, checkpoints={str(p.relative_to(out)): sha256(p) for p in out.rglob('*.pth')}), indent=2))
        write()
        print(pd.DataFrame(rows).groupby(['grid','arm'])[['validation_rmse','validation_nrmse','d3_relative_rmse']].mean(), flush=True)
    except Exception as e:
        manifest.update(status='failed', error=repr(e)); write(); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--grids', type=int, nargs='+', default=[12,48])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1,2,3])
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or any(c in args.run_id for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args)
