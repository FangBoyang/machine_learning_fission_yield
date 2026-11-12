"""Predeclared W charge adaptation ablations on the unchanged two-hidden-layer graph."""
from pathlib import Path
from dataclasses import asdict, replace
import argparse
import hashlib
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
from interpretability.charge_pilot import prepare_arrays, predict, snapshot, sha256
from interpretability.charge_depth import make_model, load_checkpoint, save_checkpoint, encode, metrics, state_digest
from interpretability.charge_adaptation import FitConfig, EnergyConstraint, fit, spline_penalty


def run(args):
    previous = ROOT/'pipeline/output/interpretability/w_charge_depth_20261019_01'
    out = ROOT/'pipeline/output/interpretability'/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    frame = pd.read_csv(previous/'target_charge_data.csv', float_precision='round_trip')
    gef = pd.read_csv(previous/'gef_charge_data.csv', float_precision='round_trip')
    # Reuse the exact historical tensors: CSV parser roundoff must not change
    # this paired comparison's training inputs or transformed labels.
    frozen = np.load(previous/'frozen_target_arrays.npz')
    x, y = torch.tensor(frozen['x']), torch.tensor(frozen['y'])
    training = frozen['training']
    prev_manifest = json.loads((previous/'manifest.json').read_text())
    transform = prev_manifest['transform']
    gx = encode(gef, transform)
    gy = torch.tensor((gef.Yield.to_numpy()/transform['yield_scale'])**transform['power'])[:, None]
    energy = EnergyConstraint(gx, gef, transform)
    frozen_hash = hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()+training.tobytes()).hexdigest()
    assert frozen_hash == prev_manifest['frozen_target_hash']
    frame.to_csv(out/'target_charge_data.csv', index=False)
    gef.to_csv(out/'gef_charge_data.csv', index=False)
    shutil.copy2(previous/'frozen_target_arrays.npz', out/'frozen_target_arrays.npz')
    standard = FitConfig()
    energy_config = replace(standard, energy_weight=.02)
    simple_config = replace(energy_config, spline_weight=1e-5)
    configs = dict(slow_sqrt=replace(standard, sqrt_weight=1., physical_weight=0.),
                   mixed=standard, energy=energy_config, simple=simple_config,
                   extended=simple_config, noisy=simple_config,
                   identity_plain=energy_config, identity_simple=simple_config)
    continuation = FitConfig(adam_steps=1000, lbfgs_steps=100, lr=.001, lr_min=.0001,
                             sqrt_weight=1., physical_weight=0.)
    identity = replace(continuation, adam_steps=2000, lbfgs_steps=150, lr=.008, lr_min=.0005)
    manifest = dict(status='running', seeds=args.seeds, width=[2, 4, 2, 1], grid=5, k=3,
                    previous_run=previous.name, frozen_target_hash=frozen_hash, transform=transform,
                    target_samples=len(frame), train_samples=int(training.sum()), validation_samples=int((~training).sum()),
                    source_samples=len(gef), arms={k: asdict(v) for k, v in configs.items()},
                    source_continuation=asdict(continuation), identity_source=asdict(identity),
                    energy_constraint='GEF Y(Z,E)-Y(Z,E_min), per-Z std_E floor=0.05*yield_scale, lambda=0.02',
                    simplicity='mean over layers of L1 effective spline coefficients plus 0.25 L1 second coefficient differences',
                    noise='independent 2% relative Gaussian at each Adam step, clamp nonnegative; subsequent clean LBFGS',
                    selection='physical target validation RMSE, step 0 is eligible; source selection by clean source RMSE',
                    grid_policy='fixed uniform; no grid updates, pruning, or parameter-count changes',
                    limitations=['validation reused for model selection; no independent JENDL test',
                                 'source retention scores describe a trained-on theory source, not physical truth',
                                 'new source energy replay is an extra constraint beyond warm initialization',
                                 'synthetic perturbation is not measured GEF uncertainty',
                                 'identity controls start fresh and have a larger source budget than old SiLU'],
                    inputs={str((previous/f).relative_to(ROOT)): sha256(previous/f) for f in
                            ['target_charge_data.csv', 'gef_charge_data.csv', 'frozen_target_arrays.npz']},
                    completed=[], checkpoint_inputs={})
    def write():
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write()
    sources = out/'source_snapshot'
    sources.mkdir()
    for p in [Path(__file__), ROOT/'pipeline/src/interpretability/charge_adaptation.py',
              ROOT/'pipeline/src/interpretability/charge_depth.py']:
        shutil.copy2(p, sources/p.name)
    all_scores, all_predictions, all_histories = [], [], []

    def assess(model, seed, arm, stage, info):
        score, prediction = metrics(model, frame, x, transform)
        gp, _ = predict(model, gx, transform)
        middle = gef.E.between(1, 13).to_numpy()
        gp_pivot = gef.assign(prediction=gp).pivot(index='E', columns='Z', values='prediction').sort_index()
        gt_pivot = gef.pivot(index='E', columns='Z', values='Yield').sort_index()
        delta_error = (gp_pivot-gp_pivot.iloc[0])-(gt_pivot-gt_pivot.iloc[0])
        score.update(seed=seed, arm=arm, stage=stage, base_fun=model.base_fun_name,
                     source_rmse=float(np.sqrt(np.mean((gp-gef.Yield.to_numpy())**2))),
                     intermediate_source_rmse=float(np.sqrt(np.mean((gp[middle]-gef.Yield.to_numpy()[middle])**2))),
                     intermediate_delta_rmse=float(np.sqrt(np.mean(delta_error.loc[delta_error.index.to_series().between(1,13)].to_numpy()**2))),
                     spline_penalty=float(spline_penalty(model).detach()), **info)
        all_scores.append(score)
        all_predictions.append(frame.assign(prediction=prediction, seed=seed, arm=arm, stage=stage))
        pd.DataFrame(all_scores).to_csv(out/'metrics.csv', index=False)
        pd.concat(all_predictions, ignore_index=True).to_csv(out/'predictions.csv', index=False)
        return score

    try:
        for seed in args.seeds:
            path = previous/f'seed{seed}/deep/gef/pretrained.pth'
            manifest['checkpoint_inputs'][str(path.relative_to(ROOT))] = sha256(path)
            base, saved = load_checkpoint(path)
            assert saved['transform'] == transform
            initial_hash = state_digest(snapshot(base))
            assess(base, seed, 'baseline', 'selected', dict(best_step=0))
            for arm, config in configs.items():
                folder = out/f'seed{seed}'/arm
                folder.mkdir(parents=True)
                if arm.startswith('identity'):
                    model = make_model([2,4,2,1], 5, seed, base_fun='identity')
                else:
                    model, _ = load_checkpoint(path)
                    assert state_digest(snapshot(model)) == initial_hash
                source_config = None
                if arm in ('extended', 'noisy'):
                    source_config = replace(continuation, relative_noise=.02 if arm == 'noisy' else 0., noise_seed=1000+seed)
                elif arm.startswith('identity'):
                    source_config = replace(identity, spline_weight=config.spline_weight, noise_seed=1000+seed)
                if source_config:
                    print(f'START seed={seed} arm={arm} source', flush=True)
                    hist = []
                    pre_info, _ = fit(model, gx, gy, np.ones(len(gef), bool), transform, source_config,
                                      monitor='training', history=hist)
                    pre_info.pop('config')
                    score = assess(model, seed, arm, 'pretrained', pre_info)
                    save_checkpoint(folder/'pretrained.pth', model, transform, score)
                    pd.DataFrame(hist).to_csv(folder/'source_history.csv', index=False)
                    all_histories.append(pd.DataFrame(hist).assign(seed=seed, arm=arm, stage='source'))
                target_initial = state_digest(snapshot(model))
                save_checkpoint(folder/'target_initial.pth', model, transform, dict(state_hash=target_initial))
                print(f'START seed={seed} arm={arm} target', flush=True)
                hist = []
                info, final_state = fit(model, x, y, training, transform, config,
                                        energy=energy if config.energy_weight else None, history=hist)
                info.pop('config')
                info['target_checkpoint_equals_initial'] = state_digest(snapshot(model)) == target_initial
                score = assess(model, seed, arm, 'selected', info)
                save_checkpoint(folder/'selected.pth', model, transform, score)
                selected_state = snapshot(model)
                model.load_state_dict(final_state)
                save_checkpoint(folder/'last.pth', model, transform, dict(stage='last_not_selected'))
                model.load_state_dict(selected_state)
                restored, _ = load_checkpoint(folder/'selected.pth')
                torch.testing.assert_close(model(x), restored(x), atol=0, rtol=0)
                pd.DataFrame(hist).to_csv(folder/'target_history.csv', index=False)
                all_histories.append(pd.DataFrame(hist).assign(seed=seed, arm=arm, stage='target'))
                pd.concat(all_histories, ignore_index=True).to_csv(out/'training_history.csv', index=False)
                manifest['completed'].append(dict(seed=seed, arm=arm))
                write()
                print(json.dumps({k:score[k] for k in ['seed','arm','best_step','train_rmse','validation_rmse',
                      'intermediate_source_rmse','intermediate_delta_rmse','target_checkpoint_equals_initial']}), flush=True)
        assert all(sha256(ROOT/p) == h for p,h in {**manifest['inputs'], **manifest['checkpoint_inputs']}.items())
        table = pd.DataFrame(all_scores)
        selected = table[table.stage == 'selected']
        keys = ['train_rmse','validation_rmse','intermediate_source_rmse','intermediate_delta_rmse','d3_rmse','spline_penalty']
        selected.groupby('arm')[keys].agg(['mean','std']).to_csv(out/'summary.csv')
        manifest.update(status='complete', elapsed_seconds=time.perf_counter()-start,
                        input_hashes_unchanged=True, selected_checkpoints=len(args.seeds)*len(configs))
        write()
        print(selected.groupby('arm')[keys].mean().to_string(), flush=True)
    except Exception as e:
        manifest.update(status='failed', error=repr(e))
        write()
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[1,2,3])
    args = p.parse_args()
    if Path(args.run_id).name != args.run_id or any(c in args.run_id for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    run(args)
