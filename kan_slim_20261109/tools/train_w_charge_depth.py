"""Matched depth comparison: [2,6,1] versus [2,4,2,1], scratch and GEF."""
from pathlib import Path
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
from interpretability.charge_pilot import prepare_arrays, aggregate_charge, fit_model, snapshot, predict, sha256
from interpretability.charge_depth import make_model, state_digest, encode, metrics, save_checkpoint, load_checkpoint, structure, native_graph


def run(args):
    out = ROOT/'pipeline/output/interpretability'/args.run_id
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    paths = dict(target=ROOT/'pipeline/output/interpretability/w_charge_pilot_20261018_01/charge_data.csv',
                 gef=ROOT/'pipeline/output/interpretability/quant_20261018_01/predictions/w1_gef_isomer__gef.csv',
                 raw_gef=ROOT/'data/GEF_isomer_merged.csv')
    inputs = {str(p.relative_to(ROOT)): sha256(p) for p in paths.values()}
    frame = pd.read_csv(paths['target'])
    x, y, training, transform = prepare_arrays(frame)
    source = pd.read_csv(paths['gef'])
    np.testing.assert_allclose(source.sort_values('row_id').Yield_ref, pd.read_csv(paths['raw_gef']).Yield, atol=0, rtol=0)
    gef = aggregate_charge(source, source='GEF')
    gx = encode(gef, transform)
    gy = torch.tensor((gef.Yield.to_numpy()/transform['yield_scale'])**transform['power'], dtype=torch.float64)[:, None]
    frame.to_csv(out/'target_charge_data.csv', index=False)
    gef.to_csv(out/'gef_charge_data.csv', index=False)
    frozen_hash = hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()+training.tobytes()).hexdigest()
    np.savez(out/'frozen_target_arrays.npz', x=x.numpy(), y=y.numpy(), training=training)
    source_folder = out/'source_snapshot'
    source_folder.mkdir()
    for p in [Path(__file__), ROOT/'pipeline/src/interpretability/charge_depth.py', ROOT/'pipeline/src/interpretability/charge_pilot.py']:
        shutil.copy2(p, source_folder/p.name)
    architectures = dict(shallow=[2, 6, 1], deep=[2, 4, 2, 1])
    manifest = dict(status='running', experiment='two hidden layers versus one, matched numerical parameter count',
                    architectures=architectures, grid=args.grid, k=3, seeds=args.seeds, inputs=inputs,
                    transform=transform, frozen_target_hash=frozen_hash, target_samples=len(frame),
                    training_samples=int(training.sum()), validation_samples=int((~training).sum()),
                    gef_samples=len(gef), adam_steps=args.adam_steps, lbfgs_steps=args.lbfgs_steps,
                    source_selection='GEF training RMSE only', target_selection='target validation RMSE, includes step 0',
                    grid_policy='fixed uniform grids in all layers; no adaptive updates',
                    source_replay=False, teacher_distillation=False, pruning=False, symbolic_regularization=False,
                    limitations=['validation used for selection and is not independent',
                                 'GEF source energies participated in pretraining; retention is not independent physics validation'],
                    initial_state_checks=[], completed=[])
    def write():
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write()
    scores, predictions, histories = [], [], []
    try:
        for seed in args.seeds:
            for architecture, width in architectures.items():
                initial = snapshot(make_model(width, args.grid, seed))
                initial_hash = state_digest(initial)
                for arm in ['scratch', 'gef']:
                    folder = out/f'seed{seed}'/architecture/arm
                    folder.mkdir(parents=True)
                    model = make_model(width, args.grid, seed)
                    model.load_state_dict(initial)
                    assert state_digest(snapshot(model)) == initial_hash
                    history = []
                    pretraining = None
                    if arm == 'gef':
                        pretraining = fit_model(model, gx, gy, np.ones(len(gef), bool), transform,
                                                adam_steps=args.adam_steps, lbfgs_steps=args.lbfgs_steps,
                                                monitor='training', label=f'{seed}_{architecture}_gef_pretrain', history=history)
                        save_checkpoint(folder/'pretrained.pth', model, transform, pretraining)
                    target_start = state_digest(snapshot(model))
                    save_checkpoint(folder/'target_initial.pth', model, transform, dict(stage='target_initial'))
                    manifest['initial_state_checks'].append(dict(seed=seed, architecture=architecture, arm=arm,
                        random_initial_hash=initial_hash, target_start_hash=target_start, frozen_target_hash=frozen_hash))
                    write()
                    info = fit_model(model, x, y, training, transform, adam_steps=args.adam_steps,
                                     lbfgs_steps=args.lbfgs_steps, label=f'{seed}_{architecture}_{arm}_target', history=history)
                    score, p = metrics(model, frame, x, transform)
                    gp, _ = predict(model, gx, transform)
                    middle = gef.E.between(1, 13).to_numpy()
                    score.update(seed=seed, architecture=architecture, arm=arm, **info,
                                 source_rmse=float(np.sqrt(np.mean((gp-gef.Yield.to_numpy())**2))),
                                 intermediate_source_rmse=float(np.sqrt(np.mean((gp[middle]-gef.Yield.to_numpy()[middle])**2))),
                                 target_checkpoint_equals_initial=(state_digest(snapshot(model)) == target_start),
                                 pretraining_seconds=pretraining['elapsed_seconds'] if pretraining else 0.)
                    with torch.no_grad():
                        error = float((native_graph(model, x)-model(x)[:, 0]).abs().max())
                    assert error < 1e-12
                    score['native_reconstruction_max_error'] = error
                    save_checkpoint(folder/'selected.pth', model, transform, score)
                    loaded, _ = load_checkpoint(folder/'selected.pth')
                    rp, _ = predict(loaded, x, transform)
                    np.testing.assert_allclose(rp, p, atol=0, rtol=0)
                    scores.append(score)
                    predictions.append(frame.assign(prediction=p, seed=seed, architecture=architecture, arm=arm))
                    hist = pd.DataFrame(history)
                    hist.to_csv(folder/'training_history.csv', index=False)
                    histories.append(hist.assign(seed=seed, architecture=architecture, arm=arm))
                    pd.DataFrame(scores).to_csv(out/'metrics.csv', index=False)
                    pd.concat(predictions, ignore_index=True).to_csv(out/'predictions.csv', index=False)
                    pd.concat(histories, ignore_index=True).to_csv(out/'training_history.csv', index=False)
                    manifest['completed'].append(dict(seed=seed, architecture=architecture, arm=arm))
                    write()
                    print(json.dumps(score), flush=True)
        table = pd.DataFrame(scores)
        assert table.numeric_trainable_parameters.nunique() == 1
        assert all(sha256(ROOT/p) == h for p, h in inputs.items())
        selected_metrics = ['train_rmse', 'validation_rmse', 'd3_rmse', 'intermediate_source_rmse']
        table.groupby(['architecture', 'arm'])[selected_metrics].agg(['mean', 'std']).to_csv(out/'summary.csv')
        manifest.update(status='complete', elapsed_seconds=time.perf_counter()-start,
                        numeric_trainable_parameters=int(table.numeric_trainable_parameters.iloc[0]),
                        checks=['identical random states within each paired source comparison',
                                'identical target arrays and optimizer budgets', 'matched numerical parameters',
                                'all-layer reconstruction and exact checkpoint reload', 'input hashes unchanged'])
        write()
        print(table.groupby(['architecture', 'arm'])[selected_metrics].mean().to_string(), flush=True)
    except Exception as error:
        manifest.update(status='failed', error=repr(error))
        write()
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    p.add_argument('--grid', type=int, default=5)
    p.add_argument('--adam-steps', type=int, default=1000)
    p.add_argument('--lbfgs-steps', type=int, default=50)
    args = p.parse_args()
    if Path(args.run_id).name != args.run_id or any(c in args.run_id for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    run(args)
