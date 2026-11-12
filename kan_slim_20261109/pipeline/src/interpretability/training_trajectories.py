"""Matched target-stage convergence from actual saved optimizer histories."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .audit import sha256, write_json


def selected_history(values, minimum_delta):
    values = np.asarray(values, float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or minimum_delta < 0:
        raise ValueError('Finite nonempty history and nonnegative minimum_delta required')
    best, best_epoch = np.inf, 0
    chosen, epochs = [], []
    for epoch, value in enumerate(values, 1):
        if value < best-minimum_delta:
            best, best_epoch = float(value), epoch
        chosen.append(best)
        epochs.append(best_epoch)
    return np.asarray(chosen), np.asarray(epochs)


def budget_pair(scratch, transfer, budgets):
    rows = []
    for budget in budgets:
        if budget < 1:
            raise ValueError('Epoch budget must be positive')
        a, b = min(int(budget), len(scratch)), min(int(budget), len(transfer))
        rows.append(dict(target_epoch_budget=int(budget), scratch_updates=a, transfer_updates=b,
            scratch_stopped_best_carried=bool(budget > len(scratch)), transfer_stopped_best_carried=bool(budget > len(transfer)),
            scratch_selected_val_loss=float(scratch[a-1]), transfer_selected_val_loss=float(transfer[b-1]),
            transfer_minus_scratch=float(transfer[b-1]-scratch[a-1])))
    return rows


def analyze_histories(root, contract, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = [m for m in contract['models'] if m['training_complete']]
    points, pairs, summary, inputs = [], [], [], {}
    fig, axes = plt.subplots(math.ceil(len(records)/3), 3, figsize=(15, 3.5*math.ceil(len(records)/3)),
                             squeeze=False, layout='constrained')
    for index, record in enumerate(records):
        histories, raw = {}, {}
        ax = axes.flat[index]
        for arm, model_id, color in [('scratch', record['variant'], 'tab:orange'),
                                    ('transfer', record['source_variant'], 'tab:blue')]:
            path = root/'pipeline/output'/model_id/'models'/f'kan_resume_{model_id}.pth'
            inputs[str(path)] = sha256(path)
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            cfg = ckpt['config']['train']
            if ckpt.get('interrupted') or ckpt.get('phase') != 'adam' or cfg.get('early_stopping', {}).get('monitor') != 'val_loss':
                raise ValueError(f'Unsupported/incomplete training history: {model_id}')
            val = np.asarray(ckpt['history']['val_loss'], float)
            if len(val) != ckpt['epoch'] or len(ckpt['history']['train_loss']) != len(val):
                raise ValueError(f'History length/epoch mismatch: {model_id}')
            selected, epochs = selected_history(val, float(cfg['early_stopping']['min_delta']))
            if not np.isclose(selected[-1], ckpt['best_loss'], rtol=1e-8, atol=1e-12) or epochs[-1] != ckpt['best_epoch']:
                raise ValueError(f'History does not reproduce saved checkpoint selection: {model_id}')
            histories[arm], raw[arm] = selected, ckpt
            for epoch, value, best, chosen in zip(range(1, len(val)+1), val, selected, epochs):
                points.append(dict(model_id=model_id, family=record['family'], seed=record['seed'], arm=arm,
                    epoch=epoch, val_loss=float(value), selected_val_loss=float(best), selected_epoch=int(chosen)))
            ax.plot(np.arange(1, len(val)+1), val, color=color, alpha=.3, lw=.8)
            ax.plot(np.arange(1, len(val)+1), selected, color=color, label=f'{arm} ({len(val)} updates)', lw=1.2)
        max_epochs = min(int(raw['scratch']['config']['train']['epochs']), int(raw['transfer']['config']['train']['epochs']))
        budgets = sorted(set([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, max_epochs]))
        for row in budget_pair(histories['scratch'], histories['transfer'], [b for b in budgets if b <= max_epochs]):
            pairs.append(dict(family=record['family'], seed=record['seed'], **row))
        reached = np.flatnonzero(histories['scratch'] <= histories['transfer'][-1])
        summary.append(dict(family=record['family'], seed=record['seed'],
            scratch_stop_epoch=len(histories['scratch']), transfer_stop_epoch=len(histories['transfer']),
            scratch_best_epoch=int(raw['scratch']['best_epoch']), transfer_best_epoch=int(raw['transfer']['best_epoch']),
            scratch_best_val_loss=float(histories['scratch'][-1]), transfer_best_val_loss=float(histories['transfer'][-1]),
            scratch_first_epoch_reaching_transfer_final=int(reached[0])+1 if len(reached) else None))
        ax.set(title=f"{record['family']} seed {record['seed']}", xlabel='Target-stage epoch', ylabel='Saved validation loss', yscale='log')
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(records):]:
        ax.set_visible(False)
    fig.savefig(output/'target_training_curves.png', dpi=160)
    plt.close(fig)
    for path, digest in inputs.items():
        if sha256(path) != digest:
            raise RuntimeError(f'Training history changed: {path}')
    pd.DataFrame(points).to_csv(output/'history_points.csv', index=False)
    pd.DataFrame(pairs).to_csv(output/'budget_pairs.csv', index=False)
    pd.DataFrame(summary).to_csv(output/'convergence_summary.csv', index=False)
    write_json(output/'manifest.json', dict(status='complete', inputs=inputs, n_pairs=len(records),
        source_hash=sha256(__file__), summaries=summary,
        interpretation='Saved normalized-target validation objective, not physical-yield RMSE; stopped best carried explicitly beyond observed updates; excludes GEF pretraining cost'))
    return summary
