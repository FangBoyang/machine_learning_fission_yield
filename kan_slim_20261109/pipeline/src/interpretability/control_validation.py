"""Verify actual saved arrays, scalers and target-stage budgets before pairing."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from .audit import sha256


def verify_snapshots(model_folder, config, completed_epoch, model_shapes, history):
    """Verify the saved trajectory, including the untrained epoch-zero state."""
    configured = {int(e) for e in config['train'].get('snapshot_epochs', [])}
    if 0 not in configured or any(e < 0 for e in configured):
        raise ValueError('Scratch trajectory requires nonnegative epochs including zero')
    expected = {e for e in configured if e <= completed_epoch}
    folder = Path(model_folder)/'snapshots'
    paths = {f'epoch_{e:06d}.pth': e for e in expected}
    actual = {p.name for p in folder.glob('epoch_*.pth')}
    if actual != set(paths):
        raise ValueError(f'Snapshot files differ: missing={sorted(set(paths)-actual)}, unexpected={sorted(actual-set(paths))}')
    records = []
    for name, epoch in sorted(paths.items()):
        path = folder/name
        snapshot = torch.load(path, map_location='cpu', weights_only=False)
        if (snapshot.get('epoch') != epoch or snapshot.get('phase') != 'adam'
                or snapshot.get('snapshot_kind') != 'completed_adam_epoch'
                or snapshot.get('interrupted')):
            raise ValueError(f'Snapshot epoch/phase metadata differs: {path}')
        if snapshot.get('config') != config:
            raise ValueError(f'Snapshot configuration differs: {path}')
        state = snapshot['model_state']
        if {k: tuple(v.shape) for k, v in state.items()} != model_shapes:
            raise ValueError(f'Snapshot architecture differs: {path}')
        if any(not torch.isfinite(v).all().item() for v in state.values()):
            raise ValueError(f'Nonfinite snapshot model: {path}')
        recorded = snapshot['history']
        for key in ('train_loss', 'lr', 'val_loss'):
            values = recorded.get(key, [])
            if len(values) != epoch or values != history.get(key, [])[:epoch]:
                raise ValueError(f'Snapshot history differs ({key}): {path}')
        records.append(dict(epoch=epoch, path=str(path.resolve()), sha256=sha256(path)))
    return records


def validate_pair_data(source, control, source_config, control_config):
    """Full-data scratch comparison only; fail closed on semantic differences."""
    provenance = control_config.get('interpretability_control', {})
    if provenance.get('smoke_only') or provenance.get('jendl_fraction') != 1.0 or provenance.get('arm') != 'scratch':
        raise ValueError('Expected non-smoke full-data scratch control')
    if control_config.get('finetune', {}).get('init_from'):
        raise ValueError('Scratch has a pretrained initialization')
    for key in ('X_train', 'y_train', 'X_val', 'y_val'):
        left, right = np.asarray(source[key]), np.asarray(control[key])
        if left.dtype != right.dtype or left.shape != right.shape or not np.array_equal(left, right):
            raise ValueError(f'Frozen array differs: {key}')
    for key in ('train_indices', 'val_indices'):
        if not np.array_equal(source['data_info']['split'][key], control['data_info']['split'][key]):
            raise ValueError(f'Actual row indices differ: {key}')
    if source['feature_names'] != control['feature_names']:
        raise ValueError('Input feature ordering differs')
    digest = lambda value: hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()
    if digest(source['scalers']) != digest(control['scalers']):
        raise ValueError('Saved scaler state differs')
    for key in ('target', 'model'):
        if source_config[key] != control_config[key]:
            raise ValueError(f'{key} configuration differs')
    if source_config.get('finetune', {}).get('freeze', []) != control_config.get('finetune', {}).get('freeze', []):
        raise ValueError('Frozen parameter policy differs')
    left, right = copy.deepcopy(source_config['train']), copy.deepcopy(control_config['train'])
    # These affect execution/logging, not the target optimizer budget.
    for key in ('num_threads', 'snapshot_epochs', 'resume'):
        left.pop(key, None)
        right.pop(key, None)
    if left != right:
        raise ValueError('Target-stage training budget/configuration differs')
    return dict(n_train=len(source['X_train']), n_val=len(source['X_val']),
                scalers_sha256=digest(source['scalers']), target_budget=left,
                interpretation='matched saved data/scalers/capacity and configured target budget; GEF compute excluded')


def validate_batch(preparation_path):
    path = Path(preparation_path)
    preparation = json.loads(path.read_text(encoding='utf-8'))
    status_path = path.parent/'training_status.json'
    status = json.loads(status_path.read_text(encoding='utf-8'))
    completed = {r['variant']:r for r in status['completed']}
    records = []
    for item in preparation['controls']:
        variant = item['variant']
        # Verify the immutable preparation contract before using its contents.
        for key, hash_key in [('prepared_data_path','prepared_data_sha256'), ('config_path','config_sha256'), ('indices_path','indices_sha256')]:
            if sha256(item[key]) != item[hash_key]:
                raise ValueError(f'Prepared input changed: {item[key]}')
        for key in ('source_preprocessed', 'source_transfer_checkpoint', 'source_pretrained_checkpoint'):
            if sha256(item[key]['path']) != item[key]['sha256']:
                raise ValueError(f'Original source changed: {item[key]["path"]}')
        with open(item['source_preprocessed']['path'], 'rb') as stream:
            source = pickle.load(stream)
        with open(item['prepared_data_path'], 'rb') as stream:
            control = pickle.load(stream)
        original = torch.load(item['source_transfer_checkpoint']['path'], map_location='cpu', weights_only=False)
        control_config = control['data_info']['config']
        detail = validate_pair_data(source, control, original['config'], control_config)
        record = dict(variant=variant, source_variant=control_config['interpretability_control']['source_variant'],
                      family=item['family'], seed=item['seed'], contract_verified=True,
                      training_complete=variant in completed, **detail)
        if variant in completed:
            model_folder = Path(item['output_dir'])/'models'
            best_path = model_folder/f'kan_best_{variant}.pth'
            if sha256(best_path) != completed[variant]['best_sha256']:
                raise ValueError(f'Completed checkpoint changed: {variant}')
            best = torch.load(best_path, map_location='cpu', weights_only=False)
            resume = torch.load(model_folder/f'kan_resume_{variant}.pth', map_location='cpu', weights_only=False)
            if resume.get('interrupted'):
                raise ValueError(f'Interrupted training is not complete: {variant}')
            if resume['epoch'] != completed[variant]['completed_epochs'] or best['epoch'] != completed[variant]['best_epoch']:
                raise ValueError(f'Completed epoch metadata differs: {variant}')
            validate_pair_data(source, control, original['config'], best['config'])
            if {k:tuple(v.shape) for k,v in best['model_state'].items()} != {k:tuple(v.shape) for k,v in original['model_state'].items()}:
                raise ValueError(f'Actual checkpoint architecture differs: {variant}')
            snapshots = verify_snapshots(model_folder, best['config'], resume['epoch'],
                {k: tuple(v.shape) for k, v in best['model_state'].items()}, resume['history'])
            record.update(best_epoch=best['epoch'], completed_epochs=resume['epoch'],
                          best_sha256=sha256(best_path), source_best_epoch=original['epoch'],
                          trajectory_snapshots=snapshots, n_snapshots=len(snapshots))
        records.append(record)
    return dict(preparation_manifest=str(path.resolve()), preparation_sha256=sha256(path),
        batch_status_observed=status['status'], n_verified=len(records), n_completed=len(completed), models=records,
        limitation='Historical runtime provenance is incomplete; equal target budget does not include GEF pretraining cost. Same GEF-fitted scalers intentionally isolate weight initialization.')
