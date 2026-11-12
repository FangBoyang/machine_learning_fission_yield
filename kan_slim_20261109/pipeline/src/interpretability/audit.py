"""Data provenance, saved split validation and numerical reproduction checks."""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import apply_split, build_kan_from_ckpt


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default), encoding='utf-8')


def versions():
    return {name: importlib.metadata.version(name) for name in
            ('torch', 'pykan', 'numpy', 'pandas', 'scikit-learn', 'matplotlib', 'PyYAML', 'joblib', 'sympy')}


def read_dataset(root, dataset, scalers, jendl_rows=3096):
    paths = {'target': 'data/235UALL.csv', 'gef': 'data/GEF_isomer_merged.csv'}
    path = Path(root) / paths[dataset]
    raw = pd.read_csv(path).iloc[:, :5]
    raw.columns = ['Z_norm', 'A_norm', 'E_norm', 'Yield_ref', 'Error_ref']
    physical = {}
    for key in ('Z', 'A', 'E'):
        values = scalers[f'standard_{key}'].inverse_transform(raw[[f'{key}_norm']].to_numpy()).ravel()
        if key in ('Z', 'A'):
            if np.max(np.abs(values - np.round(values))) > 1e-4:
                raise ValueError(f'{path}: {key} does not decode to integer nuclei')
            values = np.round(values).astype(int)
        physical[key] = values
    frame = pd.DataFrame(physical)
    frame['N'] = frame.A - frame.Z
    frame['row_id'] = np.arange(len(frame))
    frame['dataset'] = dataset
    frame['source'] = np.where(frame.row_id < jendl_rows, 'JENDL', 'supplementary') if dataset == 'target' else 'GEF'
    frame['Yield_ref'] = raw.Yield_ref.to_numpy()
    frame['Error_ref'] = raw.Error_ref.to_numpy()
    # Parity labels always in (Z, N) order, unlike some historical variable names.
    frame['parity'] = np.where(frame.Z % 2 == 0, 'e', 'o') + np.where(frame.N % 2 == 0, 'e', 'o')
    frame['group_id'] = [f'{z}:{a}:{e:.8f}' for z, a, e in zip(frame.Z, frame.A, frame.E)]
    if not np.isfinite(frame[['Z','A','E','Yield_ref']].to_numpy()).all():
        raise ValueError(f'{path}: nonfinite data')
    return frame, raw, path


def validate_split(pdata, n, jendl_rows=None):
    """Validate persisted indices; no newly sampled split is substituted."""
    split = pdata['data_info']['split']
    train = np.asarray(split['train_indices'], dtype=int)
    val = np.asarray(split['val_indices'] if split['val_indices'] is not None else [], dtype=int)
    omitted = np.asarray(split.get('omitted_train_indices', []), dtype=int)
    if len(omitted) and not pdata['data_info'].get('control_provenance'):
        raise ValueError('Omitted rows require explicit control provenance')
    indices = np.concatenate([train, val, omitted])
    if len(indices) != n or not np.array_equal(np.sort(indices), np.arange(n)):
        raise ValueError('Saved split is not a disjoint, complete row partition')
    if len(train) != len(pdata['X_train']) or len(val) != (0 if pdata['X_val'] is None else len(pdata['X_val'])):
        raise ValueError('Saved split lengths disagree with saved arrays')
    if jendl_rows is not None:
        if np.any(val >= jendl_rows) or not set(range(jendl_rows, n)).issubset(set(train)):
            raise ValueError('Saved target split does not retain all supplementary energy data')
    return train, val


def label_split(frame, train, val):
    result = frame.copy()
    result['split'] = 'omitted'
    result.iloc[train, result.columns.get_loc('split')] = 'train'
    result.iloc[val, result.columns.get_loc('split')] = 'val'
    result['coordinate_in_train'] = result.group_id.isin(set(result.iloc[train].group_id))
    digest = hashlib.sha256(np.asarray(train, '<i8').tobytes() + b'|val|' + np.asarray(val, '<i8').tobytes()).hexdigest()
    result['split_id'] = digest[:16]
    return result


def coverage_report(frame):
    groups = frame.groupby('group_id').agg(rows=('row_id', 'size'), n_sources=('source','nunique'))
    val = frame[frame.split == 'val']
    return dict(rows=len(frame), nuclei=frame[['Z','A']].drop_duplicates().shape[0],
                energy_values=sorted(frame.E.unique().tolist()),
                duplicate_coordinate_groups=int((groups.rows > 1).sum()),
                cross_source_coordinate_groups=int((groups.n_sources > 1).sum()),
                train_rows=int((frame.split == 'train').sum()), validation_rows=len(val),
                validation_rows_with_training_coordinate=int(val.coordinate_in_train.sum()),
                energy_semantics='incident neutron energy', energy_unit='MeV (project plotting convention)',
                yield_definition='not yet independently documented',
                overlap_interpretation='coordinate overlap is not by itself label leakage')


def validate_preprocessing(adapter, frame, raw, atol=2e-6):
    """Check actual features/labels/index order against saved preprocessing."""
    train, val = validate_split(adapter.pdata, len(frame), 3096 if frame.dataset.iloc[0] == 'target' else None)
    X = adapter.encode(frame)
    errors = {}
    for name, idx in [('train', train), ('val', val)]:
        if len(idx):
            stored = np.asarray(adapter.pdata[f'X_{name}'])
            error = float(np.max(np.abs(X[idx] - stored)))
            errors[f'{name}_feature_max_abs'] = error
            if not np.allclose(X[idx], stored, atol=atol, rtol=0):
                raise ValueError(f'{adapter.model_id}: reconstructed {name} features differ ({error:g})')
    yref = raw.Yield_ref.to_numpy(dtype=float)
    if adapter.space == 'log':
        target = np.log(yref + 1e-12)
    elif adapter.power != 1:
        target = (np.clip(yref, 0, None) + 1e-12) ** adapter.power
    else:
        target = yref
    ynorm = adapter.scalers[adapter.target_key].transform(target.reshape(-1, 1)).astype(np.float32)
    for name, idx in [('train', train), ('val', val)]:
        if len(idx):
            error = float(np.max(np.abs(ynorm[idx] - adapter.pdata[f'y_{name}'])))
            errors[f'{name}_target_max_abs'] = error
            if not np.allclose(ynorm[idx], adapter.pdata[f'y_{name}'], atol=atol, rtol=0):
                raise ValueError('Saved target/scaler mismatch')
    # Verify reproducibility without replacing the actual persisted indices.
    *_, expected = apply_split(X, ynorm, adapter.config)
    expected_val = expected['val_indices'] if expected['val_indices'] is not None else []
    omitted = np.asarray(adapter.info['split'].get('omitted_train_indices', []), dtype=int)
    original_train = np.asarray(expected['train_indices'], dtype=int)
    expected_train = original_train[~np.isin(original_train, omitted)]
    if not np.isin(omitted, original_train).all() or not np.array_equal(train, expected_train) or not np.array_equal(val, expected_val):
        raise ValueError('Saved split differs from embedded training configuration')
    errors['split_indices_match_config'] = True
    return errors


def reproduce_model(adapter, physical_probe, legacy_rows=None):
    X = adapter.encode(physical_probe)
    prediction = adapter.predict(X)
    old_model, _, _ = build_kan_from_ckpt(copy.deepcopy(adapter.ckpt), adapter.device)
    torch.nn.Module.to(old_model, dtype=adapter.dtype)
    tensor = torch.as_tensor(X, dtype=adapter.dtype, device=adapter.device)
    with torch.no_grad():
        old = old_model(tensor).cpu().numpy().ravel()
        adapter.model.save_act = True
        active = adapter.model(tensor).cpu().numpy().ravel()
        adapter.model.save_act = False
    result = dict(legacy_loader_max_abs=float(np.max(np.abs(old-prediction.pred_norm))),
                  activation_toggle_max_abs=float(np.max(np.abs(active-prediction.pred_norm))))
    for label, values in [('legacy loader', old), ('activation toggle', active)]:
        if not np.allclose(values, prediction.pred_norm, rtol=1e-5, atol=2e-6):
            raise ValueError(f'{label} prediction mismatch')
    if legacy_rows is not None:
        p = adapter.root / 'pipeline/output' / adapter.model_id / 'results' / f'energy_dep_{adapter.model_id}.csv'
        if p.is_file():
            old_csv = pd.read_csv(p)
            sample = old_csv if legacy_rows <= 0 else old_csv.iloc[np.linspace(0, len(old_csv)-1, min(legacy_rows, len(old_csv))).astype(int)]
            points = sample.rename(columns={'Z_physical':'Z','A_physical':'A','E_physical':'E'})
            predicted = adapter.predict(adapter.encode(points)).Yield_post.to_numpy()
            previous = sample.Yield_pred.to_numpy()
            delta = predicted - previous
            result.update(legacy_csv_rows=len(sample), legacy_csv_max_abs=float(np.max(np.abs(delta))),
                          legacy_csv_rmse=float(np.sqrt(np.mean(delta**2))),
                          legacy_csv_within_tolerance=bool(np.allclose(predicted, previous, atol=1e-6, rtol=5e-4)),
                          legacy_csv_sha256=sha256(p))
    return result


def balanced_probe(frame, per_stratum=8, seed=42):
    """Deterministic energy/parity/source-balanced observed inputs, shared by models."""
    unique = frame.drop_duplicates(['source','group_id'])
    rng = np.random.RandomState(seed)
    selected = []
    for _, group in unique.groupby(['source','E','parity'], sort=True):
        selected.extend(rng.choice(group.index, min(per_stratum, len(group)), replace=False))
    return frame.loc[sorted(selected)].reset_index(drop=True)
