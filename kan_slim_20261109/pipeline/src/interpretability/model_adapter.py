"""Strict, read-only checkpoint/scaler adapter; never fit an analysis scaler."""
from __future__ import annotations

import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from kan import KAN

from common import compute_delta_np


def model_identity(model_id, config):
    control = config.get('interpretability_control', {})
    source = control.get('source_variant', model_id)
    arm = control.get('arm')
    stage = ('scratch' if arm == 'scratch' else 'finetuned' if arm == 'transfer' or
             (config.get('finetune') or {}).get('init_from') else 'pretrained')
    return dict(model_id=model_id, family=source[0] if source and source[0] in 'vw' else 'other',
                seed=int(config['model']['seed']), stage=stage,
                arm=arm or ('full_transfer' if stage == 'finetuned' else 'gef_only'),
                jendl_fraction=float(control.get('jendl_fraction', 1.0)),
                source_variant=source, smoke_only=bool(control.get('smoke_only', False)))


def transform_saved(scaler, values):
    values = np.asarray(values).reshape(-1, 1)
    if hasattr(scaler, 'feature_names_in_'):
        values = pd.DataFrame(values, columns=scaler.feature_names_in_)
    return scaler.transform(values)


def inverse_target(values, scaler, space, power, clip_min=0.0):
    """Keep negative power-domain values visible; reproduce legacy clipped output.

    Yield_physical is NaN where the fractional-power inverse has no physical
    domain. Yield_post matches 04_energy_dep: clip the power input, invert,
    then apply clip_min. Neither value includes mass normalization. The legacy
    convention does not subtract the preprocessing epsilon of 1e-12.
    """
    values = np.asarray(values).reshape(-1)
    target = scaler.inverse_transform(values.reshape(-1, 1)).reshape(-1)
    if space not in ('raw', 'log') or power <= 0:
        raise ValueError(f'Unsupported target: {space=}, {power=}')
    if space == 'log' and power != 1:
        raise ValueError('Combined log/power target is ambiguous; not supported.')
    domain = ~np.isfinite(target)
    with np.errstate(over='ignore', invalid='ignore'):
        if space == 'log':
            physical = np.exp(target)
            post = physical.copy()
        elif power != 1:
            domain |= target < 0
            physical = np.power(np.where(domain, np.nan, target), 1.0 / power)
            post = np.power(np.clip(target, 0, None), 1.0 / power)
        else:
            physical = target.copy()
            post = target.copy()
        clipped = (target < 0 if space == 'raw' and power != 1 else np.zeros(len(target), bool)) | (post < clip_min)
        post = np.clip(post, clip_min, None)
    invalid = domain | ~np.isfinite(physical) | ~np.isfinite(post)
    return pd.DataFrame(dict(pred_norm=values, target_inverse=target,
                             Yield_physical=physical, Yield_post=post,
                             clipped=clipped, invalid=invalid))


class ModelAdapter:
    """Load only explicit best checkpoints and their matching preprocessed PKL."""

    def __init__(self, root, model_id, device='cpu', checkpoint='best'):
        self.root = Path(root).resolve()
        self.model_id = model_id
        self.device = torch.device(device)
        folder = self.root / 'pipeline/output' / model_id
        self.checkpoint_path = folder / 'models' / f'kan_{checkpoint}_{model_id}.pth'
        self.preprocessed_path = folder / 'data' / f'preprocessed_{model_id}.pkl'
        for path in (self.checkpoint_path, self.preprocessed_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        # These are the user's local training artifacts, not downloaded pickles.
        self.ckpt = torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)
        self.config = copy.deepcopy(self.ckpt['config'])
        with self.preprocessed_path.open('rb') as f:
            self.pdata = pickle.load(f)
        self.info = self.pdata['data_info']
        self.scalers = self.pdata['scalers']
        self.features = list(self.pdata['feature_names'])
        if self.features != list(self.config['data']['features']):
            raise ValueError('Checkpoint and preprocessing feature order disagree')
        self.space = self.info['target_space']
        self.power = float(self.info['target_power'])
        self.target_key = self.info['target_key']
        self.clip_min = float(self.config['target'].get('clip_min', 0))
        if self.space != self.config['target']['space'] or not np.isclose(self.power, float(self.config['target'].get('power', 1))):
            raise ValueError('Checkpoint and preprocessing target transform disagree')
        expected = 'Yield_log' if self.space == 'log' else ('Yield_power' if self.power != 1 else 'Yield_original')
        if expected != self.target_key:
            raise ValueError(f'Wrong target scaler key: {self.target_key}, expected {expected}')
        for key in ('standard_Z', 'standard_A', 'standard_E', self.target_key):
            if key not in self.scalers:
                raise ValueError(f'Missing required scaler {key}; refusing fallback')
        if 'delta_np' in self.features and 'delta_np' not in self.scalers:
            raise ValueError('Missing delta_np scaler')
        state = self.ckpt['model_state']
        cfg = self.config['model']
        k = int(cfg['k'])
        self.grid = int(state['act_fun.0.grid'].shape[-1] - 2 * k - 1)
        if self.grid < 1 or state['act_fun.0.coef'].shape[-1] != self.grid + k:
            raise ValueError('Unrecognized pykan grid/coefficient layout')
        self.dtype = state['act_fun.0.coef'].dtype
        if bool(self.config.get('postprocess', {}).get('mass_conservation', False)):
            raise ValueError('Mass normalization must be explicitly implemented for this support; refusing silent omission')
        width = [len(self.features)] + list(cfg['hidden_layers']) + [1]
        self.model = KAN(width=width, grid=self.grid, k=k, seed=int(cfg['seed']),
                         save_act=False, auto_save=False).to(self.device)
        torch.nn.Module.to(self.model, dtype=self.dtype)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.identity = model_identity(model_id, self.config)
        for key, value in self.identity.items():
            setattr(self, key, value)

    def encode(self, physical):
        """Physical Z/A/E -> exact saved feature order; recalculate parity input."""
        z = np.asarray(physical['Z'], dtype=float)
        a = np.asarray(physical['A'], dtype=float)
        if not np.allclose(z, np.round(z), atol=1e-5) or not np.allclose(a, np.round(a), atol=1e-5):
            raise ValueError('Z and A must be integer nuclides')
        z, a = np.round(z), np.round(a)
        if np.any(a <= 0) or np.any(a < z):
            raise ValueError('Invalid nucleus')
        columns = {f'{key}_norm': transform_saved(self.scalers[f'standard_{key}'],
            physical[key]).reshape(-1) for key in ('Z', 'A', 'E')}
        if 'delta_np' in self.features:
            df = pd.DataFrame(dict(Z_original=z, A_original=a, N=a-z, I=(a-2*z)/a))
            delta = compute_delta_np(df, self.config['data'].get('delta_np_mode', 'discrete'))
            columns['delta_np'] = transform_saved(self.scalers['delta_np'], delta).reshape(-1)
        unknown = set(self.features) - columns.keys()
        if unknown:
            raise ValueError(f'Unsupported features: {unknown}')
        return np.column_stack([columns[f] for f in self.features]).astype(np.float32)

    def predict(self, X, batch_size=256):
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self.features) or not np.isfinite(X).all():
            raise ValueError('Invalid feature matrix')
        outputs = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                t = torch.as_tensor(X[start:start+batch_size], dtype=self.dtype, device=self.device)
                outputs.append(self.model(t).detach().cpu().numpy().reshape(-1))
        values = np.concatenate(outputs) if outputs else np.empty(0, np.float32)
        if not len(values):
            raise ValueError('Cannot predict an empty support')
        return inverse_target(values, self.scalers[self.target_key], self.space, self.power, self.clip_min)

    def describe(self):
        return dict(**self.identity,
                    checkpoint=str(self.checkpoint_path), preprocessing=str(self.preprocessed_path),
                    epoch=self.ckpt.get('epoch'), features=self.features, grid=self.grid,
                    dtype=str(self.dtype), device=str(self.device), target_space=self.space,
                    target_power=self.power, target_key=self.target_key,
                    base_function=type(self.model.act_fun[0].base_fun).__name__,
                    parameter_count=sum(p.numel() for p in self.model.parameters()),
                    scaler_details={key: dict(type=type(value).__name__,
                        **{attr: np.asarray(getattr(value, attr)).tolist() for attr in
                           ('mean_', 'scale_', 'min_', 'data_min_', 'data_max_', 'n_samples_seen_') if hasattr(value, attr)})
                        for key, value in self.scalers.items()})
