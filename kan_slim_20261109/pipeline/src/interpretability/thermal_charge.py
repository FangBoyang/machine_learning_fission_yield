"""One-input, one-edge W-style KAN at fixed thermal neutron energy.

There is no parity feature, source replay, energy input, or curve normalization.
The numerical edge, including its fixed output affine, is the extraction target.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from kan import KAN

from .charge_pilot import snapshot, predict, d3_values
from .charge_depth import folded_affines, structure


def prepare(root):
    root = Path(root)
    previous = root/'pipeline/output/interpretability/w_charge_depth_20261019_01'
    frames = []
    scaler = joblib.load(root/'data/yield_scaler.pkl')
    if float(scaler.min_[0]) != 0:
        raise ValueError('Aggregate inverse scaling assumes a verified zero offset')
    factor = 1/float(scaler.scale_[0])
    for name in ['target_charge_data.csv', 'gef_charge_data.csv']:
        f = pd.read_csv(previous/name, float_precision='round_trip')
        f = f.loc[f.E.eq(f.E.min()), ['E', 'Z', 'Yield', 'n_A'] + (['split'] if 'split' in f else [])].copy()
        f = f.sort_values('Z').reset_index(drop=True)
        if len(f) != 49 or not np.array_equal(f.Z, np.arange(23, 72)):
            raise ValueError('Expected the existing 49-charge thermal slice')
        f['Yield_csv'] = f.Yield
        f['Yield'] *= factor
        frames.append(f)
    target, source = frames
    if not np.isclose(target.E.iloc[0], source.E.iloc[0], atol=1e-12, rtol=0):
        raise ValueError('The two thermal energies differ')
    training = target.split.eq('train').to_numpy()
    transform = dict(input_features=['Z'], lower=[23.], upper=[71.],
                     yield_scale=float(target.loc[training, 'Yield'].max()), power=.5,
                     csv_inverse_multiplier=factor, fixed_energy_MeV=float(target.E.iloc[0]),
                     units='Upstream yield units restored; sum approximately 200',
                     normalization='No per-curve renormalization')
    return target, source, training, transform


def encode(z):
    return torch.tensor((np.asarray(z, dtype=float).reshape(-1, 1)-47)/24, dtype=torch.float64)


def make_model(grid=48, seed=1):
    return KAN(width=[1, 1], grid=grid, k=3, seed=seed, grid_eps=1.,
               grid_range=[-1., 1.], affine_trainable=False, base_fun='silu',
               symbolic_enabled=False, auto_save=False, save_act=False).double()


def save_checkpoint(path, model, transform, metadata):
    torch.save(dict(format='thermal_charge_single_edge_v1', model_state=snapshot(model),
                    grid=model.act_fun[0].num, transform=transform, metadata=metadata), path)


def load_checkpoint(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('format') != 'thermal_charge_single_edge_v1':
        raise ValueError('Not a thermal single-edge checkpoint')
    model = make_model(saved['grid'])
    model.load_state_dict(saved['model_state'], strict=True)
    return model, saved


def edge_values(model, z):
    """Use numerical spline parameters through the actual native edge API."""
    x = encode(z)
    with torch.no_grad():
        phi = model.act_fun[0](x)[2][:, 0, 0].numpy()
    a = folded_affines(model)[0]
    return a['scale'][0]*phi+a['bias'][0]


def d3(y):
    f = pd.DataFrame(dict(E=np.zeros(49), Z=np.arange(23, 72)))
    return d3_values(f, y).D3.to_numpy()


def scores(frame, prediction):
    truth = frame.Yield.to_numpy()
    answer = {}
    for split in ['train', 'validation', 'all']:
        mask = np.ones(len(frame), bool) if split == 'all' else frame.split.eq(split).to_numpy()
        answer[split+'_rmse'] = float(np.sqrt(np.mean((prediction[mask]-truth[mask])**2)))
        answer[split+'_nrmse'] = answer[split+'_rmse']/max(float(np.std(truth[mask])), 1e-12)
    td, pd_ = d3(truth), d3(prediction)
    answer['d3_rmse'] = float(np.sqrt(np.mean((pd_-td)**2)))
    answer['d3_relative_rmse'] = answer['d3_rmse']/max(float(np.sqrt(np.mean(td**2))), 1e-12)
    answer['total'] = float(np.sum(prediction))
    answer['total_relative_error'] = float(abs(np.sum(prediction)/np.sum(truth)-1))
    return answer


def assess(model, target, transform):
    values, raw = predict(model, encode(target.Z), transform)
    score = scores(target, values)
    score.update(structure(model), negative_raw_outputs=int((raw < 0).sum()))
    return score, values
