"""Controlled fine tuning with target loss, source energy increments and spline simplicity.

Reference labels enter an objective only through explicitly provided training
rows. Validation is used solely to choose a saved iterate, including step zero.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time

import numpy as np
import torch

from .charge_pilot import snapshot


@dataclass(frozen=True)
class FitConfig:
    adam_steps: int = 1500
    lbfgs_steps: int = 40
    lr: float = .0005
    lr_min: float = .00005
    sqrt_weight: float = .1
    physical_weight: float = 1.
    energy_weight: float = 0.
    spline_weight: float = 0.
    relative_noise: float = 0.
    noise_seed: int = 1


def physical(raw, transform):
    return transform['yield_scale']*raw.clamp_min(0)**(1/transform['power'])


def mixed_loss(raw, truth, transform, sqrt_weight, physical_weight):
    scaled = truth/transform['yield_scale']
    return (sqrt_weight*torch.mean((raw-scaled**transform['power'])**2)
            + physical_weight*torch.mean((physical(raw, transform)/transform['yield_scale']-scaled)**2))


def perturb_yields(truth, sigma, generator):
    """Synthetic independent relative noise; no noise floor or renormalization."""
    if sigma == 0:
        return truth
    noise = torch.randn(truth.shape, dtype=truth.dtype, device=truth.device, generator=generator)
    return (truth*(1+sigma*noise)).clamp_min(0)


class EnergyConstraint:
    """Retain raw GEF changes relative to its lowest E, allowing Z-only offsets."""
    def __init__(self, x, frame, transform):
        es = np.sort(frame.E.unique())
        zs = np.sort(frame.Z.unique())
        lookup = {(float(e), int(z)): i for i, (e, z) in enumerate(zip(frame.E, frame.Z))}
        if len(lookup) != len(frame) or len(frame) != len(es)*len(zs):
            raise ValueError('A unique, complete energy-charge grid is required')
        order = [lookup[(float(e), int(z))] for e in es for z in zs]
        self.x = x[order]
        self.shape = (len(es), len(zs))
        truth = torch.tensor(frame.Yield.to_numpy()[order], dtype=x.dtype).reshape(self.shape)
        self.delta = (truth[1:]-truth[:1]).detach()
        self.scale = truth.std(dim=0, unbiased=False).clamp_min(.05*transform['yield_scale']).detach()
        self.transform = transform

    def loss(self, model):
        y = physical(model(self.x)[:, 0], self.transform).reshape(self.shape)
        return torch.mean(((y[1:]-y[:1]-self.delta)/self.scale)**2)


def spline_penalty(model):
    # Effective coefficients account for the trainable spline multiplier.
    # This is a numerical preference for small/smooth residuals, not a
    # scale-invariant measure of symbolic complexity across hidden layers.
    terms = []
    for layer in model.act_fun:
        c = layer.coef*layer.scale_sp[:, :, None]*layer.mask[:, :, None]
        terms.append(c.abs().mean()+.25*torch.diff(c, n=2, dim=2).abs().mean())
    return torch.stack(terms).mean()


def fit(model, x, target, training, transform, config, *, energy=None,
        monitor='validation', history=None):
    if config.energy_weight and energy is None:
        raise ValueError('Missing source energy constraint')
    if monitor not in ('validation', 'training'):
        raise ValueError('Unknown monitor')
    training = np.asarray(training, bool)
    selection = ~training if monitor == 'validation' else training
    if not training.any() or not selection.any():
        raise ValueError('Training and monitor rows must be nonempty')
    xt = x[training]
    truth = transform['yield_scale']*target[:, 0].detach()**(1/transform['power'])
    yt = truth[training]
    generator = torch.Generator().manual_seed(config.noise_seed)
    model.save_act = False
    history = [] if history is None else history
    start = time.perf_counter()
    best, best_score, best_step = None, float('inf'), -1
    clean_best, clean_best_loss = None, float('inf')

    def objective(noisy=False):
        labels = perturb_yields(yt, config.relative_noise, generator) if noisy else yt
        loss = mixed_loss(model(xt)[:, 0], labels, transform, config.sqrt_weight, config.physical_weight)
        if config.energy_weight:
            loss = loss+config.energy_weight*energy.loss(model)
        if config.spline_weight:
            loss = loss+config.spline_weight*spline_penalty(model)
        return loss

    def assess(step, optimizer):
        nonlocal best, best_score, best_step, clean_best, clean_best_loss
        with torch.no_grad():
            raw = model(x)[:, 0]
            y = physical(raw, transform)
            train_rmse = float(torch.mean((y[training]-truth[training])**2).sqrt())
            val_rmse = float(torch.mean((y[~training]-truth[~training])**2).sqrt()) if (~training).any() else float('nan')
            score = train_rmse if monitor == 'training' else val_rmse
            obj = float(objective())
            record = dict(step=step, optimizer=optimizer, train_rmse=train_rmse,
                          validation_rmse=val_rmse, selection_rmse=score, clean_objective=obj,
                          spline_penalty=float(spline_penalty(model)),
                          energy_loss=float(energy.loss(model)) if energy is not None else float('nan'),
                          elapsed_seconds=time.perf_counter()-start)
        if not np.isfinite(score) or not np.isfinite(obj):
            raise FloatingPointError('Nonfinite fit diagnostic')
        history.append(record)
        if score < best_score:
            best, best_score, best_step = snapshot(model), score, step
        if obj < clean_best_loss:
            clean_best, clean_best_loss = snapshot(model), obj

    assess(0, 'initial')
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(config.adam_steps, 1), eta_min=config.lr_min)
    for step in range(1, config.adam_steps+1):
        opt.zero_grad()
        loss = objective(noisy=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        scheduler.step()
        # Observe small safe moves which the old every-20-step monitor missed.
        if step <= 20 or step % 10 == 0 or step == config.adam_steps:
            assess(step, 'Adam')
    # Refine the best TRAINING objective, not a state chosen using validation.
    # Clean deterministic LBFGS follows either clean or noise-augmented Adam.
    model.load_state_dict(clean_best)
    opt = torch.optim.LBFGS(model.parameters(), lr=.3, max_iter=15, history_size=25,
                           line_search_fn='strong_wolfe', tolerance_grad=1e-10, tolerance_change=1e-12)
    for outer in range(1, config.lbfgs_steps+1):
        def closure():
            opt.zero_grad()
            loss = objective()
            loss.backward()
            return loss
        opt.step(closure)
        assess(config.adam_steps+outer, 'LBFGS')
    final_state = snapshot(model)
    model.load_state_dict(best)
    return dict(best_step=best_step, best_selection_rmse=best_score, monitor=monitor,
                elapsed_seconds=time.perf_counter()-start, config=asdict(config)), final_state
