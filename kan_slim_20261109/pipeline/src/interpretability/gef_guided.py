"""GEF-inspired modular KAN, native-edge extraction, and adjustable shape priors.

The Gaussian/parity composition is supplied knowledge, not a discovered graph.
Only spline parameter functions are learned and subsequently symbolized.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from kan import KAN


DTYPE = torch.float64


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=DTYPE)


def diff3(v):
    return (v[..., :-3]-3*v[..., 1:-2]+3*v[..., 2:-1]-v[..., 3:])/8


class ChargeModel(nn.Module):
    """One spline layer per parameter branch, followed by fixed formula stages."""
    def __init__(self, seed=1, gate='compact', grid=3):
        super().__init__()
        self.config = dict(seed=seed, gate=gate, grid=grid)
        kw = dict(grid=grid, k=3, base_fun='zero', noise_scale=.03,
                  affine_trainable=False, grid_range=[-1., 1.], grid_eps=1.,
                  symbolic_enabled=False, auto_save=False, save_act=False)
        self.energy = KAN(width=[1, 12], seed=seed, **kw).double()
        self.asymmetry = KAN(width=[1, 1], seed=seed+100, **kw).double()
        for branch in [self.energy, self.asymmetry]:
            for name, p in branch.named_parameters():
                if name.startswith('symbolic_fun.'):
                    p.requires_grad_(False)
        self.offset = nn.Parameter(tensor(np.r_[np.log([3., 10., .12]),
                                              [51.5, 55., 46.], np.log([2.1, 3.1, 5.]),
                                              [.25, .30, .1]]))
        self.raw_cutoff = nn.Parameter(tensor(-.1))
        self.raw_power = nn.Parameter(tensor(-.7))

    def gate_values(self, e):
        if self.config['gate'] == 'compact':
            cutoff = 1+19*torch.sigmoid(self.raw_cutoff)
            power = 1+3*torch.sigmoid(self.raw_power)
            return (1-e/cutoff).clamp_min(0).pow(power)
        if self.config['gate'] == 'exponential':
            tau = .2+20*torch.sigmoid(self.raw_cutoff)
            return torch.exp(-e/tau)
        raise ValueError('Unknown gate')

    def compose(self, z, e, pe, qa, parity=True):
        logamp = (self.offset[:3]+.5*pe[:, :3]).clamp(-12, 5)
        mean = self.offset[3:6]+pe[:, 3:6]
        # The central component has the compound-charge symmetry center.
        mean = torch.stack([mean[:, 0], mean[:, 1], mean[:, 2]*0+46], dim=1)
        width = torch.exp((self.offset[6:9]+.3*pe[:, 6:9]).clamp(-1.2, 2.7))
        envelope = (torch.exp(-.5*((z[:, None]-mean)/width)**2)
                    + torch.exp(-.5*((z[:, None]-(92-mean))/width)**2))
        background = torch.exp(logamp)*envelope
        a = .85*torch.tanh(self.offset[9:12]+pe[:, 9:12]+qa[:, None])
        a = a*self.gate_values(e)[:, None]
        modulation = torch.cos(torch.pi*z)[:, None]*a if parity else a*0
        return (background*(1+modulation)).sum(dim=1), background.sum(dim=1), a

    def forward(self, x, parity=True, details=False):
        z, e = x[:, 0], x[:, 1]
        pe = self.energy((2*e/14-1)[:, None])
        qa = self.asymmetry((2*torch.abs(z-46)/25-1)[:, None])[:, 0]
        values = self.compose(z, e, pe, qa, parity=parity)
        return values if details else values[0]

    def specification(self):
        return dict(config=self.config, offset=self.offset.detach().tolist(),
                    raw_cutoff=float(self.raw_cutoff.detach()),
                    raw_power=float(self.raw_power.detach()))


def native_values(branch, x):
    with torch.no_grad():
        # The architecture deliberately fixes node affines to identity.
        edges = branch.act_fun[0](tensor(x).reshape(-1, 1))[2].sum(dim=2)
        direct = branch(tensor(x).reshape(-1, 1))
        torch.testing.assert_close(edges, direct, atol=1e-13, rtol=0)
        return edges.numpy()


def save_model(path, model, metadata):
    torch.save(dict(config=model.config, state=model.state_dict(), metadata=metadata), path)


def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model = ChargeModel(**saved['config'])
    model.load_state_dict(saved['state'])
    return model, saved


class YieldObjective:
    """Every reference-derived term and scale uses training labels exclusively."""
    def __init__(self, frame, training, parity_weight=.025, energy_weight=.025):
        self.x = tensor(frame[['Z', 'E']].to_numpy())
        self.training = torch.tensor(np.asarray(training, bool))
        self.shape = (frame.E.nunique(), frame.Z.nunique())
        if not np.array_equal(frame.Z.to_numpy().reshape(self.shape),
                              np.tile(np.arange(23, 72), (self.shape[0], 1))):
            raise ValueError('Expected energy-major complete 23..71 charge grid')
        self.y = tensor(frame.Yield.to_numpy())
        self.scale = float(self.y[self.training].max())
        tm = self.training.reshape(self.shape)
        y = self.y.reshape(self.shape)
        self.parity_mask = (tm[:, :-3] & tm[:, 1:-2] & tm[:, 2:-1] & tm[:, 3:]
                            & (y[:, :-3] > .01) & (y[:, 1:-2] > .01)
                            & (y[:, 2:-1] > .01) & (y[:, 3:] > .01))
        self.parity_mask &= tensor(np.arange(23, 69))[None, :].ge(32)
        self.parity_mask &= tensor(np.arange(23, 69))[None, :].le(57)
        es = tensor(np.sort(frame.E.unique()))
        self.low_weight = torch.exp(-(es/2)**2)[:, None].expand(-1, 46)
        # Excluded labels never enter log targets, scales, or derivatives.
        safe = torch.where(tm, y, torch.ones_like(y))
        self.logd = diff3(torch.log(safe.clamp_min(1e-30)))
        pairs = [(i, j) for i in range(self.shape[0]) for j in range(i+1, self.shape[0])]
        self.i = torch.tensor([i for i, j in pairs]); self.j = torch.tensor([j for i, j in pairs])
        self.energy_mask = tm[self.i] & tm[self.j]
        self.delta = safe[self.j]-safe[self.i]
        count = tm.sum(0).clamp_min(1)
        mean = (torch.where(tm, y, torch.zeros_like(y)).sum(0)/count)
        variance = (torch.where(tm, (y-mean)**2, torch.zeros_like(y)).sum(0)/count)
        self.energy_scale = variance.sqrt().clamp_min(.05*self.scale)
        self.parity_weight, self.energy_weight = parity_weight, energy_weight

    def __call__(self, model):
        pred = model(self.x).reshape(self.shape)
        flat = pred.ravel()[self.training]/self.scale
        truth = self.y[self.training]/self.scale
        point = ((flat.clamp_min(1e-30).sqrt()-truth.clamp_min(0).sqrt())**2).mean()+((flat-truth)**2).mean()
        pd = diff3(torch.log(pred.clamp_min(1e-30)))
        parity = (((pd-self.logd)/.25)**2*self.low_weight)[self.parity_mask].mean() if self.parity_mask.any() else point*0
        energy = (((pred[self.j]-pred[self.i]-self.delta)/self.energy_scale)**2)[self.energy_mask].mean() if self.energy_mask.any() else point*0
        return point+self.parity_weight*parity+self.energy_weight*energy


def polynomial_values(coefficients, x):
    return np.column_stack([np.polynomial.polynomial.polyval(x, c) for c in coefficients])


def symbol_predictions(spec, z, e, parity=True):
    z, e = np.broadcast_arrays(np.asarray(z, float), np.asarray(e, float))
    shape = z.shape; z=z.ravel(); e=e.ravel()
    pe = polynomial_values(spec['energy'], 2*e/14-1)
    qa = polynomial_values(spec['asymmetry'], 2*np.abs(z-46)/25-1)[:, 0]
    off = np.asarray(spec['offset'])
    amp=np.exp(np.clip(off[:3]+.5*pe[:, :3], -12, 5))
    mean=off[3:6]+pe[:, 3:6]; mean[:, 2]=46
    width=np.exp(np.clip(off[6:9]+.3*pe[:, 6:9], -1.2, 2.7))
    bg=amp*(np.exp(-.5*((z[:, None]-mean)/width)**2)+np.exp(-.5*((z[:, None]-(92-mean))/width)**2))
    sig=lambda v: 1/(1+np.exp(-v))
    if spec['config']['gate']=='compact':
        gate=np.maximum(1-e/(1+19*sig(spec['raw_cutoff'])), 0)**(1+3*sig(spec['raw_power']))
    else:
        gate=np.exp(-e/(.2+20*sig(spec['raw_cutoff'])))
    a=.85*np.tanh(off[9:12]+pe[:, 9:12]+qa[:, None])*gate[:, None]
    modulation=np.cos(np.pi*z)[:, None]*a if parity else a*0
    return np.sum(bg*(1+modulation), axis=1).reshape(shape)


def extract(model, folder):
    """Fit actual spline edges on disjoint fit/selection/check queries."""
    folder=Path(folder); folder.mkdir(parents=True, exist_ok=False)
    fitx=-1+2*(np.arange(201)+.31)/201
    selx=-1+2*(np.arange(103)+.63)/103
    checkx=np.r_[-1., -1+2*(np.arange(173)+.17)/173, 1.]
    spec=model.specification(); candidates=[]
    for name in ['energy', 'asymmetry']:
        branch=getattr(model, name)
        yf, ys, yc=[native_values(branch, x) for x in [fitx, selx, checkx]]
        coeffs=[]
        for j in range(yf.shape[1]):
            scale=max(float(np.std(yf[:, j])), .05)
            options=[]
            for degree in range(6):
                c=np.polynomial.polynomial.polyfit(fitx, yf[:, j], degree)
                err=float(np.sqrt(np.mean((np.polynomial.polynomial.polyval(selx, c)-ys[:, j])**2))/scale)
                options.append(dict(branch=name, output=j, degree=degree, coefficients=c.tolist(), selection_nrmse=err))
            eligible=[r for r in options if r['selection_nrmse'] <= .01]
            chosen=min(eligible, key=lambda r:r['degree']) if eligible else min(options, key=lambda r:r['selection_nrmse'])
            chosen=copy.deepcopy(chosen)
            chosen['check_nrmse']=float(np.sqrt(np.mean((np.polynomial.polynomial.polyval(checkx, chosen['coefficients'])-yc[:, j])**2))/scale)
            for r in options:
                r['selected']=r['degree']==chosen['degree']
                if r['selected']: r['check_nrmse']=chosen['check_nrmse']
            candidates.extend(options); coeffs.append(chosen['coefficients'])
        spec[name]=coeffs
    (folder/'formula.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
    pd.DataFrame(candidates).to_csv(folder/'edge_candidates.csv', index=False)
    # Independent executable contains no Torch or KAN dependency.
    import inspect
    code='import numpy as np\n\nFORMULA = '+repr(spec)+'\n\n'
    code+=inspect.getsource(polynomial_values)+'\n'+inspect.getsource(symbol_predictions)
    code+='\ndef yield_ze(Z,E,parity=True):\n    return symbol_predictions(FORMULA,Z,E,parity)\n'
    (folder/'formula_numpy.py').write_text(code, encoding='utf-8')
    lines=['# Native parameter function formulas','',
           'These polynomials approximate the actual learned KAN edges. Gaussian shapes and charge parity are supplied priors.',
           'Acceptance is recorded separately in fidelity.json. Full precision is in formula.json.', '',
           'x = 2 E / 14 - 1; u = 2 abs(Z - 46) / 25 - 1.', '']
    for name,var in [('energy','x'),('asymmetry','u')]:
        for j,c in enumerate(spec[name]):
            lines += [f'{name}_{j}({var}) = '+' + '.join(f'({v:.10g}) * {var}^{i}' for i,v in enumerate(c)), '']
    lines += ['Offsets (log-amplitudes, means, log-widths, parity):',str(spec['offset']),'',
              'The third mean is fixed to 46; its energy output/offset are inactive slots.', '',
              'For j=0,1,2: A_j=exp(offset_j+0.5*energy_j); mu_j=offset_(3+j)+energy_(3+j);',
              'sigma_j=exp(offset_(6+j)+0.3*energy_(6+j)); a_j=0.85*tanh(offset_(9+j)+energy_(9+j)+asymmetry_0)*gate(E).',
              'Y=sum_j A_j*[exp(-0.5*((Z-mu_j)/sigma_j)^2)+exp(-0.5*((Z-(92-mu_j))/sigma_j)^2)]*[1+cos(pi*Z)*a_j].',
              'The numerical log-amplitude/log-width clamps are preserved in the independent implementation.']
    sigmoid=lambda v:1/(1+np.exp(-v))
    if spec['config']['gate']=='compact':
        lines += [f'gate(E)=max(1-E/{1+19*sigmoid(spec["raw_cutoff"]):.12g},0)^{1+3*sigmoid(spec["raw_power"]):.12g}.']
    else: lines += [f'gate(E)=exp(-E/{.2+20*sigmoid(spec["raw_cutoff"]):.12g}).']
    (folder/'formula.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return spec


class ShapeGuide:
    """Distance to freely recalibrated formula families, not frozen GEF yields.

    Projection eliminates unconstrained calibration coefficients analytically:
    min_{b0,b1,b2} ||f_theta(t)-b0-b1*t-b2*f_G(t)||^2.
    Neither gate cutoff/power nor offsets are constrained.
    """
    def __init__(self, spec):
        self.t=tensor(np.linspace(-1, 1, 61))
        self.projectors={}
        for name in ['energy', 'asymmetry']:
            phi=polynomial_values(spec[name], self.t.numpy())
            ps=[]
            for j in range(phi.shape[1]):
                basis=np.column_stack([np.ones(61), self.t.numpy(), phi[:, j]])
                u,s,_=np.linalg.svd(basis, full_matrices=False)
                q=u[:, s>s[0]*1e-9]
                ps.append(q@q.T)
            self.projectors[name]=tensor(np.stack(ps))

    def loss(self, model, energy=False, parity=False):
        total=model.offset.sum()*0
        for name, enabled in [('energy', energy), ('asymmetry', parity)]:
            if not enabled: continue
            values=getattr(model, name)(self.t[:, None]).T
            if name=='energy':
                # Shape/position/width only; energy dependence of parity is free.
                values=values[:9]; projectors=self.projectors[name][:9]
            else: projectors=self.projectors[name]
            residual=values-torch.einsum('kij,kj->ki', projectors, values)
            total=total+(residual**2).mean()
        return total


def fit(model, frame, train, validation, *, steps=1200, lbfgs=50, guide=None,
        guide_energy=False, guide_parity=False, guide_weight=1., progress=None):
    obj=YieldObjective(frame, train)
    selection=torch.tensor(np.asarray(validation, bool))
    if not selection.any(): raise ValueError('Missing selection set')
    x=tensor(frame[['Z', 'E']].to_numpy()); truth=tensor(frame.Yield.to_numpy())
    params=[p for p in model.parameters() if p.requires_grad]
    history=[]; best=None; best_score=float('inf'); best_step=-1
    colloc=tensor(np.linspace(-1, 1, 41))[:, None]

    def loss():
        value=obj(model)
        # Small curvature preference on learned energy functions, source/target alike.
        f=model.energy(colloc)
        value=value+1e-4*(torch.diff(f, n=2, dim=0)**2).mean()
        if guide is not None:
            value=value+guide_weight*guide.loss(model, energy=guide_energy, parity=guide_parity)
        return value

    def assess(step):
        nonlocal best,best_score,best_step
        with torch.no_grad():
            p=model(x)
            score=float(torch.mean((p[selection]-truth[selection])**2).sqrt())
            tr=float(torch.mean((p[torch.tensor(train)]-truth[torch.tensor(train)])**2).sqrt())
            value=float(loss())
        if not np.isfinite(value+score): raise FloatingPointError('Nonfinite fit')
        history.append(dict(step=step, objective=value, train_rmse=tr, validation_rmse=score))
        if score<best_score:
            best={k:v.detach().clone() for k,v in model.state_dict().items()};best_score=score;best_step=step
        if progress and (step==0 or step%400==0): progress(step, tr, score)

    assess(0)
    opt=torch.optim.Adam(params, lr=.025)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1), eta_min=.001)
    for step in range(1, steps+1):
        opt.zero_grad();value=loss();value.backward();torch.nn.utils.clip_grad_norm_(params, 3.);opt.step();sched.step()
        if step%20==0 or step==steps: assess(step)
    opt=torch.optim.LBFGS(params, lr=.5, max_iter=12, history_size=30,
                         line_search_fn='strong_wolfe', tolerance_grad=1e-10, tolerance_change=1e-12)
    for i in range(lbfgs):
        def closure():
            opt.zero_grad();value=loss();value.backward();return value
        opt.step(closure);assess(steps+i+1)
    last={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    return dict(best_step=best_step, validation_rmse=best_score,
                parameters=sum(p.numel() for p in params)), history, last


def metrics(frame, prediction, masks):
    y=frame.Yield.to_numpy(); prediction=np.asarray(prediction)
    result={}
    for name,mask in masks.items():
        mask=np.asarray(mask, bool)
        result[name+'_rmse']=float(np.sqrt(np.mean((prediction[mask]-y[mask])**2)))
        result[name+'_nrmse']=result[name+'_rmse']/max(float(np.std(y[mask])), .01)
    return result


def diagnostics(frame, prediction):
    rows=[]
    for e, idx in frame.groupby('E').groups.items():
        g=frame.loc[idx]; y=g.Yield.to_numpy(); p=np.asarray(prediction)[idx]
        z=g.Z.to_numpy(); base=(-1.)**z[:-3]
        mask=(z[:-3]>=32)&(z[:-3]<=57)
        mask &= np.minimum.reduce([y[:-3],y[1:-2],y[2:-1],y[3:]])>.01
        mask &= np.minimum.reduce([p[:-3],p[1:-2],p[2:-1],p[3:]])>1e-10
        ld=lambda v:base*diff3(np.log(np.maximum(v,1e-30)))
        d=lambda v:base*diff3(v)
        rows.append(dict(E=e, rmse=float(np.sqrt(np.mean((p-y)**2))), total=float(p.sum()),
                         log_parity_rmse=float(np.sqrt(np.mean((ld(p)[mask]-ld(y)[mask])**2))),
                         log_parity_reference_rms=float(np.sqrt(np.mean(ld(y)[mask]**2))),
                         log_parity_prediction_rms=float(np.sqrt(np.mean(ld(p)[mask]**2))),
                         d3_rmse=float(np.sqrt(np.mean((d(p)[mask]-d(y)[mask])**2))),
                         windows=int(mask.sum())))
    return rows


def fidelity(model, spec):
    checks={}
    for label,zs,es in [('integer',np.arange(23,72),np.linspace(0,14,119)),
                        ('continuous',np.linspace(23,71,193),np.linspace(0,14,37))]:
        z,e=np.meshgrid(zs,es); x=tensor(np.column_stack([z.ravel(),e.ravel()]))
        with torch.no_grad(): y=model(x).numpy().reshape(z.shape)
        p=symbol_predictions(spec,z,e)
        checks[label+'_nrmse']=float(np.sqrt(np.mean((p-y)**2))/max(np.std(y),.01))
        if label=='integer':
            checks['max_energy_slice_nrmse']=float(np.max(np.sqrt(np.mean((p-y)**2,axis=1))/np.maximum(np.std(y,axis=1),.01)))
            yd,pd=diff3(y),diff3(p)
            checks['d3_relative_error']=float(np.sqrt(np.mean((pd-yd)**2))/max(np.sqrt(np.mean(yd**2)),.01))
            curves=[]
            for zz in [38,40,46,50,54,56]:
                i=int(zz-23); scale=max(np.std(y[:,i]),.02*np.max(y))
                curves.append(float(np.sqrt(np.mean((p[:,i]-y[:,i])**2))/scale))
            checks['energy_curve_nrmse']=curves
    checks['accepted']=bool(max(checks['integer_nrmse'],checks['continuous_nrmse'],
                                    checks['max_energy_slice_nrmse'],*checks['energy_curve_nrmse'])<=.05
                                 and checks['d3_relative_error']<=.1)
    return checks
