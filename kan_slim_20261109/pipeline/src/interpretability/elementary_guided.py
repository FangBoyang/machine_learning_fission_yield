"""Basic ReLU/tanh edges; GEF formula priors act on output descriptors only."""
from __future__ import annotations
import copy
import math
import numpy as np
import torch
from torch import nn
from .gef_guided import tensor, diff3, symbol_predictions


class ElementaryLayer(nn.Module):
    def __init__(self, inputs, outputs, activation):
        super().__init__()
        self.activation = activation
        self.a = nn.Parameter(torch.randn(outputs, inputs, dtype=torch.float64)/math.sqrt(inputs))
        self.b = nn.Parameter(torch.empty(outputs, inputs, dtype=torch.float64).uniform_(.5, 2.))
        self.c = nn.Parameter(torch.empty(outputs, inputs, dtype=torch.float64).uniform_(-1., 1.))
        self.bias = nn.Parameter(torch.zeros(outputs, dtype=torch.float64))

    def forward(self, x):
        v = x[:, None, :]*self.b+self.c
        v = torch.relu(v) if self.activation == 'relu' else torch.tanh(v)
        return (self.a*v).sum(-1)+self.bias


class ElementaryNet(nn.Module):
    """Two elementary edge layers, linear readout, generic positive output.

    No GEF formula, pretrained tensor, parity feature, mirror mapping, peak
    function, or parity cutoff is part of this forward graph.
    """
    def __init__(self, activation='relu', seed=1, widths=(24,12), scale=20.):
        super().__init__()
        if activation not in ['relu', 'tanh']: raise ValueError(activation)
        self.config = dict(activation=activation, seed=seed, widths=list(widths), scale=float(scale))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.layers = nn.ModuleList([ElementaryLayer(2,widths[0],activation),
                                         ElementaryLayer(widths[0],widths[1],activation)])
            self.readout = nn.Linear(widths[1],1,dtype=torch.float64)
            with torch.no_grad():
                self.readout.weight.normal_(0,.3/math.sqrt(widths[1]))
                self.readout.bias.fill_(-3.)
        self.register_buffer('output_scale',tensor(scale))

    def forward(self, ze):
        x = torch.stack([(ze[:,0]-47)/24, (ze[:,1]-7)/7],dim=1)
        for layer in self.layers: x = layer(x)
        return self.output_scale*torch.nn.functional.softplus(self.readout(x).squeeze(-1))


class PointObjective:
    """Both terms fit target points only; no derivative/GEF/curvature loss."""
    def __init__(self, frame, training):
        train = frame.loc[np.asarray(training,bool)]
        self.x = tensor(train[['Z','E']].to_numpy())
        self.y = tensor(train.Yield.to_numpy())
        self.scale = float(self.y.max())

    def __call__(self, model):
        p = model(self.x)/self.scale; y = self.y/self.scale
        return ((p-y)**2).mean()+((p.clamp_min(1e-30).sqrt()-y.clamp_min(0).sqrt())**2).mean()


def projector(template, coordinate):
    """Orthogonal projector on span(1, coordinate, template)."""
    basis = np.column_stack([np.ones(len(coordinate)),coordinate,template])
    u,s,_ = np.linalg.svd(basis,full_matrices=False)
    q = u[:,s>s[0]*1e-9]
    return q@q.T


def smooth_charge(y):
    return (y[..., :-2]+2*y[..., 1:-1]+y[..., 2:])/4


class OutputFormulaGuide:
    """Adjustable output-shape prior, independent of hidden-edge identities.

    Energy: charge-smoothed output curves at each Z, freely affine-calibrated
    against the accepted full GEF formula. Parity: signed D3 across core Z at
    low energy, with independent offset/slope/amplitude calibration per energy.
    Both permit source multiplier zero and negative; no GEF yield replay.
    """
    def __init__(self, formula, scale, energy_points=29):
        energies = np.linspace(0,14,energy_points)
        low = np.array([0.,.5,1.,2.])
        self.energy_indices = np.arange(len(energies))
        all_e = np.unique(np.r_[energies,low]); zs = np.arange(23,72)
        self.energy_indices = np.searchsorted(all_e,energies)
        self.low_indices = np.searchsorted(all_e,low)
        self.shape = (len(all_e),len(zs))
        e,z = np.meshgrid(all_e,zs,indexing='ij')
        self.x = tensor(np.column_stack([z.ravel(),e.ravel()]))
        source = tensor(symbol_predictions(formula,z,e))
        sy = smooth_charge(source[self.energy_indices]).numpy().T
        coord = 2*energies/14-1
        self.energy_projection = tensor(np.stack([projector(row,coord) for row in sy]))
        self.energy_scale = tensor(np.maximum(sy.std(axis=1),.05*scale))
        self.core = np.flatnonzero((zs[:-3]>=32)&(zs[:-3]<=57))
        self.sign = tensor((-1.)**zs[:-3])
        py = (diff3(source[self.low_indices])*self.sign)[:,self.core].numpy()
        u = (zs[:-3][self.core]+1.5-46)/14
        self.parity_projection = tensor(np.stack([projector(row,u) for row in py]))
        self.parity_scale = tensor(np.maximum(np.sqrt(np.mean(py**2,axis=1)),.05*scale))
        self.low_weights = tensor(np.exp(-(low/2)**2))

    def descriptors(self, model):
        y = model(self.x).reshape(self.shape)
        energy = smooth_charge(y[self.energy_indices]).T
        parity = (diff3(y[self.low_indices])*self.sign)[:,self.core]
        return energy,parity

    def __call__(self, model):
        energy,parity = self.descriptors(model)
        er = energy-torch.einsum('kij,kj->ki',self.energy_projection,energy)
        pr = parity-torch.einsum('kij,kj->ki',self.parity_projection,parity)
        le = ((er/self.energy_scale[:,None])**2).mean()
        lp = ((((pr/self.parity_scale[:,None])**2).mean(1))*self.low_weights).mean()
        return le,lp


def save_model(path, model, metadata):
    torch.save(dict(config=model.config,state=copy.deepcopy(model.state_dict()),metadata=metadata),path)


def load_model(path):
    obj = torch.load(path,map_location='cpu',weights_only=False)
    model = ElementaryNet(**obj['config']);model.load_state_dict(obj['state'])
    return model,obj


def fit(model, frame, training, validation=None, steps=3000, lbfgs=60, guide=None,
        guide_weight=.02, progress=None, lr=.01, eta_min=.0005):
    full_data = validation is None
    if full_data and not np.asarray(training, bool).all():
        raise ValueError('Full-data mode requires every target row in the point loss')
    obj = PointObjective(frame,training)
    if not full_data:
        vf = frame.loc[np.asarray(validation,bool)]
        vx,vy = tensor(vf[['Z','E']].to_numpy()),tensor(vf.Yield.to_numpy())
    best=None; best_score=float('inf');best_step=-1;history=[]
    def losses():
        point = obj(model)
        if guide is None: return point,point,point*0,point*0
        energy,parity = guide(model)
        return point+guide_weight*(energy+parity),point,energy,parity
    def assess(step):
        nonlocal best,best_score,best_step
        with torch.no_grad():
            value,point,energy,parity=losses()
            train=float(((model(obj.x)-obj.y)**2).mean().sqrt())
            score = float(value) if full_data else float(((model(vx)-vy)**2).mean().sqrt())
        if not np.isfinite(float(value)+train+score):raise FloatingPointError('Nonfinite loss')
        row=dict(step=step,objective=float(value),point_loss=float(point),energy_penalty=float(energy),
                 parity_penalty=float(parity),train_rmse=train)
        if not full_data: row['validation_rmse'] = score
        history.append(row)
        if score<best_score:
            best_score=score;best_step=step;best=copy.deepcopy(model.state_dict())
        if progress and (step==0 or step%500==0):progress(row)
    assess(0)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(steps,1),eta_min=eta_min)
    for step in range(1,steps+1):
        opt.zero_grad();losses()[0].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step();sched.step()
        if step%25==0 or step==steps:assess(step)
    opt=torch.optim.LBFGS(model.parameters(),lr=.5,max_iter=10,history_size=30,
                         line_search_fn='strong_wolfe',tolerance_grad=1e-10,tolerance_change=1e-12)
    for k in range(lbfgs):
        def closure():
            opt.zero_grad();value=losses()[0];value.backward();return value
        opt.step(closure);assess(steps+k+1)
    last=copy.deepcopy(model.state_dict());model.load_state_dict(best)
    info = dict(best_step=best_step, parameters=sum(p.numel() for p in model.parameters()))
    info['selected_objective' if full_data else 'validation_rmse'] = best_score
    if full_data: info['selection'] = 'full-data training objective'
    return info,history,last
