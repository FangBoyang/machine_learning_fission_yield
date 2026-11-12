"""Fixed GEF edge shapes; only external connection weights and node biases adapt.

The supplied parity feature is a disclosed structural prior shared by controls.
No peak number, mirror symmetry, energy damping law, or cutoff is imposed.
"""
from __future__ import annotations
import copy
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from kan import KAN
from kan.KANLayer import KANLayer
from .modified_edges import EdgeLayer, compile_exact, tensor
from .symbolic import evaluate_torch

WIDTH = [3, 4, 2, 1]


def features(ze, parity=True):
    return torch.stack([(ze[:, 0]-47)/24, (ze[:, 1]-7)/7,
                        torch.cos(torch.pi*ze[:, 0]) if parity else ze[:, 0]*0], -1)


class FeatureLayer(nn.Module):
    def __init__(self, grids, seed):
        super().__init__()
        self.k = 3
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+2000)
            self.parts = nn.ModuleList([KANLayer(1, 4, num=g, k=3, grid_eps=1.,
                noise_scale=.1).double() for g in grids])
        knots = np.unique(np.concatenate([p.grid.detach().numpy().ravel() for p in self.parts]))
        self.register_buffer('grid', tensor(np.tile(knots, (3, 1))))

    @property
    def scale_base(self):
        return torch.cat([p.scale_base for p in self.parts])

    @property
    def mask(self):
        return torch.cat([p.mask for p in self.parts])

    def forward(self, x):
        v = [p(x[:, i:i+1]) for i, p in enumerate(self.parts)]
        return (sum(p[0] for p in v), *[torch.cat([p[j] for p in v], dim=2) for j in [1, 2, 3]])


class PriorSource(nn.Module):
    def __init__(self, seed=1, energy_grid=3, scale=20.):
        super().__init__()
        self.config = dict(seed=seed, energy_grid=energy_grid, scale=scale)
        self.core = KAN(width=list(WIDTH), grid=[12, 5, 5], k=3, seed=seed,
            grid_eps=1., base_fun='silu', grid_range=[-1., 1.], affine_trainable=True,
            symbolic_enabled=False, auto_save=False, save_act=False).double()
        self.core.act_fun[0] = FeatureLayer([12, energy_grid, 1], seed)
        for name, p in self.core.named_parameters():
            if name.startswith('symbolic_fun.'):
                p.requires_grad_(False)
        with torch.no_grad():
            self.core.node_bias[-1].fill_(-3.)
        self.scale = float(scale)

    def raw(self, ze):
        return self.core(features(ze))[:, 0]

    def forward(self, ze):
        return self.scale*F.softplus(self.raw(ze))

    def export_edges(self):
        result = compile_exact(self)
        result['width'] = WIDTH
        result['features'] = ['(Z-47)/24', '(E-7)/7', 'cos(pi*Z)']
        return result


class FixedLayer(EdgeLayer):
    def __init__(self, ni, no, kind, formula=None):
        # No per-edge input affine parameters exist in this class.
        super().__init__(ni, no, kind, formula)
        del self.b
        del self.c
        self.register_buffer('b', torch.ones(no, ni, dtype=torch.float64))
        self.register_buffer('c', torch.zeros(no, ni, dtype=torch.float64))


class CompactLayer(nn.Module):
    def __init__(self, formula):
        super().__init__()
        self.specs = copy.deepcopy(formula['specs'])
        no, ni = len(self.specs), len(self.specs[0])
        self.a = nn.Parameter(torch.ones(no, ni, dtype=torch.float64))
        self.bias = nn.Parameter(tensor(formula['bias']).clone())

    def edge_values(self, x):
        return self.a*torch.stack([torch.stack([evaluate_torch(s, x[:, i])
            for i, s in enumerate(row)], -1) for row in self.specs], 1)

    def forward(self, x):
        return self.edge_values(x).sum(-1)+self.bias

    def export(self):
        return dict(kind='compact', specs=copy.deepcopy(self.specs),
                    a=self.a.detach().tolist(), bias=self.bias.detach().tolist())


class FixedCore(nn.Module):
    def __init__(self, kind, seed=1, formula=None, parity=True):
        super().__init__()
        self.parity = parity
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if kind == 'modified' and formula['format'] == 'compact_fixed_edges_v1':
                self.layers = nn.ModuleList([CompactLayer(f) for f in formula['layers']])
            else:
                self.layers = nn.ModuleList([FixedLayer(ni, no, kind,
                    formula['layers'][l] if kind == 'modified' else None)
                    for l, (ni, no) in enumerate(zip(WIDTH[:-1], WIDTH[1:]))])
            if kind != 'modified':
                self.layers[-1].bias.data.fill_(-3.)
            if kind == 'relu':
                # Fixed domain shift: ReLU(x) would erase all Z<47 and E<7
                # before any trainable mixing. This constant is never fitted.
                self.layers[0].c[:, :2].fill_(1.)

    def forward(self, ze):
        h = features(ze, self.parity)
        for layer in self.layers:
            h = layer(h)
        return h[:, 0]

    def export(self):
        return [layer.export() for layer in self.layers]


class FixedModel(nn.Module):
    """Two fixed-shape cores, 58 external weights/biases, latent attribution."""
    def __init__(self, baseline_kind, energy_kind, seed=1, formula=None,
                 anchor=14., scale=20., parity=True):
        super().__init__()
        self.config = dict(baseline_kind=baseline_kind, energy_kind=energy_kind,
            seed=seed, anchor=anchor, scale=scale, parity=parity)
        self.source_formula = copy.deepcopy(formula)
        self.baseline = FixedCore(baseline_kind, seed, formula, parity)
        self.energy = FixedCore(energy_kind, seed+1000, formula, parity)
        self.anchor, self.scale = float(anchor), float(scale)

    def components(self, ze):
        ref = torch.stack([ze[:, 0], torch.full_like(ze[:, 1], self.anchor)], -1)
        return self.baseline(ref), self.energy(ze)-self.energy(ref)

    def forward(self, ze):
        b, d = self.components(ze)
        return self.scale*F.softplus(b+d)

    def export(self):
        return dict(format='fixed_shape_transfer_v1', config=self.config,
                    baseline=self.baseline.export(), energy=self.energy.export())


def shape_digest(model):
    """Include every frozen coefficient, input-affine buffer and compact spec."""
    h = hashlib.sha256()
    for name, value in sorted(model.named_buffers()):
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    for name, layer in model.named_modules():
        if isinstance(layer, CompactLayer):
            h.update(name.encode())
            h.update(json.dumps(layer.specs, sort_keys=True).encode())
    return h.hexdigest()


def numpy_edge(spec, x):
    if spec['kind'] == 'sum':
        return sum(numpy_edge(t, x) for t in spec['terms'])
    t = (x-spec['center'])/spec['scale']
    values = [t**i for i in range(spec['degree']+1)]
    p, kind = spec['parameters'], spec['kind']
    if kind in ('harmonic', 'harmonic_gaussian'):
        values += [np.sin(p[0]*t), np.cos(p[0]*t)]
    if kind in ('gaussian', 'tanh', 'lorentzian'):
        u = (t-p[0])/p[1]
        values += [np.exp(-u*u) if kind == 'gaussian' else np.tanh(u) if kind == 'tanh' else 1/(1+u*u)]
    if kind == 'gaussian_sum':
        values += [np.exp(-((t-c)/w)**2) for c, w in zip(p[::2], p[1::2])]
    if kind == 'harmonic_gaussian':
        values += [np.exp(-((t-p[1])/p[2])**2)]
    return sum(c*v for c, v in zip(spec['coefficients'], values))


def numpy_core(layers, ze, parity=True):
    z, e = np.asarray(ze).T
    h = np.column_stack([(z-47)/24, (e-7)/7, np.cos(np.pi*z) if parity else z*0])
    for layer in layers:
        a = np.asarray(layer['a'])
        if layer['kind'] == 'compact':
            value = np.stack([np.stack([numpy_edge(s, h[:, i]) for i, s in enumerate(row)], -1)
                              for row in layer['specs']], 1)
        else:
            # Input affines are fixed buffers: modified/tanh use 1/0; the
            # first ReLU layer shifts Z/E by +1 to retain their full domain.
            assert np.all(np.asarray(layer['b']) == 1)
            t = h[:, None, :]+np.asarray(layer['c'])
            if layer['kind'] == 'modified':
                value = np.zeros_like(t)
                knots, coeff, base = [np.asarray(layer[k]) for k in ['knots', 'coefficients', 'base']]
                for j in range(t.shape[1]):
                    for i in range(t.shape[2]):
                        q = t[:, j, i]
                        idx = np.clip(np.searchsorted(knots[i], q, side='right')-1, 0, len(knots[i])-2)
                        u = (q-knots[i, idx])/(knots[i, idx+1]-knots[i, idx])
                        c = coeff[j, i, idx]
                        p = ((c[:, 3]*u+c[:, 2])*u+c[:, 1])*u+c[:, 0]
                        inside = (q >= knots[i, 0]) & (q < knots[i, -1])
                        value[:, j, i] = p*inside+base[j, i]*q*np.exp(-np.logaddexp(0., -q))
            else:
                value = np.tanh(t) if layer['kind'] == 'tanh' else np.maximum(t, 0.)
        h = (a*value).sum(-1)+np.asarray(layer['bias'])
    return h[:, 0]


def numpy_predict(formula, z, e):
    z, e = np.broadcast_arrays(np.asarray(z, float), np.asarray(e, float))
    ze = np.column_stack([z.ravel(), e.ravel()])
    ref = np.column_stack([z.ravel(), np.full(z.size, formula['config']['anchor'])])
    p = formula['config']['parity']
    raw = numpy_core(formula['baseline'], ref, p)+numpy_core(formula['energy'], ze, p)-numpy_core(formula['energy'], ref, p)
    return (formula['config']['scale']*np.logaddexp(0., raw)).reshape(z.shape)


def export_standalone(folder, formula):
    folder = Path(folder)
    (folder/'formula.json').write_text(json.dumps(formula, indent=2), encoding='utf-8')
    code = 'import json\nfrom pathlib import Path\nimport numpy as np\n\n'
    code += '\n\n'.join(inspect.getsource(f) for f in [numpy_edge, numpy_core, numpy_predict])
    code += "\nFORMULA=json.loads(Path(__file__).with_name('formula.json').read_text())\ndef yield_ze(Z,E):\n    return numpy_predict(FORMULA,Z,E)\n"
    (folder/'formula_numpy.py').write_text(code, encoding='utf-8')


def save_model(path, model, metadata):
    torch.save(dict(config=model.config, source_formula=model.source_formula,
                    state=model.state_dict(), metadata=metadata), path)


def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model = FixedModel(**saved['config'], formula=saved['source_formula'])
    model.load_state_dict(saved['state'], strict=True)
    return model, saved
