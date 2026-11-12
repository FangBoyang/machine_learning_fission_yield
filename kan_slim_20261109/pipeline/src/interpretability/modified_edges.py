"""GEF-trained edges, exact piecewise analytic replacement, anchored transfer.

No Gaussian, parity, reflection or energy-decay form occurs in this forward
graph. The common anchored architecture is an experimental design assumption.
Attribution is in the pre-softplus coordinate, not an additive physical-mode
decomposition of the yield. Source constants are frozen; edge affine adapters
and node biases are fitted to the target.
"""
from __future__ import annotations
import copy
import inspect
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .charge_depth import make_model, folded_affines

DTYPE = torch.float64
WIDTH = [2, 4, 2, 1]


def tensor(x):
    return torch.as_tensor(x, dtype=DTYPE)


def encode(ze):
    return (ze-tensor([47., 7.]))/tensor([24., 7.])


class NumericalSource(nn.Module):
    def __init__(self, seed=1, grids=(24, 5, 5), scale=20.):
        super().__init__()
        self.config = dict(seed=seed, grids=list(grids), scale=scale)
        self.core = make_model(WIDTH, list(grids), seed)
        with torch.no_grad():
            self.core.node_bias[-1].fill_(-3.)
        self.scale = float(scale)

    def raw(self, ze):
        return self.core(encode(ze))[:, 0]

    def forward(self, ze):
        return self.scale*F.softplus(self.raw(ze))


def compile_exact(model):
    """Recover each cubic on every extended knot interval using four points.

    Sampling the actual spline also preserves pykan's outer support behavior,
    which SciPy's default B-spline extrapolation would not reproduce.
    """
    forms = []
    u = np.array([.125, .375, .625, .875])
    inverse = np.linalg.inv(np.vander(u, 4, increasing=True))
    affines = folded_affines(model.core)
    for layer, affine in zip(model.core.act_fun, affines):
        knots = layer.grid.detach().numpy()
        points = knots[:, :-1, None]+np.diff(knots)[:, :, None]*u
        x = tensor(points.transpose(1, 2, 0).reshape(-1, knots.shape[0]))
        base = (layer.scale_base*layer.mask).detach().numpy().T
        with torch.no_grad():
            values = layer(x)[2].numpy()
        values -= F.silu(x).numpy()[:, None, :]*base[None]
        values *= np.asarray(affine['scale'])[None, :, None]
        values = values.reshape(knots.shape[1]-1, 4, *values.shape[1:])
        coeff = np.einsum('pq,kqoi->oikp', inverse, values)
        forms.append(dict(knots=knots.tolist(), coefficients=coeff.tolist(),
            base=(base*np.asarray(affine['scale'])[:, None]).tolist(), bias=affine['bias']))
    return dict(format='exact_piecewise_silu_v1', width=WIDTH, scale=model.scale,
                layers=forms, source_config=model.config)


class EdgeLayer(nn.Module):
    def __init__(self, ni, no, kind, formula=None):
        super().__init__()
        self.kind = kind
        if kind == 'modified':
            self.register_buffer('knots', tensor(formula['knots'])[None].expand(no, -1, -1).contiguous())
            self.register_buffer('coefficients', tensor(formula['coefficients']))
            self.register_buffer('base', tensor(formula['base']))
            self.a = nn.Parameter(torch.ones(no, ni, dtype=DTYPE))
            self.b = nn.Parameter(torch.ones(no, ni, dtype=DTYPE))
            self.c = nn.Parameter(torch.zeros(no, ni, dtype=DTYPE))
            self.bias = nn.Parameter(tensor(formula['bias']).clone())
        else:
            self.a = nn.Parameter(torch.randn(no, ni, dtype=DTYPE)/np.sqrt(ni))
            self.b = nn.Parameter(torch.empty(no, ni, dtype=DTYPE).uniform_(.5, 2.))
            self.c = nn.Parameter(torch.empty(no, ni, dtype=DTYPE).uniform_(-1., 1.))
            self.bias = nn.Parameter(torch.zeros(no, dtype=DTYPE))

    def edge_values(self, x):
        t = x[:, None, :]*self.b+self.c
        if self.kind == 'modified':
            batch, no, ni = t.shape
            knots = self.knots.reshape(no*ni, -1)
            q = t.permute(1, 2, 0).reshape(no*ni, batch).contiguous()
            idx = torch.searchsorted(knots, q, right=True)-1
            idx = idx.clamp(0, knots.shape[1]-2)
            left = torch.gather(knots, 1, idx)
            right = torch.gather(knots, 1, idx+1)
            u = (q-left)/(right-left)
            coeff = self.coefficients.reshape(no*ni, -1, 4)
            selected = torch.gather(coeff, 1, idx[..., None].expand(-1, -1, 4))
            p = ((selected[..., 3]*u+selected[..., 2])*u+selected[..., 1])*u+selected[..., 0]
            inside = (q >= knots[:, :1]) & (q < knots[:, -1:])
            p = (p*inside).reshape(no, ni, batch).permute(2, 0, 1)
            value = p+self.base*F.silu(t)
        elif self.kind == 'tanh':
            value = torch.tanh(t)
        elif self.kind == 'relu':
            value = F.relu(t)
        else:
            raise ValueError(self.kind)
        return self.a*value

    def forward(self, x):
        return self.edge_values(x).sum(-1)+self.bias

    def export(self):
        out = dict(kind=self.kind, a=self.a.detach().numpy().tolist(),
                   b=self.b.detach().numpy().tolist(), c=self.c.detach().numpy().tolist(),
                   bias=self.bias.detach().numpy().tolist())
        if self.kind == 'modified':
            out.update(knots=self.knots[0].numpy().tolist(),
                       coefficients=self.coefficients.numpy().tolist(), base=self.base.numpy().tolist())
        return out


class EdgeCore(nn.Module):
    def __init__(self, kind, seed=1, formula=None):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.layers = nn.ModuleList([EdgeLayer(ni, no, kind,
                None if formula is None else formula['layers'][l])
                for l, (ni, no) in enumerate(zip(WIDTH[:-1], WIDTH[1:]))])
            if kind != 'modified':
                self.layers[-1].bias.data.fill_(-3.)

    def forward(self, ze):
        h = encode(ze)
        for layer in self.layers:
            h = layer(h)
        return h[:, 0]

    def export(self):
        return [layer.export() for layer in self.layers]


class AnchoredModel(nn.Module):
    """Y=s*softplus(B(Z,E*)+D(Z,E)-D(Z,E*)).

    The same two cores exist in every arm. At E*, only the baseline core
    affects the prediction. Energy ablation means replacing the ENTIRE D core,
    not labelling first-layer E edges as mechanisms.
    """
    def __init__(self, baseline_kind, energy_kind, seed=1, formula=None, anchor=14., scale=20.):
        super().__init__()
        self.config = dict(baseline_kind=baseline_kind, energy_kind=energy_kind,
                           seed=seed, anchor=anchor, scale=scale)
        self.baseline = EdgeCore(baseline_kind, seed, formula if baseline_kind == 'modified' else None)
        self.energy = EdgeCore(energy_kind, seed+1000, formula if energy_kind == 'modified' else None)
        self.anchor, self.scale = float(anchor), float(scale)

    def components(self, ze):
        reference = torch.stack([ze[:, 0], torch.full_like(ze[:, 1], self.anchor)], -1)
        baseline = self.baseline(reference)
        delta = self.energy(ze)-self.energy(reference)
        return baseline, delta

    def forward(self, ze):
        baseline, delta = self.components(ze)
        return self.scale*F.softplus(baseline+delta)

    def export(self):
        return dict(format='anchored_modified_edges_v1', config=self.config,
                    baseline=self.baseline.export(), energy=self.energy.export())


def numpy_core(layers, ze):
    h = (np.asarray(ze)-np.array([47., 7.]))/np.array([24., 7.])
    for layer in layers:
        a, b, c = [np.asarray(layer[k]) for k in ['a', 'b', 'c']]
        t = h[:, None, :]*b+c
        if layer['kind'] == 'modified':
            value = np.zeros_like(t)
            knots, coeff, base = [np.asarray(layer[k]) for k in ['knots', 'coefficients', 'base']]
            for j in range(t.shape[1]):
                for i in range(t.shape[2]):
                    q = t[:, j, i]
                    idx = np.clip(np.searchsorted(knots[i], q, side='right')-1, 0, len(knots[i])-2)
                    u = (q-knots[i, idx])/(knots[i, idx+1]-knots[i, idx])
                    cc = coeff[j, i, idx]
                    p = ((cc[:, 3]*u+cc[:, 2])*u+cc[:, 1])*u+cc[:, 0]
                    inside = (q >= knots[i, 0]) & (q < knots[i, -1])
                    value[:, j, i] = p*inside+base[j, i]*q*np.exp(-np.logaddexp(0., -q))
        elif layer['kind'] == 'tanh':
            value = np.tanh(t)
        else:
            value = np.maximum(t, 0.)
        h = (a*value).sum(-1)+np.asarray(layer['bias'])
    return h[:, 0]


def numpy_predict(formula, z, e):
    z, e = np.broadcast_arrays(np.asarray(z, float), np.asarray(e, float))
    ze = np.column_stack([z.ravel(), e.ravel()])
    reference = np.column_stack([z.ravel(), np.full(z.size, formula['config']['anchor'])])
    baseline = numpy_core(formula['baseline'], reference)
    delta = numpy_core(formula['energy'], ze)-numpy_core(formula['energy'], reference)
    return (formula['config']['scale']*np.logaddexp(0., baseline+delta)).reshape(z.shape)


def export_standalone(folder, formula):
    folder = Path(folder)
    (folder/'formula.json').write_text(json.dumps(formula, indent=2), encoding='utf-8')
    code = 'import json\nfrom pathlib import Path\nimport numpy as np\n\n'
    code += inspect.getsource(numpy_core)+'\n'+inspect.getsource(numpy_predict)
    code += "\nFORMULA=json.loads(Path(__file__).with_name('formula.json').read_text())\ndef yield_ze(Z,E):\n    return numpy_predict(FORMULA,Z,E)\n"
    (folder/'formula_numpy.py').write_text(code, encoding='utf-8')


def save_model(path, model, metadata):
    torch.save(dict(config=model.config, state=model.state_dict(), formula=model.export(), metadata=metadata), path)


def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    # The source polynomial buffers are identical in either modified branch.
    form = None
    for name in ['baseline', 'energy']:
        layers = saved['formula'][name]
        if layers[0]['kind'] == 'modified':
            form = dict(layers=layers)
            break
    model = AnchoredModel(**saved['config'], formula=form)
    model.load_state_dict(saved['state'], strict=True)
    return model, saved
