"""Arbitrary-depth additive KAN helpers for the W charge-yield experiment.

The historical single-hidden-layer pilot remains unchanged. This module
records depth explicitly and folds both pykan node affines at every layer.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from kan import KAN

from .charge_pilot import snapshot, metrics as pilot_metrics
from .charge_formula import AnalyticEdge
from .symbolic import evaluate


def make_model(width, grid=5, seed=1, base_fun='silu'):
    width = list(width)
    if len(width) < 3 or width[0] != 2 or width[-1] != 1 or any(type(v) is not int or v < 1 for v in width):
        raise ValueError('Expected additive charge architecture [2, ..., 1]')
    grids = [int(grid)]*(len(width)-1) if isinstance(grid, int) else list(grid)
    if len(grids) != len(width)-1 or any(v < 1 for v in grids):
        raise ValueError('One positive grid size is required per function layer')
    if base_fun not in ('silu', 'identity'):
        raise ValueError('Unsupported numerical base function')
    return KAN(width=width, grid=grids, k=3, seed=seed, grid_eps=1., base_fun=base_fun,
               grid_range=[-1., 1.], affine_trainable=True, symbolic_enabled=False,
               auto_save=False, save_act=False).double()


def state_digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def encode(frame, transform):
    low, high = np.array(transform['lower']), np.array(transform['upper'])
    x = 2*(frame[['Z', 'E']].to_numpy(dtype=float)-low)/(high-low)-1
    return torch.tensor(x, dtype=torch.float64)


def structure(model):
    width = list(model.width_in)
    return dict(width=width, hidden_layers=len(width)-2, function_layers=len(width)-1,
                edges=sum(a*b for a, b in zip(width[:-1], width[1:])),
                active_edges=sum(int((layer.mask != 0).sum()) for layer in model.act_fun),
                numeric_trainable_parameters=sum(p.numel() for name, p in model.named_parameters()
                                                if p.requires_grad and not name.startswith('symbolic_fun.')))


def metrics(model, frame, x, transform):
    score, prediction = pilot_metrics(model, frame, x, transform)
    score.pop('hidden')
    score.update(structure(model))
    return score, prediction


def save_checkpoint(path, model, transform, metadata):
    torch.save(dict(format='charge_additive_depth_v1', model_state=snapshot(model),
                    width=list(model.width_in), grids=[v.num for v in model.act_fun],
                    k=3, base_fun=model.base_fun_name, transform=transform, metadata=metadata), path)


def load_checkpoint(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('format') != 'charge_additive_depth_v1':
        raise ValueError('Not an arbitrary-depth charge checkpoint')
    # Historical v1 checkpoints used SiLU and did not record this field.
    model = make_model(saved['width'], saved['grids'], base_fun=saved.get('base_fun', 'silu'))
    model.load_state_dict(saved['model_state'], strict=True)
    return model, saved


def folded_affines(model):
    return [dict(scale=(model.node_scale[l]*model.subnode_scale[l]).detach().numpy().tolist(),
                 bias=(model.node_bias[l]+model.node_scale[l]*model.subnode_bias[l]).detach().numpy().tolist())
            for l in range(model.depth)]


def native_graph(model, x):
    """Reconstruct the numerical graph independently of MultKAN.forward."""
    h = x
    for layer, affine in zip(model.act_fun, folded_affines(model)):
        edges = layer(h)[2]
        h = edges.sum(dim=2)*torch.tensor(affine['scale'], dtype=h.dtype, device=h.device)+torch.tensor(affine['bias'], dtype=h.dtype, device=h.device)
    return h[:, 0]


def native_samples(model, x, n=241):
    if model.symbolic_enabled:
        raise ValueError('This extractor expects a numerical additive network')
    old = model.save_act
    try:
        model.save_act = True
        with torch.no_grad():
            model(x)
            acts = [a.detach().clone() for a in model.acts]
        records, ranges = [], []
        for l, layer in enumerate(model.act_fun):
            for i in range(model.width_in[l]):
                a = acts[l][:, i]
                low, high = float(a.min()), float(a.max())
                core_low, core_high = float(layer.grid[i, layer.k]), float(layer.grid[i, -layer.k-1])
                ranges.append(dict(layer=l, input=i, minimum=low, maximum=high,
                                   core_low=core_low, core_high=core_high,
                                   outside_core_fraction=float(((a < core_low) | (a > core_high)).double().mean())))
                for j in range(model.width_in[l+1]):
                    if float(layer.mask[i, j]) == 0:
                        continue
                    grid = torch.linspace(low, high, n, dtype=torch.float64)
                    query = acts[l][:1].repeat(n, 1)
                    query[:, i] = grid
                    with torch.no_grad():
                        values = layer(query)[2][:, j, i].numpy()
                    records.append(dict(key=f'L{l}_I{i}_O{j}', layer=l, input=i, output=j,
                                        x=grid.numpy(), y=values))
        return records, ranges
    finally:
        model.save_act = old


class AnalyticDepthKAN(torch.nn.Module):
    def __init__(self, width, specs, affines):
        super().__init__()
        self.width = list(width)
        self.edges = torch.nn.ModuleDict({key: AnalyticEdge(spec) for key, spec in specs.items()})
        self.scales = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(a['scale'], dtype=torch.float64)) for a in affines])
        self.biases = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(a['bias'], dtype=torch.float64)) for a in affines])

    def forward(self, x):
        h = x
        for l, (ni, no) in enumerate(zip(self.width[:-1], self.width[1:])):
            outputs = []
            for j in range(no):
                value = torch.zeros_like(h[:, 0])
                for i in range(ni):
                    key = f'L{l}_I{i}_O{j}'
                    if key in self.edges:
                        value = value+self.edges[key](h[:, i])
                outputs.append(value)
            h = torch.stack(outputs, dim=1)*self.scales[l]+self.biases[l]
        return h[:, 0]

    def export(self, transform):
        return dict(format='charge_analytic_depth_v1', width=self.width, transform=copy.deepcopy(transform),
                    edges={key: edge.export() for key, edge in self.edges.items()},
                    affines=[dict(scale=s.detach().numpy().tolist(), bias=b.detach().numpy().tolist())
                             for s, b in zip(self.scales, self.biases)])


def evaluate_formula(formula, z, e, physical=True):
    z, e = np.broadcast_arrays(np.asarray(z, float), np.asarray(e, float))
    shape = z.shape
    t = formula['transform']
    h = 2*(np.column_stack([z.ravel(), e.ravel()])-np.array(t['lower']))/(np.array(t['upper'])-t['lower'])-1
    for l, (ni, no) in enumerate(zip(formula['width'][:-1], formula['width'][1:])):
        out = np.zeros((len(h), no))
        for i in range(ni):
            for j in range(no):
                key = f'L{l}_I{i}_O{j}'
                if key in formula['edges']:
                    out[:, j] += evaluate(formula['edges'][key], h[:, i])
        h = out*np.array(formula['affines'][l]['scale'])+np.array(formula['affines'][l]['bias'])
    result = h[:, 0]
    if physical:
        result = t['yield_scale']*np.maximum(result, 0)**(1/t['power'])
    return result.reshape(shape)


def export_standalone(folder, formula):
    """Export a NumPy-only graph and readable per-edge subexpressions."""
    folder = Path(folder)
    (folder/'formula.json').write_text(json.dumps(formula, indent=2), encoding='utf-8')
    source = '''"""Elementary edge formulas composed through every learned KAN layer."""
import json
from pathlib import Path
import numpy as np
FORMULA = json.loads(Path(__file__).with_name('formula.json').read_text(encoding='utf-8'))

def edge(s, x):
    if s['kind'] == 'sum':
        return sum(edge(term, x) for term in s['terms'])
    t = (x-s['center'])/s['scale']; p = s['parameters']; k = s['kind']
    values = [t**i for i in range(s['degree']+1)]
    if k == 'harmonic': values += [np.sin(p[0]*t), np.cos(p[0]*t)]
    elif k in ('gaussian', 'tanh', 'lorentzian'):
        u = (t-p[0])/p[1]
        values += [np.exp(-u*u) if k == 'gaussian' else np.tanh(u) if k == 'tanh' else 1/(1+u*u)]
    elif k == 'gaussian_sum': values += [np.exp(-((t-c)/w)**2) for c,w in zip(p[::2], p[1::2])]
    elif k == 'harmonic_gaussian': values += [np.sin(p[0]*t), np.cos(p[0]*t), np.exp(-((t-p[1])/p[2])**2)]
    return sum(c*v for c,v in zip(s['coefficients'], values))

def yield_ze(Z, E):
    Z, E = np.broadcast_arrays(np.asarray(Z, float), np.asarray(E, float)); shape = Z.shape
    f = FORMULA; t = f['transform']
    h = 2*(np.column_stack([Z.ravel(), E.ravel()])-np.array(t['lower']))/(np.array(t['upper'])-t['lower'])-1
    for l, (ni, no) in enumerate(zip(f['width'][:-1], f['width'][1:])):
        out = np.zeros((len(h), no))
        for i in range(ni):
            for j in range(no):
                key = f'L{l}_I{i}_O{j}'
                if key in f['edges']: out[:, j] += edge(f['edges'][key], h[:, i])
        h = out*np.array(f['affines'][l]['scale'])+np.array(f['affines'][l]['bias'])
    return (t['yield_scale']*np.maximum(h[:, 0], 0)**(1/t['power'])).reshape(shape)
'''
    (folder/'formula_numpy.py').write_text(source, encoding='utf-8')
    import sympy as sp
    from .symbolic import expression
    lines = ['# Learned edge formula candidate', '',
             'Read manifest.json for whole-graph fidelity and acceptance; export alone does not establish a physical law.', '',
             'Full precision is stored in formula.json. Displayed coefficients are rounded.', '']
    tr = formula['transform']
    lines += [f'h_0_0 = 2*(Z - {tr["lower"][0]:.15g})/{tr["upper"][0]-tr["lower"][0]:.15g} - 1', '',
              f'h_0_1 = 2*(E - {tr["lower"][1]:.15g})/{tr["upper"][1]-tr["lower"][1]:.15g} - 1', '']
    for l, (ni, no) in enumerate(zip(formula['width'][:-1], formula['width'][1:])):
        for j in range(no):
            names = []
            for i in range(ni):
                key = f'L{l}_I{i}_O{j}'
                if key not in formula['edges']:
                    continue
                ex = expression(formula['edges'][key], sp.Symbol(f'h_{l}_{i}'))
                lines += [f'{key} = {sp.N(ex, 8)}', '']
                names.append(key)
            a = formula['affines'][l]
            lines += [f'h_{l+1}_{j} = {a["scale"][j]:.9g} * ('+' + '.join(names)+f') + {a["bias"][j]:.9g}', '']
    lines += [f'Y(Z,E) = {tr["yield_scale"]:.12g} * max(h_{len(formula["width"])-1}_0, 0) ** {1/tr["power"]:.12g}']
    (folder/'formula.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
