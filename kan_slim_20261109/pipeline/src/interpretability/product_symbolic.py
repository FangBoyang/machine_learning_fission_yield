"""Stage-one product KAN and bounded, forward-selection symbolic distillation.

Only Z and E are inputs. A rank budget and a square output are architectural
priors. No parity input, fixed frequency, mirror symmetry or peak count is used.
Analytic candidates are an explicit grammar, not unrestricted symbolic search.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
import torch
from torch import nn


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


class CardinalEdge(nn.Module):
    """A trainable natural-cubic univariate edge for each product branch."""

    def __init__(self, knots, values):
        super().__init__()
        knots = np.asarray(knots, float)
        if np.any(np.diff(knots) <= 0):
            raise ValueError("Strictly increasing knots required")
        self.register_buffer("knots", tensor(knots))
        # c[power, interval, cardinal index], descending polynomial powers.
        self.register_buffer("basis", tensor(CubicSpline(
            knots, np.eye(len(knots)), bc_type="natural").c))
        self.values = nn.Parameter(tensor(values).clone().contiguous())

    def forward(self, x):
        idx = torch.searchsorted(self.knots, x.contiguous(), right=True)-1
        idx = idx.clamp(0, len(self.knots)-2)
        dx = (x-self.knots[idx])[:, None]
        c = torch.einsum("pin,nr->pir", self.basis, self.values)
        return ((c[0, idx]*dx+c[1, idx])*dx+c[2, idx])*dx+c[3, idx]


class ProductSource(nn.Module):
    """Y = (sum_r f_r((Z-47)/24) * g_r((E-7)/7))**2.

    Rank is the number of explicit multiplication nodes. Low rank does not
    imply f(Z)+g(E): the two coordinates interact before the output square.
    """

    def __init__(self, z, e, y, rank=4):
        super().__init__()
        if np.asarray(y).shape != (len(e), len(z)):
            raise ValueError("Expected energy-major rectangular yield matrix")
        u, s, vt = np.linalg.svd(np.sqrt(np.asarray(y)), full_matrices=False)
        f, g = vt[:rank].T*np.sqrt(s[:rank]), u[:, :rank]*np.sqrt(s[:rank])
        self.z = CardinalEdge((np.asarray(z)-47)/24, f)
        self.e = CardinalEdge((np.asarray(e)-7)/7, g)
        self.rank = rank

    def latent(self, ze):
        return (self.z((ze[:, 0]-47)/24)*self.e((ze[:, 1]-7)/7)).sum(-1)

    def forward(self, ze):
        return self.latent(ze).square()

    def canonicalize(self):
        """Choose an SVD gauge at knots without changing the entire function."""
        with torch.no_grad():
            v = self.e.values@self.z.values.T
            u, s, vt = torch.linalg.svd(v, full_matrices=False)
            self.z.values.copy_(vt[:self.rank].T*torch.sqrt(s[:self.rank]))
            self.e.values.copy_(u[:, :self.rank]*torch.sqrt(s[:self.rank]))

    def export(self):
        return dict(format="natural_cubic_product_source_v1", rank=self.rank,
                    z_knots=self.z.knots.tolist(), e_knots=self.e.knots.tolist(),
                    z_values=self.z.values.detach().tolist(),
                    e_values=self.e.values.detach().tolist())

    @classmethod
    def from_export(cls, spec):
        z, e = 24*np.array(spec["z_knots"])+47, 7*np.array(spec["e_knots"])+7
        model = cls(z, e, np.ones((len(e), len(z))), spec["rank"])
        with torch.no_grad():
            model.z.values.copy_(tensor(spec["z_values"]))
            model.e.values.copy_(tensor(spec["e_values"]))
        return model


def fit_source(model, ze, y, iterations=350):
    x, y = tensor(ze), tensor(y)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=iterations,
        history_size=40, line_search_fn="strong_wolfe",
        tolerance_grad=1e-11, tolerance_change=1e-13)
    trace = []

    def closure():
        optimizer.zero_grad()
        raw = model.latent(x)
        # Generic point/root losses, no energy trend or parity descriptor.
        loss = ((raw.square()-y)/20).square().mean()+(
            (raw-torch.sqrt(y))/np.sqrt(20)).square().mean()
        loss.backward()
        trace.append(float(loss.detach()))
        return loss

    optimizer.step(closure)
    model.canonicalize()
    return dict(closure_evaluations=len(trace), objective=trace[-1],
                rmse=float(torch.mean((model(x)-y).square()).sqrt().detach()),
                parameters=sum(p.numel() for p in model.parameters()))


# The AST is shared by Torch, independent NumPy and readable formula export.
def val(node, x, p, lib=np):
    op = node[0]
    if op == "x":
        return x
    if op == "const":
        return node[1]
    if op == "p":
        return p[node[1]]
    a = val(node[1], x, p, lib)
    if op == "sin":
        return lib.sin(a)
    if op == "cos":
        return lib.cos(a)
    if op == "exp":
        return lib.exp(a)
    if op == "tanh":
        return lib.tanh(a)
    if op == "square":
        return a*a
    if op == "neg":
        return -a
    b = val(node[2], x, p, lib)
    if op == "add":
        return a+b
    if op == "sub":
        return a-b
    if op == "mul":
        return a*b
    if op == "div":
        return a/b  # Literal division, no protected/clamped replacement.
    raise ValueError(op)


def p(i):
    return ["p", i]


def atom(family, params=()):
    """Expand all optional shape macros into elementary +,-,*,/,exp,sin,etc."""
    x, one = ["x"], ["const", 1.]
    if family == "constant":
        trees = [one]
    elif family.startswith("power"):
        degree = int(family[5:])
        tree = x
        for _ in range(degree-1):
            tree = ["mul", tree, x]
        trees = [tree]
    elif family == "harmonic":
        trees = [[op, ["mul", p(0), x]] for op in ["sin", "cos"]]
    elif family == "exponential":
        trees = [["exp", ["mul", p(0), x]]]
    else:
        u = ["div", ["sub", x, p(0)], ["exp", p(1)]]
        gaussian = ["exp", ["neg", ["square", u]]]
        rational = ["div", one, ["add", one, ["square", u]]]
        if family == "gaussian":
            trees = [gaussian]
        elif family == "rational":
            trees = [rational]
        elif family == "tanh":
            trees = [["tanh", u]]
        elif family in ("gaussian_harmonic", "rational_harmonic"):
            envelope = gaussian if family == "gaussian_harmonic" else rational
            trees = [["mul", envelope, [op, ["mul", p(2), x]]]
                     for op in ["sin", "cos"]]
        elif family == "gaussian_linear":
            trees = [gaussian, ["mul", x, gaussian]]
        else:
            raise ValueError(family)
    return dict(family=family, parameters=list(map(float, params)), trees=trees)


def matrix(specs, x, lib=np, parameters=None):
    columns = []
    for i, spec in enumerate(specs):
        par = spec["parameters"] if parameters is None else parameters[i]
        for tree in spec["trees"]:
            v = val(tree, x, par, lib)
            if not hasattr(v, "shape") or len(v.shape) == 0:
                v = x*0+v
            columns.append(v)
    return lib.stack(columns, axis=-1) if lib is np else torch.stack(columns, dim=-1)


def n_nodes(node):
    return 1+sum(n_nodes(a) for a in node[1:] if isinstance(a, list))


def complexity(specs, rank):
    return (sum(len(s["parameters"]) for s in specs)
            + rank*sum(len(s["trees"]) for s in specs))


def bounds(family, max_frequency):
    if family.startswith("power") or family == "constant":
        return [], []
    if family == "harmonic":
        return [.1], [max_frequency]
    if family == "exponential":
        return [-5.], [5.]
    low, high = [-1.4, np.log(.025)], [1.4, np.log(3.)]
    if family.endswith("_harmonic"):
        low += [.1]
        high += [max_frequency]
    return low, high


def seeds(family, x, residual, max_frequency, rng, budget=12):
    """Data-ranked locations/frequencies initialize constants, not fixed laws."""
    if family.startswith("power") or family == "constant":
        return [np.empty(0)]
    if family == "exponential":
        return [np.array([a]) for a in [-3., -1., 1., 3.]]
    centers = x[np.argsort(np.linalg.norm(residual, axis=1))[-4:]]
    locations = list(centers)+[-.7, -.35, 0., .35, .7]
    frequencies = np.linspace(.2, max_frequency, 192)
    correlation = []
    for w in frequencies:
        b = np.column_stack([np.sin(w*x), np.cos(w*x)])
        q = np.linalg.lstsq(b, residual, rcond=1e-9)[0]
        correlation.append(float(np.sum((b@q)**2)))
    best = frequencies[np.argsort(correlation)[-5:]]
    freqs = list(best)+[max_frequency*.25, max_frequency*.5, max_frequency*.85]
    if family == "harmonic":
        return [np.array([w]) for w in freqs]
    starts = []
    for j in range(budget):
        c = locations[j % len(locations)]
        width = [.10, .20, .40, .8][j % 4]
        v = [c, np.log(width)]
        if family.endswith("_harmonic"):
            v.append(freqs[j % len(freqs)])
        starts.append(np.array(v))
    return starts


def search_dictionary(x, y, *, max_terms, max_frequency, axis, progress=None,
                      selection_x=None, selection_y=None, seed=1):
    """Greedy multi-output variable-projection search with all candidates logged.

    At each round fit every allowed block to the remaining response; choose the
    largest decrease per added constant. Refit every linear coefficient. Thus
    the number of peaks/oscillations is selected rather than prescribed as two.
    This is a bounded block grammar, not evolutionary expression-tree search.
    """
    x, y = np.asarray(x), np.asarray(y)
    rank = y.shape[1]
    scales = np.maximum(y.std(0), .02*np.max(abs(y)))
    yn = y/scales
    specs, records, snapshots = [atom("constant")], [], []
    rng = np.random.default_rng(seed)
    families = [f"power{i}" for i in range(1, 6)]+[
        "gaussian", "rational", "tanh", "exponential", "harmonic",
        "gaussian_linear", "gaussian_harmonic", "rational_harmonic"]
    for step in range(max_terms):
        base = matrix(specs, x)
        c = np.linalg.lstsq(base, yn, rcond=1e-10)[0]
        residual = yn-base@c
        before = np.mean(residual**2)
        choices = []
        for family in families:
            if family.startswith("power") and any(s["family"] == family for s in specs):
                continue
            lo, hi = bounds(family, max_frequency)
            best = None
            for start in seeds(family, x, residual, max_frequency, rng):
                def calculate(v, ret=False):
                    a = atom(family, v)
                    b = np.column_stack([base, matrix([a], x)])
                    cf = np.linalg.lstsq(b, yn, rcond=1e-10)[0]
                    pred = b@cf
                    return (a, cf, pred, b) if ret else (pred-yn).ravel()
                if len(start):
                    fit = least_squares(calculate, np.clip(start, lo, hi),
                        bounds=(lo, hi), max_nfev=55, ftol=3e-7,
                        xtol=3e-7, gtol=3e-7)
                    par = fit.x
                else:
                    par = start
                a, cf, pred, b = calculate(par, True)
                error = float(np.mean((pred-yn)**2))
                # Ignore only numerically null singular directions (integer
                # lattice aliases can otherwise falsely imply instability).
                singular = np.linalg.svd(b, compute_uv=False)
                kept = singular[singular > singular[0]*1e-9]
                condition = float(kept[0]/kept[-1])
                size = len(par)+rank*len(a["trees"])
                score = (before-error)/max(size, 1)**.35
                cancel = float(np.max(abs(b[:, :, None]*cf[None]))/
                               max(float(np.max(abs(yn))), 1e-8))
                if condition > 1e8 or cancel > 100:
                    continue
                row = dict(step=step+1, family=family, parameters=par.tolist(),
                           normalized_mse=error, benefit_score=score,
                           condition=condition, cancellation=cancel,
                           added_constants=size)
                if best is None or error < best[0]["normalized_mse"]:
                    best = (row, a, cf*scales)
            if best is not None:
                choices.append(best)
                records.append(best[0])
        if not choices:
            break
        chosen = max(choices, key=lambda q: q[0]["benefit_score"])
        specs.append(chosen[1])
        cf = chosen[2]
        snap = dict(specs=copy.deepcopy(specs), coefficients=cf.tolist(),
                    constants=complexity(specs, rank),
                    fit_nrmse=float(np.sqrt(chosen[0]["normalized_mse"])))
        if selection_x is not None:
            v = matrix(specs, selection_x)@cf
            snap["selection_nrmse"] = float(np.sqrt(np.mean(
                ((v-selection_y)/scales)**2)))
        snapshots.append(snap)
        if progress:
            progress(dict(axis=axis, step=step+1, selected=chosen[0], **{
                k: v for k, v in snap.items() if k not in ["specs", "coefficients"]}))
    return snapshots, records


class SymbolicProduct(nn.Module):
    def __init__(self, z_spec, e_spec, rank):
        super().__init__()
        self.specs = dict(z=copy.deepcopy(z_spec["specs"]),
                          e=copy.deepcopy(e_spec["specs"]))
        self.params = nn.ModuleDict({axis: nn.ParameterList([
            nn.Parameter(tensor(s["parameters"])) for s in self.specs[axis]])
            for axis in ["z", "e"]})
        self.z_coeff = nn.Parameter(tensor(z_spec["coefficients"]).contiguous())
        self.e_coeff = nn.Parameter(tensor(e_spec["coefficients"]).contiguous())
        self.rank = rank

    def factors(self, ze):
        z = matrix(self.specs["z"], (ze[:, 0]-47)/24, torch,
                   self.params["z"])@self.z_coeff
        e = matrix(self.specs["e"], (ze[:, 1]-7)/7, torch,
                   self.params["e"])@self.e_coeff
        return z, e

    def forward(self, ze):
        z, e = self.factors(ze)
        return (z*e).sum(-1).square()

    def constrain(self):
        with torch.no_grad():
            for axis in ["z", "e"]:
                for s, par in zip(self.specs[axis], self.params[axis]):
                    lo, hi = bounds(s["family"], 80. if axis == "z" else 18.)
                    if len(lo):
                        par.copy_(torch.maximum(torch.minimum(par, tensor(hi)), tensor(lo)))

    def export(self):
        result = dict(format="analytic_product_kan_v1", rank=self.rank,
                      coordinates=["(Z-47)/24", "(E-7)/7"], output="square",
                      z_coeff=self.z_coeff.detach().tolist(),
                      e_coeff=self.e_coeff.detach().tolist())
        for axis in ["z", "e"]:
            result[axis] = copy.deepcopy(self.specs[axis])
            for s, p_ in zip(result[axis], self.params[axis]):
                s["parameters"] = p_.detach().tolist()
        return result

    @classmethod
    def from_export(cls, spec):
        return cls(dict(specs=spec["z"], coefficients=spec["z_coeff"]),
                   dict(specs=spec["e"], coefficients=spec["e_coeff"]), spec["rank"])

    @classmethod
    def frozen_bank(cls, spec):
        """Stage-one handoff: no internal constant can be optimized."""
        model = cls.from_export(spec)
        model.requires_grad_(False)
        model.eval()
        return model


def numpy_predict(spec, ze):
    ze = np.asarray(ze, float)
    z = matrix(spec["z"], (ze[:, 0]-47)/24)@np.asarray(spec["z_coeff"])
    e = matrix(spec["e"], (ze[:, 1]-7)/7)@np.asarray(spec["e_coeff"])
    return np.sum(z*e, -1)**2


def checks(reference, prediction):
    a, b = np.asarray(reference), np.asarray(prediction)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 49:
        raise ValueError("Expected [energy, 49 charges] arrays")
    valid = bool(np.isfinite(b).all())
    diff = b-a
    rmse = float(np.sqrt(np.mean(diff**2)))
    global_error = rmse/max(float(a.std()), .01)
    slices = np.sqrt(np.mean(diff**2, 1))/np.maximum(a.std(1), .01)
    curves = np.sqrt(np.mean(diff**2, 0))/np.maximum(a.std(0), .02*a.max())
    d3 = np.diff(a, n=3, axis=1)
    d3error = float(np.sqrt(np.mean((np.diff(b, n=3, axis=1)-d3)**2))/
                    max(np.sqrt(np.mean(d3**2)), .01))
    selected = {str(z): float(curves[z-23]) for z in [38, 40, 46, 50, 54, 56]}
    return dict(rmse=rmse, global_nrmse=global_error,
                max_slice_nrmse=float(slices.max()), energy_curves=selected,
                max_all49_curve_nrmse=float(curves.max()), d3_relative_error=d3error,
                finite=valid, nonnegative=bool((b >= 0).all()),
                accepted=bool(valid and max(global_error, slices.max(),
                    *selected.values()) <= .05 and d3error <= .10))


def calibrate(model, source, ze, *, steps=1600, progress=None):
    """Joint source-function distillation; no target labels or parity loss."""
    x = tensor(ze)
    with torch.no_grad():
        y = source(x)
        ys = y.reshape(-1, 49)
        scale = torch.maximum(ys.std(0, unbiased=False), .02*ys.max())
        scale = scale.repeat(len(ys))
        z0, e0 = source.z((x[:, 0]-47)/24), source.e((x[:, 1]-7)/7)
    trace = []
    best, best_loss = None, float("inf")

    def loss(step):
        pred = model(x)
        # All 49 energy curves receive the same relative-error treatment.
        value = .5*((pred-y)/scale).square().mean()+.5*((pred-y)/ys.std()).square().mean()
        if step < steps//3:
            z, e = model.factors(x)
            value = value+.005*((z-z0).square().mean()+(e-e0).square().mean())
        return value

    def assess(step):
        nonlocal best, best_loss
        with torch.no_grad():
            # Select on the final, fixed distillation objective.
            v = float(loss(steps))
            if np.isfinite(v) and v < best_loss:
                best_loss, best = v, copy.deepcopy(model.state_dict())
            row = dict(step=step, loss=v)
            trace.append(row)
            if progress:
                progress(row)

    opt = torch.optim.Adam(model.parameters(), lr=.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00015)
    assess(0)
    for step in range(1, steps+1):
        opt.zero_grad()
        v = loss(step)
        if not torch.isfinite(v):
            raise FloatingPointError("Nonfinite symbolic calibration")
        v.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        model.constrain()
        sched.step()
        if step % 400 == 0 or step == steps:
            assess(step)
    model.load_state_dict(best)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=300, history_size=40,
        line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-13)

    def closure():
        opt.zero_grad()
        v = loss(steps)
        v.backward()
        return v
    opt.step(closure)
    # LBFGS is unconstrained; validate final domains rather than silently
    # clipping a fitted expression before claiming it is accepted.
    assess(steps+300)
    model.load_state_dict(best)
    return trace


def linear_refit(model, source, ze, cycles=8):
    """Alternating weighted least squares for the existing linear constants.

    No new nodes, labels or functions are introduced. The weights linearize the
    same whole-yield relative error used by calibrate, rather than edge RMSE.
    """
    x = np.asarray(ze)
    energies, charges = np.unique(x[:, 1]), np.unique(x[:, 0])
    if len(x) != len(energies)*len(charges):
        raise ValueError("Expected complete energy-major rectangle")
    spec = model.export()
    bz = matrix(spec["z"], (charges-47)/24)
    be = matrix(spec["e"], (energies-7)/7)
    with torch.no_grad():
        target = source.latent(tensor(x)).numpy().reshape(len(energies),len(charges))
    yy = target**2
    scale = np.maximum(yy.std(0), .02*yy.max())
    metric = np.sqrt(.5/scale**2+.5/yy.std()**2)[None, :]
    zc, ec = model.z_coeff.detach().numpy().copy(), model.e_coeff.detach().numpy().copy()
    best = None
    for cycle in range(cycles):
        for axis in ["z", "e"]:
            f, g = bz@zc, be@ec
            raw = g@f.T
            weight = np.maximum(abs(raw+target), .01)*metric
            if axis == "z":
                design = np.einsum("zj,er->ezjr", bz, g)
                shape = zc.shape
            else:
                design = np.einsum("ej,zr->ezjr", be, f)
                shape = ec.shape
            a = design.reshape(len(x),-1)*weight.ravel()[:,None]
            b = (target*weight).ravel()
            coefficient = np.linalg.lstsq(a,b,rcond=1e-9)[0].reshape(shape)
            if axis == "z":
                zc = coefficient
            else:
                ec = coefficient
        pred = ((be@ec)@(bz@zc).T)**2
        objective = float(np.mean(((pred-yy)*metric)**2))
        if best is None or objective < best[0]:
            best = objective, zc.copy(), ec.copy()
    with torch.no_grad():
        model.z_coeff.copy_(tensor(best[1]))
        model.e_coeff.copy_(tensor(best[2]))
    return best[0]


def expression(node, variable, par):
    op = node[0]
    if op == "x":
        return variable
    if op in ("const", "p"):
        return format(float(node[1] if op == "const" else par[node[1]]), ".12g")
    a = expression(node[1], variable, par)
    if op == "square":
        return f"({a})**2"
    if op == "neg":
        return f"-({a})"
    if op in ("sin", "cos", "exp", "tanh"):
        return f"{op}({a})"
    b = expression(node[2], variable, par)
    return f"({a} {dict(add='+', sub='-', mul='*', div='/')[op]} {b})"


def write_formula(folder, spec):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    (folder/"formula.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    lines = ["x=(Z-47)/24; t=(E-7)/7", "Y(Z,E) = (sum_{r=1}^R f_r(x)*g_r(t))^2",
             "This is a bounded-grammar approximation of GEF, not a unique physical decomposition.",
             "Printed constants have 12 digits; formula.json contains full precision."]
    for axis, variable in [("z", "x"), ("e", "t")]:
        for j, s in enumerate(spec[axis]):
            for k, tree in enumerate(s["trees"]):
                lines.append(f"{axis}_{j}_{k} = {expression(tree, variable, s['parameters'])}")
        lines.append(f"{axis}_coeff = {np.array(spec[axis+'_coeff']).tolist()}")
    (folder/"expressions.txt").write_text("\n\n".join(lines), encoding="utf-8")
    # Independent evaluator contains no package/repository imports.
    import inspect
    code = "from pathlib import Path\nimport json\nimport numpy as np\n\n"
    code += inspect.getsource(val)+"\n"+inspect.getsource(matrix)+"\n"+inspect.getsource(numpy_predict)
    code += '\nSPEC=json.loads(Path(__file__).with_name("formula.json").read_text())\n'
    code += "\ndef factors_ze(z,e):\n    z,e=np.broadcast_arrays(z,e)\n    f=matrix(SPEC['z'],(z.ravel()-47)/24)@np.asarray(SPEC['z_coeff'])\n    g=matrix(SPEC['e'],(e.ravel()-7)/7)@np.asarray(SPEC['e_coeff'])\n    return f.reshape(z.shape+(SPEC['rank'],)),g.reshape(z.shape+(SPEC['rank'],))\n"
    code += "\ndef yield_ze(z,e):\n    z,e=np.broadcast_arrays(z,e)\n    return numpy_predict(SPEC,np.column_stack([z.ravel(),e.ravel()])).reshape(z.shape)\n"
    (folder/"formula_numpy.py").write_text(code, encoding="utf-8")
