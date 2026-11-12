"""Direct additive transfer with group-specific energy shapes and convex constraints.

Only Z and E are inputs. Positivity, when enabled, constrains the total signed
sum through its existing weights; it adds no term, clipping or normalization.
"""
from __future__ import annotations
import copy
import numpy as np
from scipy.optimize import least_squares, minimize, minimize_scalar, nnls
from . import direct_grouped_selection as old
from .product_symbolic import matrix
from .separable_exploration import condition_columns
from .source_complexity import energy_geometry
from .frozen_product_transfer import digest


def source_components(spec, ze):
    phi = matrix(spec["z"], (np.asarray(ze)[:, 0]-47)/24)
    coefficient = np.asarray(spec["z_coeff"])
    result = []
    for indices, shape in zip(old.groups(spec), spec["energy_by_group"]):
        g = old.energy(shape["family"], ze[:, 1], np.asarray(shape["parameters"]))
        result.append(np.sum((phi[:, indices]@coefficient[indices])*g, axis=1))
    return result


def source_predict(spec, ze):
    return sum(source_components(spec, ze))


def adapt_source(spec):
    result = copy.deepcopy(spec)
    result["energy_by_group"] = [dict(family=spec["energy_family"],
        parameters=spec["energy_parameters"]) for _ in range(2)]
    return result


def fit_source(atoms, z, e, y, families, anchors, aware=True, budget=400):
    """Joint variable projection; both groups are fitted to the same total Y."""
    z, e, y = np.asarray(z), np.asarray(e), np.asarray(y)
    spec = dict(format="direct_grouped_source_v2", output="identity", domain=[0., 14.],
        z=copy.deepcopy(atoms), oscillatory_terms=old.source_groups(dict(z=atoms)),
        transfer_aware=bool(aware))
    raw = matrix(atoms, (z-47)/24)
    indices = old.groups(spec)
    transforms = [condition_columns(raw[:, i]) for i in indices]
    phi = [raw[:, i]@t for i, t in zip(indices, transforms)]
    layouts = [old.layout(f) for f in families]
    if any(old.energy(f,e,np.asarray(a[2][0])).shape[1] != 3 for f,a in zip(families,layouts)):
        raise ValueError("This grouped source solver requires exactly three E functions per group")
    sizes = [len(x[0]) for x in layouts]
    projected = np.linalg.lstsq(raw, y.T, rcond=1e-11)[0]
    source_groups = [(raw[:, i]@projected[i]).T for i in indices]
    sparse = np.array([0, 1, len(e)-1])
    query = np.array([i for i in range(len(e)) if i not in sparse])
    de = np.linspace(0, 14, 57)
    def split(p): return [p[:sizes[0]], p[sizes[0]:]]
    def calculate(p, details=False):
        shapes = split(p)
        gs = [old.energy(f, e, v) for f, v in zip(families, shapes)]
        designs = [np.einsum("zi,ej->ezij", a, g).reshape(y.size, -1) for a, g in zip(phi, gs)]
        d = np.column_stack(designs)
        c = np.linalg.lstsq(d, y.ravel(), rcond=1e-11)[0]
        pred = (d@c).reshape(y.shape)
        maps = [old.energy(f, de, v)@np.linalg.pinv(old.energy(f, anchors, v), rcond=1e-11)
                for f, v in zip(families, shapes)]
        replay = sum(g[query]@np.linalg.pinv(g[sparse], rcond=1e-11)@sg[sparse]
                     for g, sg in zip(gs, source_groups))
        residual = [((pred-y)/(20*np.sqrt(y.size))).ravel()]
        if aware:
            residual += [((replay-y[query])/(20*np.sqrt(y[query].size))).ravel()]
            residual += [np.sqrt(1e-5/(2*a.size))*a.ravel() for a in maps]
        if details: return c, pred, replay
        return np.concatenate(residual)
    initial = [np.r_[a, b] for a in layouts[0][2] for b in layouts[1][2]]
    lo = np.concatenate([a[0] for a in layouts]); hi = np.concatenate([a[1] for a in layouts])
    records = []; best = None
    for j, p in enumerate(initial):
        if len(p):
            fit = least_squares(calculate, p, bounds=(lo, hi), max_nfev=budget,
                                ftol=1e-9, xtol=1e-9, gtol=1e-10)
            p = fit.x
            record = dict(start=j, success=bool(fit.success), nfev=int(fit.nfev), optimality=float(fit.optimality))
        else: record = dict(start=j, success=True, nfev=1, optimality=0.)
        record["objective"] = float(np.sum(calculate(p)**2)); records.append(record)
        if best is None or record["objective"] < best[0]: best = (record["objective"], p.copy(), record)
    score, p, record = best
    c, pred, replay = calculate(p, True)
    coefficient = np.zeros((raw.shape[1], 3)); offset = 0
    for idx, t, a in zip(indices, transforms, phi):
        count = a.shape[1]*3
        coefficient[idx] = t@c[offset:offset+count].reshape(-1, 3); offset += count
    spec.update(z_coeff=coefficient.tolist(), energy_by_group=[dict(family=f, parameters=v.tolist())
        for f, v in zip(families, split(p))], source_sparse_task_weight=float(aware),
        source_gain_weight=1e-5 if aware else 0.)
    geometries = [energy_geometry(old.energy(s["family"], np.linspace(0,14,281), np.array(s["parameters"])),
        old.energy(s["family"], anchors, np.array(s["parameters"]))) for s in spec["energy_by_group"]]
    info = dict(source_rmse=float(np.sqrt(np.mean((pred-y)**2))),
        sparse_source_rmse=float(np.sqrt(np.mean((replay-y[query])**2))),
        amplification=max(g["max_identifiable_l2_gain"] for g in geometries),
        invisible=sum(g["invisible_directions"] for g in geometries),
        fitted_constants=sum(len(a["parameters"]) for a in atoms)+coefficient.size+len(p),
        success=record["success"], nfev=record["nfev"], starts=records, objective=score,
        source_min_yield=float(pred.min()), energy_shape_constants=len(p))
    return spec, info


def make_banks(spec, z, e, y, ranks=(4,4), mode="pod"):
    raw = matrix(spec["z"], (np.asarray(z)-47)/24)
    if mode == "retained":
        bank = old.make_bank(spec, z, e, y, "retained4")
        return [np.where(np.isin(np.arange(len(bank)), idx)[:, None], bank, 0.)
                for idx in old.groups(spec)]
    if mode not in ("pod", "pod_constant", "source3", "source3_constant"): raise ValueError(mode)
    coefficients = np.linalg.lstsq(raw, np.asarray(y).T, rcond=1e-11)[0]
    banks = []
    for group, (idx, rank) in enumerate(zip(old.groups(spec), ranks)):
        value = raw[:, idx]@coefficients[idx]
        if mode.startswith("source3"):
            bank = np.zeros((raw.shape[1],3));bank[idx] = np.asarray(spec["z_coeff"])[idx]
            if group == 0 and mode.endswith("constant"):
                constant = np.where(np.all(np.isclose(raw,1.,atol=1e-13),axis=0))[0]
                if len(constant)!=1 or constant[0] not in idx:raise ValueError("Unique existing constant required")
                fixed = np.zeros(raw.shape[1]);fixed[constant[0]]=1.
                bank = np.column_stack([fixed,bank])
            if bank.shape[1]>rank:raise ValueError("Requested bank cannot retain the source span")
            while bank.shape[1]<rank:
                f = raw@bank
                residual = value-f@np.linalg.lstsq(f,value,rcond=1e-11)[0]
                u,s,_ = np.linalg.svd(residual,full_matrices=False)
                extra = np.zeros(raw.shape[1])
                extra[idx] = np.linalg.lstsq(raw[:,idx],u[:,0]*np.sqrt(len(z)),rcond=1e-11)[0]
                bank = np.column_stack([bank,extra])
            banks.append(bank)
            continue
        fixed = None
        if group == 0 and mode == "pod_constant":
            constant = np.where(np.all(np.isclose(raw, 1., atol=1e-13), axis=0))[0]
            if len(constant) != 1 or constant[0] not in idx: raise ValueError("Unique existing constant atom required")
            fixed = np.zeros(raw.shape[1]); fixed[constant[0]] = 1.
            value = value-value.mean(axis=0, keepdims=True)
            rank -= 1
        u, singular, vt = np.linalg.svd(value, full_matrices=False)
        if rank > np.sum(singular > singular[0]*1e-10): raise ValueError("Insufficient group rank")
        bank = np.zeros((raw.shape[1], rank))
        bank[idx] = coefficients[idx]@vt[:rank].T/singular[:rank]*np.sqrt(len(z))
        if fixed is not None:
            bank -= fixed[:,None]*(raw@bank).mean(axis=0,keepdims=True)
            bank = np.column_stack([fixed,bank])
        banks.append(bank)
    return banks


def design(model, ze, components=False):
    spec = model["source"]
    phi = matrix(spec["z"], (np.asarray(ze)[:, 0]-47)/24)
    blocks = []
    for bank, shape in zip(model["z_banks"], spec["energy_by_group"]):
        f = phi@np.asarray(bank)
        g = old.energy(shape["family"], ze[:, 1], np.asarray(shape["parameters"]))
        blocks.append(np.einsum("ni,nj->nij", f, g).reshape(len(ze), -1))
    if components:
        return np.column_stack([blocks[0], np.zeros_like(blocks[1])]), np.column_stack([np.zeros_like(blocks[0]), blocks[1]])
    return np.column_stack(blocks)


def target_predict(model, ze): return design(model, ze)@np.asarray(model["weights"])


def target_components(model, ze):
    a, b = design(model, ze, True); w = np.asarray(model["weights"])
    return a@w, b@w


def continuous_minima(model, z):
    """Check all stationary points for shared linear-exp E; otherwise bracket.

    Computation uses floating-point arithmetic and a numerical feasibility
    tolerance, not a formal symbolic positivity proof.
    """
    source = model["source"]
    shapes = source["energy_by_group"]
    if shapes[0] == shapes[1] and shapes[0]["family"] == "linear_exp":
        # With the same [1,E/14,exp(-kE)] in both groups, every fixed-Z
        # curve has at most one interior stationary point. Check it exactly.
        z = np.asarray(z)
        phi = matrix(source["z"], (z-47)/24)
        coefficients = np.zeros((len(z), 3)); offset = 0
        weights = np.asarray(model["weights"])
        for bank in model["z_banks"]:
            bank = np.asarray(bank); size = 3*bank.shape[1]
            coefficients += phi@bank@weights[offset:offset+size].reshape(-1,3)
            offset += size
        rate = np.exp(shapes[0]["parameters"][0])/14
        a,b,c = coefficients.T
        with np.errstate(divide="ignore", invalid="ignore"):
            stationary = -np.log(b/(14*rate*c))/rate
        valid = np.isfinite(stationary) & (stationary>0) & (stationary<14)
        energies = np.column_stack([np.zeros(len(z)),np.full(len(z),14.),np.where(valid,stationary,0.)])
        values = a[:,None]+b[:,None]*energies/14+c[:,None]*np.exp(-rate*energies)
        chosen = np.argmin(values,axis=1); rows = np.arange(len(z))
        return np.column_stack([z,energies[rows,chosen]]), values[rows,chosen]
    e = np.linspace(0, 14, 281)
    ze = np.column_stack([np.tile(z, len(e)), np.repeat(e, len(z))])
    values = target_predict(model, ze).reshape(len(e), len(z))
    points, minima = [], []
    for j, charge in enumerate(z):
        k = int(np.argmin(values[:, j])); best_e, best_y = e[k], values[k, j]
        local = np.where((values[1:-1,j] <= values[:-2,j]) & (values[1:-1,j] <= values[2:,j]))[0]+1
        for i in local:
            res = minimize_scalar(lambda x: float(target_predict(model, np.array([[charge,x]]))[0]),
                bounds=(e[i-1],e[i+1]), method="bounded", options={"xatol":1e-12})
            if res.fun < best_y: best_e, best_y = float(res.x), float(res.fun)
        points.append([float(charge), float(best_e)]); minima.append(float(best_y))
    return np.array(points), np.array(minima)


def fit_target(spec, banks, ze, y, dense, smooth=1e-6, positive=False, anchor_totals=False,
               constraint_steps=12):
    if constraint_steps < 1:
        raise ValueError("constraint_steps must be positive")
    model = dict(format="direct_grouped_target_v2", output="identity", source=copy.deepcopy(spec),
        source_digest=digest(spec), z_banks=[b.tolist() for b in banks])
    d, dc = design(model, ze), design(model, dense)
    transform = condition_columns(dc); a, ac = d@transform, dc@transform
    ne, nz = len(np.unique(dense[:,1])), len(np.unique(dense[:,0]))
    left, right = [a/np.sqrt(len(y))], [np.asarray(y)/np.sqrt(len(y))]
    if smooth:
        factor = np.sqrt(smooth/((ne-2)*nz))*(ne-1)**2
        left.append(factor*np.diff(ac.reshape(ne,nz,-1),n=2,axis=0).reshape(-1,ac.shape[1]))
        right.append(np.zeros((ne-2)*nz))
    left, right = np.vstack(left), np.concatenate(right)
    v = np.linalg.lstsq(left, right, rcond=1e-11)[0]
    constraint = ac.copy(); trace = []; success = True
    h, b = left.T@left, left.T@right
    totals_a = np.array([a[ze[:,1]==en].sum(0) for en in np.unique(ze[:,1])])
    totals_y = np.array([np.asarray(y)[ze[:,1]==en].sum() for en in np.unique(ze[:,1])])
    if positive or anchor_totals:
        for step in range(constraint_steps):
            constraints = []
            if positive:constraints.append(dict(type="ineq",fun=lambda x:constraint@x,jac=lambda x:constraint))
            if anchor_totals:constraints.append(dict(type="eq",fun=lambda x:totals_a@x-totals_y,jac=lambda x:totals_a))
            solved = minimize(lambda x: .5*np.sum((left@x-right)**2), v,
                jac=lambda x: h@x-b, method="SLSQP", constraints=constraints, options={"maxiter":1000,"ftol":1e-12})
            v = solved.x; model["weights"] = (transform@v).tolist()
            points, minima = continuous_minima(model, np.unique(dense[:,0]))
            trace.append(dict(step=step, success=bool(solved.success), iterations=int(solved.nit),
                message=str(solved.message), minimum=float(minima.min()), constraints=len(constraint)))
            success = success and bool(solved.success)
            bad = (minima < -2e-9) if positive else np.zeros_like(minima,dtype=bool)
            if not bad.any(): break
            constraint = np.vstack([constraint,design(model,points[bad])@transform])
        else: success = False
    model["weights"] = (transform@v).tolist()
    s = np.linalg.svd(a, compute_uv=False); rank = int(np.sum(s>s[0]*1e-10))
    grad = h@v-b; multipliers = np.empty(0)
    if positive:
        active = constraint@v < 2e-7
        if anchor_totals:
            u,s,_ = np.linalg.svd(totals_a.T,full_matrices=False)
            q = u[:,s>s[0]*1e-11]
            projector = np.eye(len(v))-q@q.T
            projected_gradient = projector@grad
            normals = projector@constraint[active].T
            if active.any():multipliers,_ = nnls(normals,projected_gradient,maxiter=10000)
            stationarity = projected_gradient-normals@multipliers
        else:
            if active.any(): multipliers,_ = nnls(constraint[active].T,grad,maxiter=10000)
            stationarity = grad-constraint[active].T@multipliers
    elif anchor_totals:stationarity = grad-totals_a.T@np.linalg.lstsq(totals_a.T,grad,rcond=1e-11)[0]
    else: stationarity = grad
    return model, dict(success=success, rmse=float(np.sqrt(np.mean((d@(transform@v)-y)**2))),
        nominal_weights=d.shape[1], target_rank=rank, dense_rank=ac.shape[1], invisible=ac.shape[1]-rank,
        smooth=smooth, positive=positive, anchor_totals=anchor_totals, objective=float(np.sum((left@v-right)**2)),
        anchor_total_error=float(np.max(np.abs(totals_a@v-totals_y))),
        kkt_stationarity_max=float(np.max(np.abs(stationarity))),
        constraint_minimum=float(np.min(constraint@v)) if positive else None,
        positivity_tolerance=2e-9 if positive else None,
        continuous_minimum_search=trace[-1]["minimum"] if positive else None,
        constraint_trace=trace, constraint_step_budget=constraint_steps,
        solver="Convex quadratic objective with adaptive linear total-yield inequalities" if positive else "Linear least squares")
