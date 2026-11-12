"""Direct GEF fitting with separate charge-dictionary and energy budgets.

The bounded dictionary grammar and source point/root loss are inherited from
the existing study. Energy functions here are elementary low-dimensional
families, not a new physical decay/cutoff model.
"""
from __future__ import annotations

import copy
import numpy as np
from scipy.optimize import least_squares

from .product_symbolic import atom, matrix, search_dictionary
from .source_complexity import energy_geometry

ENERGY_FAMILIES = {
    "linear": ["constant", "power1"],
    "tanh": ["constant", "tanh"],
    "exponential": ["constant", "exponential"],
    "quadratic": ["constant", "power1", "power2"],
    "linear_tanh": ["constant", "power1", "tanh"],
    "linear_gaussian": ["constant", "power1", "gaussian"],
    "linear_rational": ["constant", "power1", "rational"],
    "double_tanh": ["constant", "tanh", "tanh"],
    "linear_double_tanh": ["constant", "power1", "tanh", "tanh"],
}


def energy_layout(name):
    families = ENERGY_FAMILIES[name]
    lower, upper = [], []
    for family in families:
        if family == "exponential":
            lower += [-4.]
            upper += [4.]
        elif family in ("tanh", "gaussian", "rational"):
            lower += [-1.4, np.log(.08)]
            upper += [1.4, np.log(2.)]
    return np.array(lower), np.array(upper)


def energy_atoms(name, parameters):
    result, offset = [], 0
    for family in ENERGY_FAMILIES[name]:
        count = 1 if family == "exponential" else 2 if family in ("tanh", "gaussian", "rational") else 0
        result.append(atom(family, parameters[offset:offset+count]))
        offset += count
    if offset != len(parameters):
        raise ValueError("Wrong energy parameter count")
    return result


def energy_matrix(name, t, parameters, jacobian=False):
    """Small exact Jacobian for the allowed scalar energy atoms."""
    t = np.asarray(t, float)
    columns, derivatives, offset = [], [], 0
    for family in ENERGY_FAMILIES[name]:
        derivative = np.zeros((len(t), len(parameters)))
        if family == "constant":
            value = np.ones_like(t)
        elif family.startswith("power"):
            value = t**int(family[5:])
        elif family == "exponential":
            value = np.exp(parameters[offset]*t)
            derivative[:, offset] = t*value
            offset += 1
        else:
            center, logwidth = parameters[offset:offset+2]
            width = np.exp(logwidth)
            u = (t-center)/width
            if family == "tanh":
                value = np.tanh(u)
                du = 1-value**2
            elif family == "gaussian":
                value = np.exp(-u*u)
                du = -2*u*value
            elif family == "rational":
                value = 1/(1+u*u)
                du = -2*u/(1+u*u)**2
            else:
                raise ValueError(family)
            derivative[:, offset] = -du/width
            derivative[:, offset+1] = -u*du
            offset += 2
        columns.append(value)
        derivatives.append(derivative)
    result = np.column_stack(columns)
    return (result, np.stack(derivatives, axis=1)) if jacobian else result


def energy_starts(name):
    lower, upper = energy_layout(name)
    if len(lower) == 0:
        return [np.empty(0)]
    starts = []
    for i, (center, width) in enumerate([(-.6,.35),(0.,.7),(.6,.35),(-.2,1.2)]):
        parameters = []
        shaped = 0
        for family in ENERGY_FAMILIES[name]:
            if family == "exponential":
                parameters += [[-2.,-1.,1.,2.][i]]
            elif family in ("tanh","gaussian","rational"):
                c = center if shaped == 0 else -center+.15
                parameters += [c,np.log(width*(1. if shaped == 0 else .7))]
                shaped += 1
        starts.append(np.clip(parameters, lower+1e-6, upper-1e-6))
    return starts


def discover_charge(z, yields, max_additions=8, progress=None):
    # Each column is a measured GEF energy slice, not a teacher prediction.
    return search_dictionary((np.asarray(z)-47)/24, np.sqrt(yields).T,
                             max_terms=max_additions, max_frequency=80.,
                             axis="z_from_gef", progress=progress, seed=20261020)


class DirectObjective:
    def __init__(self, phi, t, yields, family):
        self.phi=np.asarray(phi,float)
        self.t=np.asarray(t,float)
        self.y=np.asarray(yields,float)
        self.family=family
        self.q=len(ENERGY_FAMILIES[family])
        self.ncoef=self.phi.shape[1]*self.q

    def evaluate(self, vector):
        coef=vector[:self.ncoef].reshape(self.phi.shape[1],self.q)
        g, dg=energy_matrix(self.family,self.t,vector[self.ncoef:],True)
        f=self.phi@coef
        latent=g@f.T
        dc=np.einsum("zi,ej->ezij",self.phi,g).reshape(self.y.size,self.ncoef)
        de=np.einsum("ejk,zj->ezk",dg,f).reshape(self.y.size,len(vector)-self.ncoef)
        jac=np.column_stack([dc,de])
        s,y=latent.ravel(),self.y.ravel()
        n=len(s)
        residual=np.concatenate([(s*s-y)/(20*np.sqrt(n)),(s-np.sqrt(y))/np.sqrt(20*n)])
        derivative=np.vstack([2*s[:,None]*jac/(20*np.sqrt(n)),jac/np.sqrt(20*n)])
        return residual,derivative


def fit_direct(z_atoms, z, energies, yields, family, max_nfev=450):
    """Fit coefficients and E shapes to GEF; selected Z atom shapes stay fixed.

    Z shape search is part of this fold's training. SVD conditioning removes
    only numerically null directions of its sampled charge dictionary.
    """
    phi=matrix(z_atoms,(np.asarray(z)-47)/24)
    norms=np.linalg.norm(phi,axis=0)
    if np.any(norms == 0):
        raise ValueError("Zero charge basis column")
    _,singular,vt=np.linalg.svd(phi/norms,full_matrices=False)
    kept=singular>singular[0]*1e-11
    transform=(vt[kept].T/singular[kept])/norms[:,None]*np.sqrt(len(z))
    conditioned=phi@transform
    q=len(ENERGY_FAMILIES[family])
    t=(np.asarray(energies)-7)/7
    objective=DirectObjective(conditioned,t,np.asarray(yields),family)
    lower,upper=energy_layout(family)
    records=[]
    # Variable projection gives four fold-local energy-shape initializations.
    initial=[]
    for params in energy_starts(family):
        def root_residual(p):
            g=energy_matrix(family,t,p)
            coefficient=np.linalg.lstsq(conditioned,np.sqrt(yields).T,rcond=1e-12)[0]
            coefficient=np.linalg.lstsq(g,coefficient.T,rcond=1e-12)[0].T
            return (g@coefficient.T@conditioned.T-np.sqrt(yields)).ravel()
        if len(params):
            optimum=least_squares(root_residual,params,bounds=(lower,upper),
                                   max_nfev=160,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            params=optimum.x
        g=energy_matrix(family,t,params)
        c=np.linalg.lstsq(conditioned,np.sqrt(yields).T,rcond=1e-12)[0]
        c=np.linalg.lstsq(g,c.T,rcond=1e-12)[0].T
        start=np.concatenate([c.ravel(),params])
        residual,_=objective.evaluate(start)
        initial.append((float(residual@residual),start))
    # Retain at most two distinct best shape starts; same declared rule each fold.
    initial.sort(key=lambda item:item[0])
    starts=[initial[0][1]]
    for _,start in initial[1:]:
        if np.linalg.norm(start[-len(lower):]-starts[0][-len(lower):])>1e-5:
            starts.append(start)
            break
    ncoef=objective.ncoef
    bounds=(np.r_[np.full(ncoef,-np.inf),lower],np.r_[np.full(ncoef,np.inf),upper])
    best=None
    for index,start in enumerate(starts):
        cache=[None,None]
        def evaluate(v):
            if cache[0] is None or not np.array_equal(cache[0],v):
                cache[:]=[v.copy(),objective.evaluate(v)]
            return cache[1]
        result=least_squares(lambda v:evaluate(v)[0],start,jac=lambda v:evaluate(v)[1],
                             bounds=bounds,max_nfev=max_nfev,x_scale="jac",
                             ftol=1e-9,xtol=1e-9,gtol=1e-9)
        records.append(dict(start=index,success=bool(result.success),nfev=int(result.nfev),
                            objective=float(2*result.cost),optimality=float(result.optimality)))
        if best is None or result.cost<best.cost:
            best=result
    c=transform@best.x[:ncoef].reshape(conditioned.shape[1],q)
    spec=dict(format="analytic_product_kan_v1",rank=q,coordinates=["(Z-47)/24","(E-7)/7"],
              output="square",z=copy.deepcopy(z_atoms),
              e=energy_atoms(family,best.x[ncoef:]),z_coeff=c.tolist(),
              e_coeff=np.eye(q).tolist())
    pred=(energy_matrix(family,t,best.x[ncoef:])@(phi@c).T)**2
    fitted=sum(len(a["parameters"]) for a in z_atoms)+len(lower)+c.size
    info=dict(family=family,energy_dimension=q,z_basis=phi.shape[1],charge_rank=int(kept.sum()),
              fitted_constants=int(fitted),fixed_identity_entries=q*q,
              source_rmse=float(np.sqrt(np.mean((pred-yields)**2))),
              objective=float(2*best.cost),success=bool(best.success),
              nfev=int(best.nfev),starts=records,
              z_shapes_jointly_refined=False,
              algorithm="Fold-local direct-data Z search, then point/root GEF fit of C and E shapes")
    return spec,info


def source_groups(spec):
    """Keep complete learned high-frequency atoms; no parity input or fixed frequency."""
    indices=[]
    for i,a in enumerate(spec["z"]):
        if a["family"].endswith("harmonic") and a["parameters"][-1] >= 55.:
            indices.append(i)
    return indices


def readout_design(spec, ze, mode):
    ze=np.asarray(ze)
    phi=matrix(spec["z"],(ze[:,0]-47)/24)
    c=np.asarray(spec["z_coeff"])
    g=matrix(spec["e"],(ze[:,1]-7)/7)@np.asarray(spec["e_coeff"])
    if mode=="shared":
        f=phi@c
    else:
        selected=source_groups(spec)
        osc,offset=[],0
        for i,a in enumerate(spec["z"]):
            width=len(a["trees"])
            if i in selected:
                osc.extend(range(offset,offset+width))
            offset+=width
        if not osc or len(osc)==offset:
            raise ValueError("No complete nontrivial learned oscillatory group")
        rest=[i for i in range(offset) if i not in osc]
        f=np.column_stack([phi[:,rest]@c[rest],phi[:,osc]@c[osc]])
    return np.einsum("ni,nj->nij",f,g).reshape(len(ze),-1)


def fit_transfer(spec, ze, y, dense, mode="grouped", smooth=0., seed=0):
    """Keep every dense-domain direction; only exact structural redundancies removed."""
    d=readout_design(spec,ze,mode)
    dc=readout_design(spec,dense,mode)
    norms=np.linalg.norm(dc,axis=0)
    nonzero=norms>0
    _,s,vt=np.linalg.svd(dc[:,nonzero]/norms[nonzero],full_matrices=False)
    keep=s>s[0]*1e-11
    transform=np.zeros((d.shape[1],int(keep.sum())))
    transform[nonzero]=(vt[keep].T/s[keep])/norms[nonzero,None]*np.sqrt(len(dc))
    dm=d@transform
    _,ds,dv=np.linalg.svd(dm,full_matrices=True)
    rank=int(np.sum(ds>ds[0]*1e-10))
    visible,invisible=dv[:rank].T,dv[rank:].T
    q=spec["rank"]
    w0=np.eye(q) if mode=="shared" else np.vstack([np.eye(q),np.eye(q)])
    w0=w0.ravel()
    rng=np.random.default_rng(seed)
    initial=np.zeros(transform.shape[1]) if seed==0 else np.linalg.lstsq(
        dm,np.sqrt(y)-d@w0,rcond=1e-10)[0]+rng.normal(0,.02*np.sqrt(20),transform.shape[1])
    active=np.eye(len(initial)) if smooth else visible
    offset=np.zeros(len(initial)) if smooth else invisible@(invisible.T@initial)
    physical=transform@active
    base=w0+transform@offset
    dd,base_d=d@physical,d@base
    cd,base_c=dc@physical,dc@base
    ne=len(np.unique(dense[:,1]));nz=len(np.unique(dense[:,0]))
    def evaluate(v):
        latent=base_d+dd@v
        n=len(y)
        residual=[(latent**2-y)/(20*np.sqrt(n)),(latent-np.sqrt(y))/np.sqrt(20*n)]
        jac=[2*latent[:,None]*dd/(20*np.sqrt(n)),dd/np.sqrt(20*n)]
        if smooth:
            latent_c=base_c+cd@v
            factor=np.sqrt(smooth/((ne-2)*nz))*(ne-1)**2/20
            residual.append((factor*np.diff(latent_c.reshape(ne,nz)**2,n=2,axis=0)).ravel())
            jc=(2*latent_c[:,None]*cd).reshape(ne,nz,-1)
            jac.append((factor*np.diff(jc,n=2,axis=0)).reshape(-1,len(v)))
        return np.concatenate(residual),np.vstack(jac)
    result=least_squares(lambda v:evaluate(v)[0],active.T@initial,
                         jac=lambda v:evaluate(v)[1],max_nfev=2000,
                         ftol=1e-11,xtol=1e-11,gtol=1e-10)
    weights=(base+physical@result.x).reshape(-1,q)
    return weights,dict(success=bool(result.success),nfev=int(result.nfev),objective=float(2*result.cost),
                        nominal_weights=len(w0),dense_rank=int(keep.sum()),target_rank=rank,
                        globally_redundant_directions=int(len(w0)-keep.sum()),
                        target_invisible_directions=int(keep.sum()-rank),
                        null_rule="Point-only: retain saved start's invisible component; smooth: all dense directions optimized",
                        seed=seed,smooth=smooth,mode=mode)
