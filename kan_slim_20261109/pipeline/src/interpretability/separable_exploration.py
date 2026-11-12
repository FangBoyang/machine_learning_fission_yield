"""Separate the transferable Z bank from the dimension/depth of E functions."""
from __future__ import annotations
import copy
import numpy as np
from scipy.optimize import least_squares
from .product_symbolic import matrix
from .source_complexity import energy_geometry
from .compact_source import source_groups


def energy_layout(family):
    if family in ("linear_exp", "logquad", "powerquad"):
        return np.array([-4.]), np.array([5.])
    if family in ("biexp", "birational"):
        return np.full(2, -4.), np.full(2, 5.)
    if family == "linear_tanh":
        return np.array([-1.4, np.log(.04)]), np.array([1.4, np.log(3.)])
    if family == "double_tanh":
        return np.tile([-1.4, np.log(.04)], 2), np.tile([1.4, np.log(3.)], 2)
    if family.startswith(("mlp","free")):
        free=family.startswith("free")
        widths = [1]+[int(x) for x in family[4 if free else 3:].split("x")]+[3 if free else 2]
        # Output bias is redundant for the constant-augmented bank; the free
        # bank also uses a bias-free output as a declared architecture choice.
        count = sum(a*b+b for a,b in zip(widths[:-2], widths[1:-1]))+widths[-2]*widths[-1]
        return np.full(count, -8.), np.full(count, 8.)
    raise ValueError(family)


def energy_values(family, energies, p):
    u = np.asarray(energies)/14.
    one = np.ones_like(u, dtype=np.result_type(p, float))
    if family == "linear_exp":
        cols = [one, u, np.exp(-np.exp(p[0])*u)]
    elif family == "biexp":
        cols = [one]+[np.exp(-np.exp(a)*u) for a in p]
    elif family == "birational":
        cols = [one]+[1/(1+np.exp(a)*u) for a in p]
    elif family == "logquad":
        v = np.log1p(np.exp(p[0])*u)/np.log1p(np.exp(p[0]))
        cols = [one, v, v*v]
    elif family == "powerquad":
        # Small generic offset makes evaluation regular at E=0.
        exponent = np.exp(p[0]/3)
        v = ((u+.001)**exponent-.001**exponent)/((1.001)**exponent-.001**exponent)
        cols = [one, v, v*v]
    elif family in ("linear_tanh", "double_tanh"):
        cols = [one, u] if family == "linear_tanh" else [one]
        cols += [np.tanh((2*u-1-p[i])/np.exp(p[i+1])) for i in range(0,len(p),2)]
    elif family.startswith(("mlp","free")):
        free=family.startswith("free")
        widths = [1]+[int(x) for x in family[4 if free else 3:].split("x")]+[3 if free else 2]
        value = (2*u-1)[:,None]; offset=0
        for i,(a,b) in enumerate(zip(widths[:-1],widths[1:])):
            weight = p[offset:offset+a*b].reshape(a,b); offset+=a*b
            value = value@weight
            if i < len(widths)-2:
                value = np.tanh(value+p[offset:offset+b]); offset+=b
        return value if free else np.column_stack([one,value])
    else:
        raise ValueError(family)
    return np.column_stack(cols)


def energy_jacobian(family, energies, p):
    values=energy_values(family,energies,p)
    jac=np.empty(values.shape+(len(p),))
    for k in range(len(p)):
        perturbed=np.asarray(p,complex).copy();perturbed[k]+=1e-25j
        jac[:,:,k]=energy_values(family,energies,perturbed).imag/1e-25
    return values,jac


def starts(family):
    if family.startswith(("mlp","free")):
        n=len(energy_layout(family)[0])
        return [np.random.default_rng(seed).normal(0,.65,n) for seed in (21,53)]
    if family in ("biexp","birational"):
        return [np.array(v) for v in [[-.3,2.5],[1.,4.]]]
    if family in ("linear_exp","logquad","powerquad"):
        return [np.array([a]) for a in [0.,3.]]
    if family=="linear_tanh":
        return [np.array([-.5,np.log(.6)]),np.array([.4,np.log(.8)])]
    return [np.array([-.8,np.log(.2),.4,np.log(.7)]),
            np.array([-.5,np.log(.5),.8,np.log(.3)])]


def condition_columns(phi):
    norm=np.maximum(np.linalg.norm(phi,axis=0),1e-30)
    _,s,vt=np.linalg.svd(phi/norm,full_matrices=False)
    keep=s>s[0]*1e-10
    return (vt[keep].T/s[keep])/norm[:,None]*np.sqrt(len(phi))


class Objective:
    def __init__(self, phi, energies, y, family, anchors, stability=0.):
        self.phi=phi;self.e=np.asarray(energies);self.y=np.asarray(y)
        self.family=family;self.anchors=np.asarray(anchors)
        self.stability=stability;self.nc=phi.shape[1]*3

    def evaluate(self,v):
        c=v[:self.nc].reshape(-1,3);p=v[self.nc:]
        g,dg=energy_jacobian(self.family,self.e,p)
        f=self.phi@c;s=(g@f.T).ravel()
        jc=np.einsum("zi,ej->ezij",self.phi,g).reshape(self.y.size,self.nc)
        jp=np.einsum("ejk,zj->ezk",dg,f).reshape(self.y.size,len(p))
        j=np.column_stack([jc,jp]);n=self.y.size;y=self.y.ravel()
        residual=np.r_[(s*s-y)/(20*np.sqrt(n)),(s-np.sqrt(y))/np.sqrt(20*n)]
        derivative=np.vstack([2*s[:,None]*j/(20*np.sqrt(n)),j/np.sqrt(20*n)])
        if self.stability:
            ed,jd=energy_jacobian(self.family,np.linspace(0,14,29),p)
            ea,ja=energy_jacobian(self.family,self.anchors,p)
            inverse=np.linalg.inv(ea);mapping=ed@inverse
            dm=np.einsum("ejk,jl->elk",jd-np.einsum("ei,ijk->ejk",mapping,ja),inverse)
            factor=np.sqrt(self.stability/mapping.size)
            residual=np.r_[residual,factor*mapping.ravel()]
            derivative=np.vstack([derivative,np.column_stack([
                np.zeros((mapping.size,self.nc)),factor*dm.reshape(-1,len(p))])])
        return residual,derivative


def fit(z_atoms,z,energies,y,family,anchors,stability=0.,budget=500,free_z=False):
    raw=np.eye(len(z)) if free_z else matrix(z_atoms,(np.asarray(z)-47)/24)
    transform=condition_columns(raw);phi=raw@transform
    obj=Objective(phi,energies,y,family,anchors,stability)
    lower,upper=energy_layout(family)
    bounds=(np.r_[np.full(obj.nc,-np.inf),lower],np.r_[np.full(obj.nc,np.inf),upper])
    records=[];best=None
    root=np.sqrt(y)
    for k,p in enumerate(starts(family)):
        def projection(params):
            g=energy_values(family,energies,params)
            c=np.linalg.lstsq(phi,root.T,rcond=1e-10)[0]
            c=np.linalg.lstsq(g,c.T,rcond=1e-10)[0].T
            res=(g@c.T@phi.T-root).ravel()/np.sqrt(root.size)
            if stability:
                mapping=energy_values(family,np.linspace(0,14,29),params)@np.linalg.inv(
                    energy_values(family,anchors,params))
                res=np.r_[res,np.sqrt(stability/mapping.size)*mapping.ravel()]
            return res
        pre=least_squares(projection,p,bounds=(lower,upper),max_nfev=min(150,budget),
                          ftol=1e-8,xtol=1e-8,gtol=1e-8)
        g=energy_values(family,energies,pre.x)
        c=np.linalg.lstsq(phi,root.T,rcond=1e-10)[0]
        c=np.linalg.lstsq(g,c.T,rcond=1e-10)[0].T
        initial=np.r_[c.ravel(),pre.x];cache=[None,None]
        def evaluate(v):
            if cache[0] is None or not np.array_equal(v,cache[0]):
                cache[:]=[v.copy(),obj.evaluate(v)]
            return cache[1]
        result=least_squares(lambda v:evaluate(v)[0],initial,jac=lambda v:evaluate(v)[1],
            bounds=bounds,max_nfev=budget,x_scale="jac",ftol=1e-9,xtol=1e-9,gtol=1e-9)
        records.append(dict(start=k,success=bool(result.success),nfev=int(result.nfev),
                            objective=float(2*result.cost),optimality=float(result.optimality)))
        if best is None or result.cost<best.cost:best=result
    coeff=transform@best.x[:obj.nc].reshape(-1,3);p=best.x[obj.nc:]
    spec=dict(format="separable_exploration_v1",z=copy.deepcopy(z_atoms),
              z_coeff=coeff.tolist(),energy_family=family,energy_parameters=p.tolist(),
              source_stability=stability,free_z_diagnostic=free_z)
    geometry=energy_geometry(energy_values(family,np.linspace(0,14,281),p),energy_values(family,anchors,p))
    pred=(energy_values(family,energies,p)@(raw@coeff).T)**2
    return spec,dict(source_rmse=float(np.sqrt(np.mean((pred-y)**2))),
        fitted_constants=sum(len(a["parameters"]) for a in z_atoms)+coeff.size+len(p),
        new_optimized_constants=len(best.x),source_z_shapes_frozen=True,
        success=bool(best.success),nfev=int(best.nfev),objective=float(2*best.cost),starts=records,
        amplification=geometry["max_identifiable_l2_gain"],invisible=geometry["invisible_directions"],
        geometry=geometry)


def source_predict(spec,ze):
    z=matrix(spec["z"],(ze[:,0]-47)/24)@np.array(spec["z_coeff"])
    g=energy_values(spec["energy_family"],ze[:,1],np.array(spec["energy_parameters"]))
    return np.sum(z*g,axis=1)**2


def make_bank(spec,z,e,y,mode):
    """The 4th Z direction is learned from source residuals, never target labels."""
    phi=matrix(spec["z"],(z-47)/24);c=np.array(spec["z_coeff"])
    if mode=="atoms":
        return condition_columns(phi)
    if mode.startswith("retained4"):
        base=phi@c
        remaining=np.sqrt(y).T-base@np.linalg.lstsq(base,np.sqrt(y).T,rcond=1e-10)[0]
        projection=phi@np.linalg.lstsq(phi,remaining,rcond=1e-10)[0]
        u,s,_=np.linalg.svd(projection,full_matrices=False)
        extra=np.linalg.lstsq(phi,u[:,0]*np.sqrt(len(z)),rcond=1e-10)[0]
        return np.column_stack([c,extra])
    return c.copy()


def z_features(spec,ze,bank,grouped):
    phi=matrix(spec["z"],(ze[:,0]-47)/24)
    if not grouped:return phi@bank
    selected=source_groups(spec);indices=[];offset=0
    for i,a in enumerate(spec["z"]):
        width=len(a["trees"])
        if i in selected:indices.extend(range(offset,offset+width))
        offset+=width
    rest=[i for i in range(offset) if i not in indices]
    if not indices or not rest:raise ValueError("Missing nontrivial source group")
    return np.column_stack([phi[:,rest]@bank[rest],phi[:,indices]@bank[indices]])


def design(model,ze):
    f=z_features(model["source"],ze,np.asarray(model["z_bank"]),model["grouped"])
    spec=model["source"];g=energy_values(spec["energy_family"],ze[:,1],np.array(spec["energy_parameters"]))
    return np.einsum("ni,nj->nij",f,g).reshape(len(ze),-1)


def target_predict(model,ze):
    return (design(model,ze)@np.array(model["weights"]))**2


def fit_target(spec,bank,grouped,ze,y,dense,smooth=0.,seed=0):
    model=dict(format="separable_target_v1",source=copy.deepcopy(spec),
               z_bank=bank.tolist(),grouped=grouped)
    d=design(model,ze);dc=design(model,dense);transform=condition_columns(dc)
    dm=d@transform;dd=dc@transform
    rank=int(np.linalg.matrix_rank(dm,tol=np.linalg.svd(dm,compute_uv=False)[0]*1e-10))
    if rank!=dm.shape[1]:raise ValueError("Unexpected invisible target directions")
    root=np.sqrt(y);initial=np.linalg.lstsq(dm,root,rcond=1e-10)[0]
    if seed:initial+=np.random.default_rng(seed).normal(0,.05,len(initial))
    ne=len(np.unique(dense[:,1]));nz=len(np.unique(dense[:,0]))
    def evaluate(v):
        s=dm@v;n=len(y)
        r=[(s*s-y)/(20*np.sqrt(n)),(s-root)/np.sqrt(20*n)]
        j=[2*s[:,None]*dm/(20*np.sqrt(n)),dm/np.sqrt(20*n)]
        if smooth:
            sc=dd@v;factor=np.sqrt(smooth/((ne-2)*nz))*(ne-1)**2/20
            r.append((factor*np.diff(sc.reshape(ne,nz)**2,n=2,axis=0)).ravel())
            j.append((factor*np.diff((2*sc[:,None]*dd).reshape(ne,nz,-1),n=2,axis=0)).reshape(-1,len(v)))
        return np.concatenate(r),np.vstack(j)
    result=least_squares(lambda v:evaluate(v)[0],initial,jac=lambda v:evaluate(v)[1],
        max_nfev=1500,ftol=1e-11,xtol=1e-11,gtol=1e-10)
    model["weights"]=(transform@result.x).tolist()
    return model,dict(success=bool(result.success),nfev=int(result.nfev),
        objective=float(2*result.cost),nominal_weights=d.shape[1],dense_rank=dm.shape[1],
        target_rank=rank,target_invisible_directions=0,smooth=smooth,seed=seed)
