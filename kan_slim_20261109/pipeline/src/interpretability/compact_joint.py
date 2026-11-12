"""Jointly calibrate small source dictionaries and a low-dimensional E span."""
import copy
import numpy as np
from scipy.optimize import least_squares
from .product_symbolic import atom,matrix,bounds
from .compact_source import energy_matrix


def energy_bank(t,params,jac=False):
    columns=[np.ones(len(t)),np.asarray(t)]
    derivatives=[np.zeros((len(t),len(params))) for _ in columns]
    for j in range(len(params)//2):
        g,d=energy_matrix("tanh",t,params[2*j:2*j+2],True)
        columns.append(g[:,1])
        derivative=np.zeros((len(t),len(params)))
        derivative[:,2*j:2*j+2]=d[:,1,:]
        derivatives.append(derivative)
    result=np.column_stack(columns)
    return (result,np.stack(derivatives,axis=1)) if jac else result


class JointObjective:
    def __init__(self,z_atoms,z,e,y,rank,ntanh,stability=0.,anchors=None):
        self.z_atoms=copy.deepcopy(z_atoms)
        self.x=(np.asarray(z)-47)/24;self.t=(np.asarray(e)-7)/7
        self.y=np.asarray(y)
        self.rank=rank;self.ntanh=ntanh
        self.widths=[len(a["parameters"]) for a in z_atoms]
        self.nzshape=sum(self.widths)
        self.mz=sum(len(a["trees"]) for a in z_atoms)
        self.me=ntanh+2
        self.na=self.mz*rank;self.nb=self.me*rank
        self.zscale=np.sqrt(np.mean(matrix(z_atoms,self.x)**2,axis=0))
        self.zscale=np.maximum(self.zscale,1e-10)
        self.stability=float(stability)
        self.anchors=None if anchors is None else (np.asarray(anchors)-7)/7
        if self.stability and (rank!=3 or self.anchors is None or len(self.anchors)!=3):
            raise ValueError("This stability comparison requires three independent energy functions and anchors")

    def unpack(self,v):
        a=v[:self.na].reshape(self.mz,self.rank)
        b=v[self.na:self.na+self.nb].reshape(self.me,self.rank)
        zflat=v[self.na+self.nb:self.na+self.nb+self.nzshape]
        params=[];i=0
        for width in self.widths:
            params.append(zflat[i:i+width]);i+=width
        ep=v[self.na+self.nb+self.nzshape:]
        return a,b,params,ep

    def evaluate(self,v):
        a,b,zparams,ep=self.unpack(v)
        phi=matrix(self.z_atoms,self.x,parameters=zparams)/self.zscale
        psi,epjac=energy_bank(self.t,ep,True)
        f,g=phi@a,psi@b
        s=g@f.T
        ja=np.einsum("zi,er->ezir",phi,g).reshape(self.y.size,self.na)
        jb=np.einsum("ej,zr->ezjr",psi,f).reshape(self.y.size,self.nb)
        dz=[]
        for block,parameters in enumerate(zparams):
            for k in range(len(parameters)):
                complex_params=[p.astype(complex) for p in zparams]
                complex_params[block][k]+=1e-25j
                dp=matrix(self.z_atoms,self.x,parameters=complex_params).imag/1e-25/self.zscale
                dz.append((g@(dp@a).T).ravel())
        jz=np.column_stack(dz) if dz else np.empty((self.y.size,0))
        je=np.einsum("ejk,jr,zr->ezk",epjac,b,f).reshape(self.y.size,len(ep))
        j=np.column_stack([ja,jb,jz,je])
        s=s.ravel();y=self.y.ravel();n=len(y)
        residual=np.r_[(s*s-y)/(20*np.sqrt(n)),(s-np.sqrt(y))/np.sqrt(20*n)]
        jac=np.vstack([2*s[:,None]*j/(20*np.sqrt(n)),j/np.sqrt(20*n)])
        if self.stability:
            ed,jed=energy_bank(np.linspace(-1,1,29),ep,True)
            ea,jea=energy_bank(self.anchors,ep,True)
            ga=ea@b
            inverse=np.linalg.inv(ga)
            mapping=(ed@b)@inverse
            derivative=np.zeros((29,3,len(v)))
            for i in range(self.me):
                for r in range(3):
                    change=np.zeros((29,3))
                    change[:,r]=ed[:,i]-mapping@ea[:,i]
                    derivative[:,:,self.na+i*3+r]=change@inverse
            for k in range(len(ep)):
                change=jed[:,:,k]@b-mapping@(jea[:,:,k]@b)
                derivative[:,:,-len(ep)+k]=change@inverse
            factor=np.sqrt(self.stability/mapping.size)
            residual=np.r_[residual,factor*mapping.ravel()]
            jac=np.vstack([jac,factor*derivative.reshape(-1,len(v))])
        return residual,jac

    def initialize(self,variant):
        ep=[]
        centers=[-.65,.4,-.1] if variant==0 else [-.9,.1,.7]
        widths=[.35,.6,.8] if variant==0 else [.18,.8,.4]
        for center,width in zip(centers[:self.ntanh],widths):
            ep.extend([center,np.log(width)])
        ep=np.array(ep)
        phi=matrix(self.z_atoms,self.x)/self.zscale
        psi=energy_bank(self.t,ep)
        u,s,vt=np.linalg.svd(np.sqrt(self.y),full_matrices=False)
        f=vt[:self.rank].T*np.sqrt(s[:self.rank])
        g=u[:,:self.rank]*np.sqrt(s[:self.rank])
        a=np.linalg.lstsq(phi,f,rcond=1e-11)[0]
        b=np.linalg.lstsq(psi,g,rcond=1e-11)[0]
        zparams=np.concatenate([np.array(a["parameters"]) for a in self.z_atoms])
        return np.r_[a.ravel(),b.ravel(),zparams,ep]

    def constraints(self):
        low=[-np.inf]*(self.na+self.nb);high=[np.inf]*(self.na+self.nb)
        for a in self.z_atoms:
            l,h=bounds(a["family"],80.)
            low+=l;high+=h
        for _ in range(self.ntanh):
            low.extend([-1.4,np.log(.08)]);high.extend([1.4,np.log(2.)])
        return np.array(low),np.array(high)

    def export(self,v):
        a,b,zparams,ep=self.unpack(v)
        z=copy.deepcopy(self.z_atoms)
        for block,p in zip(z,zparams):block["parameters"]=p.tolist()
        e=[atom("constant"),atom("power1")]
        e.extend(atom("tanh",ep[2*j:2*j+2]) for j in range(self.ntanh))
        return dict(format="analytic_product_kan_v1",rank=self.rank,
                    coordinates=["(Z-47)/24","(E-7)/7"],output="square",
                    z=z,e=e,z_coeff=(a/self.zscale[:,None]).tolist(),e_coeff=b.tolist())


def fit_joint(z_atoms,z,e,y,rank=3,ntanh=2,max_nfev=600,stability=0.,anchors=None):
    objective=JointObjective(z_atoms,z,e,y,rank,ntanh,stability,anchors)
    lower,upper=objective.constraints()
    records=[];best=None
    for variant in (0,1):
        initial=np.clip(objective.initialize(variant),lower+1e-10,upper-1e-10)
        cache=[None,None]
        def calculate(v):
            if cache[0] is None or not np.array_equal(cache[0],v):
                cache[:]=[v.copy(),objective.evaluate(v)]
            return cache[1]
        result=least_squares(lambda v:calculate(v)[0],initial,jac=lambda v:calculate(v)[1],
                            bounds=(lower,upper),x_scale="jac",max_nfev=max_nfev,
                            ftol=1e-9,xtol=1e-9,gtol=1e-9)
        records.append(dict(variant=variant,success=bool(result.success),
                            nfev=int(result.nfev),objective=float(2*result.cost),
                            optimality=float(result.optimality)))
        if best is None or result.cost<best.cost:best=result
    residual,_=objective.evaluate(best.x)
    info=dict(fitted_constants=len(best.x),gauge_redundancy_upper=rank*rank,
              energy_dimension=rank,raw_e_basis=ntanh+2,z_basis=objective.mz,
              source_rmse=float(np.sqrt(np.mean((residual[:y.size]*20*np.sqrt(y.size))**2))),
              objective=float(2*best.cost),success=bool(best.success),nfev=int(best.nfev),
              source_stability_weight=stability,
              source_stability_penalty=float(residual[2*y.size:]@residual[2*y.size:]),
              z_shapes_jointly_refined=True,starts=records,
              model_count_note="Stored fitted constants include factorization gauge redundancy")
    return objective.export(best.x),info
