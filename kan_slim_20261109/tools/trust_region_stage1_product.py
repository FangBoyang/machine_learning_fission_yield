"""Jacobian-scaled calibration of the existing analytic graph, source only."""
import copy
import json
import time
from argparse import ArgumentParser
from run_stage1_product_screen import (
    OUT, grid, source_model, load_data, predict, write, emit)
import numpy as np
import torch
from scipy.optimize import least_squares
from interpretability.product_symbolic import (
    SymbolicProduct, tensor, checks, matrix, write_formula, bounds)


def main():
    parser=ArgumentParser()
    parser.add_argument("--candidate",default="candidate3_continued")
    parser.add_argument("--blocks",type=int,default=4)
    parser.add_argument("--evaluations",type=int,default=60)
    parser.add_argument("--emphasis",type=float,default=.25)
    args=parser.parse_args()
    torch.set_num_threads(1)
    dest=OUT/(args.candidate+"_scaled")
    dest.mkdir(exist_ok=False)
    write(dest/"plan.json",dict(
        reason="near-alias sine coefficients make unscaled optimization poorly conditioned",
        changes="exact forward-mode Jacobian, Jacobian parameter scaling, same formula structure",
        candidate=args.candidate,blocks=args.blocks,evaluations_per_block=args.evaluations,
        residual_reweighting=f"after each block, all 49 curve MSEs receive weight max(MSE/.0025,1)^{args.emphasis}",
        gates="unchanged; all49 curve diagnostic also checked",target_labels=0))
    model=SymbolicProduct.from_export(json.loads((OUT/args.candidate/"formula.json").read_text()))
    source=source_model()
    ex=np.arange(0,14.001,.2);ze=grid(ex)
    select=grid(np.arange(.1,14,.2));truth_select=predict(source,select).reshape(-1,49)
    target=predict(source,ze).reshape(-1,49)
    scale=np.maximum(target.std(0),.02*target.max())
    metric=np.sqrt(.5/scale**2+.5/target.std()**2)[None,:]
    named=list(model.named_parameters())
    sizes=[p.numel() for _,p in named];offsets=np.r_[0,np.cumsum(sizes)]
    shapes=[p.shape for _,p in named]
    def unflatten(t):
        return {name:t[a:b].reshape(shape) for (name,_),a,b,shape in
            zip(named,offsets[:-1],offsets[1:],shapes)}
    def factors(t,axis):
        par=unflatten(t)
        x=tensor((np.arange(23,72)-47)/24 if axis=="z" else (ex-7)/7)
        pp=[par[f"params.{axis}.{i}"] for i in range(len(model.specs[axis]))]
        return matrix(model.specs[axis],x,torch,pp)@par[axis+"_coeff"]
    jz=torch.func.jacfwd(lambda t:factors(t,"z"))
    je=torch.func.jacfwd(lambda t:factors(t,"e"))
    start=np.concatenate([p.detach().numpy().ravel() for _,p in named])
    lower=np.full_like(start,-np.inf);upper=np.full_like(start,np.inf)
    for i,(name,_) in enumerate(named):
        if name.startswith("params."):
            _,axis,k=name.split(".")
            lo,hi=bounds(model.specs[axis][int(k)]["family"],80 if axis=="z" else 18)
            lower[offsets[i]:offsets[i+1]]=lo
            upper[offsets[i]:offsets[i+1]]=hi
    if not np.all((start>=lower)&(start<=upper)):
        raise ValueError("Existing expression outside declared constant-search bounds")
    cache={}
    counter=0
    begun=time.perf_counter()
    weight=metric
    def evaluate(p,need_jac=False):
        nonlocal cache,counter
        if "p" not in cache or not np.array_equal(p,cache["p"]):
            tt=tensor(p)
            f,g=factors(tt,"z").detach().numpy(),factors(tt,"e").detach().numpy()
            raw=g@f.T
            residual=((raw**2-target)*weight).ravel()
            cache=dict(p=p.copy(),f=f,g=g,raw=raw,residual=residual)
            counter+=1
            if counter%20==0:
                emit("SCALED_PROGRESS",dict(evaluations=counter,
                    objective=float(np.mean(residual**2)),
                    seconds=time.perf_counter()-begun))
        if need_jac and "jacobian" not in cache:
            tt=tensor(p)
            fz,ge=jz(tt).detach().numpy(),je(tt).detach().numpy()
            jac=np.einsum("er,zrp->ezp",cache["g"],fz)+np.einsum("erp,zr->ezp",ge,cache["f"])
            cache["jacobian"]=(jac*(2*cache["raw"]*weight)[:,:,None]).reshape(len(ze),-1)
        return cache["jacobian"] if need_jac else cache["residual"]
    # Check Jacobian direction numerically before accepting optimizer results.
    rng=np.random.default_rng(17)
    direction=rng.normal(size=len(start))/np.maximum(np.linalg.norm(evaluate(start,True),axis=0),1.)
    eps=1e-5
    exact=evaluate(start,True)@direction
    finite=(evaluate(start+eps*direction)-evaluate(start-eps*direction))/(2*eps)
    jacerror=float(np.linalg.norm(exact-finite)/max(np.linalg.norm(exact),1e-10))
    if jacerror>1e-4:
        raise AssertionError(f"Jacobian check failed {jacerror}")
    write(dest/"jacobian_check.json",dict(relative_directional_error=jacerror))
    history=[]
    for block in range(args.blocks):
        result=least_squares(lambda p:evaluate(p),start,jac=lambda p:evaluate(p,True),
            bounds=(lower,upper),x_scale="jac",method="trf",
            max_nfev=args.evaluations,ftol=1e-10,xtol=1e-11,gtol=1e-10)
        start=result.x
        with torch.no_grad():
            new=unflatten(tensor(start))
            for name,par in model.named_parameters():
                par.copy_(new[name])
        c=checks(truth_select,predict(model,select).reshape(-1,49))
        c.update(block=block+1,optimizer_status=int(result.status),evaluations=counter)
        history.append(c)
        write_formula(dest,model.export());write(dest/"history.json",history)
        emit("SCALED",c)
        if c["accepted"] and c["max_all49_curve_nrmse"]<=.05:
            break
        # A generic all-charge minimax emphasis, never a parity or selected-Z loss.
        train_pred=predict(model,ze).reshape(-1,49)
        curve_mse=np.mean(((train_pred-target)/scale)**2,axis=0)
        weight=metric*np.maximum(curve_mse/.0025,1.)[None,:]**args.emphasis
        cache={}
    d,_,_,_=load_data()
    rmse=float(np.sqrt(np.mean((predict(model,d[["Z","E"]].values)-d.Yield.values)**2)))
    c.update(constants=sum(p.numel() for p in model.parameters()),source_fit_rmse=rmse,
             source_fit_pass=rmse<=.15)
    c["eligible"]=bool(c["accepted"] and rmse<=.15 and c["constants"]<=200)
    write(dest/"selection.json",c)


if __name__=="__main__":
    main()
