"""Predeclared optimization continuation; same structure and same gates."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from run_stage1_product_screen import (
    ROOT, OUT, grid, source_model, load_data, predict, write, emit)
from interpretability.product_symbolic import (
    SymbolicProduct, tensor, checks, linear_refit, write_formula)


def main():
    torch.set_num_threads(1)
    dest = OUT/"candidate3_continued"
    dest.mkdir(exist_ok=False)
    write(dest/"plan.json", dict(reason="187-constant candidate passed global but failed 5% fixed-Z energy gates",
        changes="optimizer continuation only, same candidate families and same gate",
        maximum_blocks=5, lbfgs_iterations_per_block=400, weighted_linear_cycles_per_block=8,
        data="same GEF numerical source queries at 0:0.2:14; zero target labels",
        stop="all 49 energy curves <=5% on selection queries, or budget exhausted"))
    model=SymbolicProduct.from_export(json.loads((OUT/"candidate3/formula.json").read_text()))
    source=source_model()
    x=tensor(grid(np.arange(0,14.001,.2)))
    sel=grid(np.arange(.1,14,.2))
    truth_sel=predict(source,sel).reshape(-1,49)
    with torch.no_grad():
        yy=source(x); ym=yy.reshape(-1,49)
        scale=torch.maximum(ym.std(0,unbiased=False),.02*ym.max()).repeat(len(ym))
    def loss():
        pred=model(x)
        return .5*((pred-yy)/scale).square().mean()+.5*((pred-yy)/ym.std()).square().mean()
    history=[]
    best_state=copy.deepcopy(model.state_dict());best=float(loss().detach())
    for block in range(1,6):
        als=linear_refit(model,source,x.numpy())
        after_als=float(loss().detach())
        if after_als<best:
            best,best_state=after_als,copy.deepcopy(model.state_dict())
        else:
            model.load_state_dict(best_state)
        opt=torch.optim.LBFGS(model.parameters(),max_iter=400,history_size=50,
            line_search_fn="strong_wolfe",tolerance_grad=1e-11,tolerance_change=1e-14)
        def closure():
            opt.zero_grad();v=loss();v.backward();return v
        opt.step(closure)
        v=float(loss().detach())
        if np.isfinite(v) and v<best:
            best,best_state=v,copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        result=checks(truth_sel,predict(model,sel).reshape(-1,49))
        result.update(block=block,loss=best,after_als=after_als)
        history.append(result)
        emit("CONTINUED",result)
        write(dest/"history.json",history)
        write_formula(dest,model.export())
        if result["accepted"] and result["max_all49_curve_nrmse"]<=.05:
            break
    d,_,_,_=load_data()
    rmse=float(np.sqrt(np.mean((predict(model,d[["Z","E"]].values)-d.Yield.values)**2)))
    result.update(z_terms=12,e_terms=7,constants=sum(p.numel() for p in model.parameters()),
                  source_fit_rmse=rmse,source_fit_pass=rmse<=.15)
    result["eligible"]=bool(result["accepted"] and rmse<=.15 and result["constants"]<=200)
    write(dest/"selection.json",result)


if __name__=="__main__":
    main()
