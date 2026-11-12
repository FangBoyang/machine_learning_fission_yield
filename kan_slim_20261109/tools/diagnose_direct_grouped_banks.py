"""Recorded follow-up to compression/positivity pilot; all choices are diagnostic."""
import run_direct_grouped_refinement as run
from interpretability import direct_grouped_refinement as m
from interpretability.grouped_product_transfer import grid
import numpy as np
import pandas as pd

def main():
    z,e,sy=run.data();t=pd.read_csv(run.PREVIOUS/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze,y=t[["Z","E"]].to_numpy(),t.Yield.to_numpy()
    source=m.adapt_source(run.read(run.PREVIOUS/"source/full/z12_linear_exp_a1/model.json"))
    choices=[("source3",(5,3),False,False),("source3",(4,4),False,False),
        ("source3_constant",(5,3),False,False),("source3_constant",(5,3),True,False),
        ("source3_constant",(5,3),True,True),("source3_constant",(6,3),False,False),
        ("source3_constant",(6,3),True,False),("source3_constant",(6,3),True,True)]
    run.write(run.OUT/"bank_followup_protocol.json",dict(reason="After initial numerical pilots: retain original three source columns in each group, reallocate residual directions, optionally preserve the existing constant atom.",
        choices=choices,posthoc=True,new_source_functions=False,
        total_equality="Extra diagnostic only: match the sums of observed target labels at the three training anchors via linear equalities; no output normalization. Not used in unconstrained working candidate."))
    rows=[]
    for mode,ranks,positive,totals in choices:
        label=f"{mode}_{ranks[0]}_{ranks[1]}_p{int(positive)}_t{int(totals)}";dest=run.OUT/"bank_followup"/label
        bank=m.make_banks(source,z,e,sy,ranks,mode)
        fit,info=m.fit_target(source,bank,ze,y,grid(np.linspace(0,14,29),z),positive=positive,anchor_totals=totals)
        info.update(run.metrics(fit,ze,y,z));info.update(bank=label,path=str(dest.relative_to(run.OUT)),candidate="previous_shared")
        run.write(dest/"model.json",fit);run.write(dest/"fit_info.json",info);rows.append(info)
        run.emit({k:info[k] for k in ["bank","success","rmse","total_min","total_max","min_yield","osc_positive_variation","kkt_stationarity_max"]})
    pd.DataFrame(rows).to_csv(run.OUT/"bank_followup.csv",index=False)

if __name__=="__main__":main()
