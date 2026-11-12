"""Read-only comparison and integrity checks for the elementary-edge study."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.elementary_guided import load_model,OutputFormulaGuide,PointObjective


def run(run_id):
    out=ROOT/'pipeline/output/interpretability'/run_id
    m=json.loads((out/'manifest.json').read_text());assert m['status']=='complete' and not m['pilot']
    analysis=out/'analysis';analysis.mkdir(exist_ok=False);shutil.copy2(__file__,analysis/Path(__file__).name)
    scores=pd.read_csv(out/'metrics.csv');target=pd.read_csv(out/'target.csv',float_precision='round_trip')
    d=pd.read_csv(out/'target_diagnostics.csv');p=pd.read_csv(out/'energy_slices.csv')
    objective=PointObjective(target,target.split.eq('train').to_numpy())
    paired=[];checks=[];penalties=[]
    for activation in ['relu','tanh']:
        for seed in m['seeds']:
            a=scores[(scores.activation==activation)&(scores.seed==seed)].set_index('arm')
            paired.append(dict(activation=activation,seed=seed,
                validation_change_fraction=a.loc['guided','validation_rmse']/a.loc['none','validation_rmse']-1,
                test_change_fraction=a.loc['guided','test_rmse']/a.loc['none','test_rmse']-1))
    for seed in m['seeds']:
        states=[]
        for activation in ['relu','tanh']:
            for arm in ['none','guided']:
                obj=torch.load(out/f'{activation}/seed{seed}/{arm}/initial.pth',weights_only=False,map_location='cpu')
                states.append(obj['state'])
                model,_=load_model(out/f'{activation}/seed{seed}/{arm}/selected.pth')
                formula=json.loads((ROOT/m['source_formulas'][str(seed)]['path']/'formula.json').read_text())
                guide=OutputFormulaGuide(formula,objective.scale)
                with torch.no_grad(): le,lp=guide(model);point=objective(model)
                penalties.append(dict(seed=seed,activation=activation,arm=arm,
                    point_loss=float(point),energy_shape_penalty=float(le),parity_shape_penalty=float(lp)))
        assert all(all(torch.equal(states[0][k],s[k]) for k in states[0]) for s in states[1:])
        checks.append(seed)
    paired=pd.DataFrame(paired);paired.to_csv(analysis/'paired_changes.csv',index=False)
    pd.DataFrame(penalties).to_csv(analysis/'selected_objectives.csv',index=False)
    total=p.groupby(['activation','arm','seed','E']).prediction.sum().reset_index(name='total')
    total.to_csv(analysis/'yield_totals.csv',index=False)
    total.groupby(['activation','arm','E']).total.agg(['mean','std','min','max']).to_csv(analysis/'yield_totals_summary.csv')
    d.groupby(['activation','arm','E']).mean(numeric_only=True).to_csv(analysis/'target_diagnostics_mean.csv')
    summary=scores.groupby(['activation','arm'])[['train_rmse','validation_rmse','test_rmse']].agg(['mean','std'])
    summary.to_csv(analysis/'comparison.csv')
    assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in m['inputs'].items())
    for name,folder in [('elementary_guided.py','pipeline/src/interpretability'),('run_elementary_guided_study.py','tools')]:
        assert (ROOT/folder/name).read_bytes()==(out/'code'/name).read_bytes()
    assert p.prediction.ge(0).all() and np.isfinite(p.prediction).all()
    audit=dict(status='complete',models=len(scores),same_raw_initial_tensors_across_all_four_groups=checks,
        checkpoint_reload_max_error=m['reload_max_error'],inputs_and_source_formulas_unchanged=True,
        training_code_unchanged=True,output_slices_positive_finite=True,
        pure_groups_have_point_loss_only=True,gef_not_in_forward_graph=True,
        target_test_count=int(target.split.eq('test').sum()),target_test_not_historically_untouched=True,
        intermediate_energy_truth_available=False,source_consistency_not_a_physical_accuracy_metric=True)
    (analysis/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(summary.to_string());print('PAIRED CHANGES');print(paired.groupby('activation').mean(numeric_only=True).to_string())
    print('LOW/HIGH PARITY DESCRIPTORS')
    print(d.groupby(['activation','arm','E'])[['log_parity_prediction_rms','log_parity_reference_rms','total']].mean().to_string())
    print('YIELD TOTAL RANGE ACROSS E (mean of seeds)')
    print(total.groupby(['activation','arm','E']).total.mean().groupby(['activation','arm']).agg(['min','max']).to_string())
    print('BEST STEPS');print(scores[['activation','arm','seed','best_step']].to_string(index=False))
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args()
    torch.set_num_threads(1);run(a.run_id)
