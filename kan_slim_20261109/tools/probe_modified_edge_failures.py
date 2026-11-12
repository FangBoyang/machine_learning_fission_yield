"""Diagnose source interpolation and loss of energy structure during adaptation."""
from pathlib import Path
from argparse import Namespace, ArgumentParser
import copy
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from torch import nn
from interpretability.modified_edges import NumericalSource,AnchoredModel,tensor,compile_exact
from interpretability.elementary_guided import PointObjective
from interpretability.gef_guided import metrics
from run_modified_edge_study import train,predict,grid,write_json,sha


class FrozenEnergy(nn.Module):
    """Diagnostic: preserve the whole source energy-response function.

    Only a global gain is trainable in the energy branch. This is a stronger,
    explicitly imposed restriction, not a newly discovered physical law.
    """
    def __init__(self,source,seed):
        super().__init__()
        self.model=AnchoredModel('modified','modified',seed,compile_exact(source))
        for p in self.model.energy.parameters():p.requires_grad_(False)
        self.gain=nn.Parameter(torch.tensor(1.,dtype=torch.float64))

    def forward(self,ze):
        b,d=self.model.components(ze)
        return self.model.scale*torch.nn.functional.softplus(b+self.gain*d)


def run(seed,run_id):
    out=ROOT/'pipeline/output/interpretability'/run_id;out.mkdir(exist_ok=False)
    primary=ROOT/f'pipeline/output/interpretability/modified_edge_transfer_s{seed}_20261019_01'
    manifest=json.loads((primary/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='complete'
    target=pd.read_csv(primary/'target.csv');gef=pd.read_csv(primary/'source.csv')
    ck=primary/f'seed{seed}/source/selected.pth'
    saved=torch.load(ck,weights_only=False)
    source=NumericalSource(**saved['config']);source.load_state_dict(saved['state'])
    args=Namespace(steps=3000,lbfgs=60,refine_steps=3000,refine_lbfgs=60)
    info=dict(status='running',seed=seed,primary_run=str(primary),source_checkpoint_sha256=sha(ck),
        definition='Freeze the entire source energy core; fit baseline adapters and one free global energy gain.',
        trainable_parameters=62,target_rows=147,target_holdout=0,
        source_holdout_energies=[4.,10.],source_holdout_role='additional diagnostic, not pristine model-selection-independent physical validation')
    write=lambda:write_json(out/'manifest.json',info)
    write();start=time.perf_counter()
    try:
        model=FrozenEnergy(source,seed)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==62
        initial={k:v.clone() for k,v in model.model.energy.state_dict().items()}
        selected,baseline=train(model,target,out/'fixed_energy',args,f's{seed}/fixed_energy')
        for k,v in initial.items():assert torch.equal(v,model.model.energy.state_dict()[k])
        y=predict(model,target)
        result=dict(seed=seed,**selected,**metrics(target,y,{'fit':np.ones(147,bool)}),
            gain=float(model.gain.detach()),trainable_parameters=62,baseline_rmse=baseline['fit_rmse'])
        target.assign(prediction=y).to_csv(out/'target_predictions.csv',index=False)
        dense=grid(np.linspace(0,14,141));dense['prediction']=predict(model,dense)
        dense.to_csv(out/'dense_predictions.csv',index=False)
        totals=dense.groupby('E').prediction.sum()
        result.update(total_min=float(totals.min()),total_max=float(totals.max()),
                      total_rms_deviation_200=float(np.sqrt(np.mean((totals-200)**2))))
        torch.save(dict(state=model.state_dict(),source_config=source.config,seed=seed,metadata=result),out/'selected.pth')
        loaded=FrozenEnergy(NumericalSource(**source.config),seed)
        loaded.load_state_dict(torch.load(out/'selected.pth',weights_only=False)['state'])
        np.testing.assert_array_equal(predict(loaded,dense),dense.prediction)
        write_json(out/'fixed_energy_metrics.json',result)
        print('FIXED_ENERGY '+json.dumps(result),flush=True)
        # Do not use held-out GEF labels for optimization or checkpoint selection.
        held=np.isclose(gef.E,4.,atol=1e-6)|np.isclose(gef.E,10.,atol=1e-6)
        training=gef.loc[~held].reset_index(drop=True)
        fresh=NumericalSource(seed,manifest['source_grids'])
        selection,_=train(fresh,training,out/'source_energy_holdout',args,f's{seed}/source_holdout',source=True)
        gp=predict(fresh,gef)
        hr=dict(seed=seed,training_rows=len(training),heldout_rows=int(held.sum()),**selection,
            **metrics(gef,gp,{'training':~held,'heldout':held}))
        linear=np.empty(len(gef))
        for z,idx in gef.groupby('Z').groups.items():
            g=training[training.Z==z].sort_values('E')
            linear[idx]=np.interp(gef.loc[idx,'E'],g.E,g.Yield)
        hr['linear_energy_interpolation_heldout_rmse']=float(np.sqrt(np.mean((linear[held]-gef.Yield.to_numpy()[held])**2)))
        torch.save(dict(config=fresh.config,state=fresh.state_dict(),metadata=hr),out/'source_energy_holdout/selected.pth')
        gef.assign(prediction=gp,linear_interpolation=linear,heldout=held).to_csv(out/'source_energy_holdout/predictions.csv',index=False)
        write_json(out/'source_energy_holdout/metrics.json',hr)
        print('SOURCE_HOLDOUT '+json.dumps(hr),flush=True)
        info.update(status='complete',elapsed_seconds=time.perf_counter()-start,
                    fixed_energy_metrics=result,source_holdout_metrics=hr,energy_core_unchanged=True,
                    reload_exact=True,code_sha256=sha(__file__));write()
    except Exception as error:
        info.update(status='failed',error=repr(error));write();raise


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True);p.add_argument('--run-id',required=True)
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);run(a.seed,a.run_id)
