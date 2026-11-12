"""One bounded 146-parameter tanh capacity check after the 58-parameter trial."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from torch import nn
from interpretability.fixed_shape_edges import FixedLayer, features, tensor, shape_digest, numpy_predict,export_standalone
from run_modified_edge_study import train,predict,grid,write_json,sha
from run_fixed_shape_study import OUT,TARGET_ARGS


class WideCore(nn.Module):
    def __init__(self,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.layers=nn.ModuleList([FixedLayer(a,b,'tanh') for a,b in zip([3,8,4],[8,4,1])])
            self.layers[-1].bias.data.fill_(-3.)
    def forward(self,x):
        h=features(x)
        for layer in self.layers:h=layer(h)
        return h[:,0]
    def export(self):return [layer.export() for layer in self.layers]


class WideTanh(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.config=dict(seed=seed,anchor=14.,scale=20.,parity=True,width=[3,8,4,1])
        self.baseline=WideCore(seed);self.energy=WideCore(seed+1000)
    def forward(self,x):
        r=torch.stack([x[:,0],torch.full_like(x[:,1],14.)],-1)
        return 20*torch.nn.functional.softplus(self.baseline(r)+self.energy(x)-self.energy(r))
    def export(self):
        return dict(format='fixed_shape_capacity_reference_v1',config=self.config,
                    baseline=self.baseline.export(),energy=self.energy.export())


def run(seed):
    folder=OUT/f'capacity_seed{seed}';folder.mkdir(exist_ok=False)
    protocol=dict(seed=seed,status='running',width=[3,8,4,1],parameters=146,all_target_rows=147,
        shape='fixed tanh, external weights and node biases only',common_parity_input=True,
        reason='bounded post-hoc capacity sensitivity because 58-parameter tanh underfits the 14 MeV baseline',
        designation='not a parameter-matched comparison; no hyperparameter search',optimizer=vars(TARGET_ARGS),
        code_sha256=sha(Path(__file__)))
    write_json(folder/'protocol.json',protocol)
    target=pd.read_csv(OUT/'target.csv');m=WideTanh(seed)
    assert sum(p.numel() for p in m.parameters())==146
    before=shape_digest(m)
    info,baseline=train(m,target,folder/'fit',TARGET_ARGS,f's{seed}/wide_tanh')
    assert shape_digest(m)==before
    yp=predict(m,target);dense=grid(np.linspace(0,14,141));dp=predict(m,dense)
    total=dp.reshape(141,49).sum(1)
    row=dict(seed=seed,fit_rmse=float(np.sqrt(np.mean((yp-target.Yield)**2))),
        total_min=float(total.min()),total_max=float(total.max()),
        total_rms_deviation_200=float(np.sqrt(np.mean((total-200)**2))),baseline_rmse=baseline['fit_rmse'],**info)
    # info includes the same parameter count; preserve one unambiguous field.
    write_json(folder/'metrics.json',row)
    torch.save(dict(state=m.state_dict(),seed=seed,metadata=row),folder/'selected.pth')
    loaded=WideTanh(seed);loaded.load_state_dict(torch.load(folder/'selected.pth',weights_only=False)['state'])
    np.testing.assert_array_equal(predict(loaded,dense),dp)
    np.testing.assert_allclose(numpy_predict(m.export(),dense.Z,dense.E),dp,atol=1e-8,rtol=1e-9)
    export_standalone(folder,m.export())
    target.assign(prediction=yp).to_csv(folder/'target_predictions.csv',index=False)
    dense.assign(prediction=dp).to_csv(folder/'dense_predictions.csv',index=False)
    write_json(folder/'audit.json',dict(frozen_shape_unchanged=True,parameters=146,all147=True,
        numpy_max_error=float(np.max(abs(numpy_predict(m.export(),dense.Z,dense.E)-dp))),reload_exact=True))
    protocol.update(status='complete',metrics=row);write_json(folder/'protocol.json',protocol)
    print('CAPACITY_COMPLETE '+json.dumps(row),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);run(a.seed)
