"""Read-only checkpoint interventions; no training or checkpoint overwrite."""
from pathlib import Path
import copy
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.two_input_edges import load_model, FixedModel, features, tensor
from run_modified_edge_study import predict, grid, sha, write_json

OUT = ROOT/'pipeline/output/interpretability/two_input_compositional_20261020_01'
DEST = ROOT/'pipeline/output/interpretability/two_input_failure_diagnosis_20261020_01'


def inputs(core, x):
    h = features(x)
    result = []
    with torch.no_grad():
        for layer in core.layers:
            result.append(h.detach().numpy())
            h = layer(h)
    return result


def stats(name, seed, target, p, dense, y):
    yt = target.Yield.to_numpy().reshape(3,49)
    py = np.asarray(p).reshape(3,49)
    yy = np.asarray(y).reshape(141,49)
    totals = yy.sum(1)
    return dict(seed=seed, intervention=name, fit_rmse=float(np.sqrt(np.mean((py-yt)**2))),
                total_min=float(totals.min()),total_max=float(totals.max()),
                yield_max=float(yy.max()),
                energy_second_difference_rms=float(np.sqrt(np.mean(np.diff(yy,n=2,axis=0)**2))))


def main():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=False)
    target = pd.read_csv(OUT/'target.csv')
    gef = pd.read_csv(OUT/'source.csv')
    dense = grid(np.linspace(0,14,141))
    x = tensor(dense[['Z','E']].to_numpy())
    ref = torch.stack([x[:,0],torch.full_like(x[:,1],14.)],-1)
    rows, domains, weights, paths, curves = [],[],[],[],[]
    before_hashes = {}
    for seed in [1,2,3]:
        ckpt = OUT/f'seed{seed}/both/selected.pth'
        before_hashes[str(ckpt)] = sha(ckpt)
        model, _ = load_model(ckpt)
        sf = json.loads((OUT/f'seed{seed}/source/selected_edges.json').read_text())
        source = FixedModel('modified','modified',seed,formula=sf)
        source_domains = inputs(source.energy,x)
        for branch, xx in [('baseline',ref),('energy',x)]:
            core = getattr(model,branch)
            for li,(h, hs, layer) in enumerate(zip(inputs(core,xx),source_domains,core.layers)):
                low,high = hs.min(0),hs.max(0)
                for i in range(h.shape[1]):
                    knots = layer.knots[0,i].numpy()
                    domains.append(dict(seed=seed,branch=branch,layer=li,input=i,
                        source_low=float(low[i]),source_high=float(high[i]),
                        target_low=float(h[:,i].min()),target_high=float(h[:,i].max()),
                        fraction_outside_source=float(np.mean((h[:,i]<low[i]-1e-8)|(h[:,i]>high[i]+1e-8))),
                        fraction_outside_full_spline_support=float(np.mean((h[:,i]<knots[0])|(h[:,i]>=knots[-1])))))
                weights.append(dict(seed=seed,branch=branch,layer=li,
                    external_weight_max=float(layer.a.detach().abs().max()),
                    node_bias_max=float(layer.bias.detach().abs().max())))
        variants = {'source_initial':source,'trained_both':model}
        restored = copy.deepcopy(model)
        restored.energy = copy.deepcopy(source.energy)
        variants['restore_entire_source_energy_branch'] = restored
        restored_internal = copy.deepcopy(model)
        for branch in ['baseline','energy']:
            for li in [0,1]:
                getattr(restored_internal,branch).layers[li].load_state_dict(
                    getattr(source,branch).layers[li].state_dict())
        variants['restore_internal_weights_keep_final_readouts'] = restored_internal
        for name,m in variants.items():
            p,y = predict(m,target),predict(m,dense)
            rows.append(stats(name,seed,target,p,dense,y))
            curves.append(dense.assign(seed=seed,intervention=name,prediction=y))
            if name == 'trained_both':
                # This is an explicit diagnostic postprocessing intervention,
                # never claimed as a retrained model or used to replace outputs.
                pn = (200*p.reshape(3,49)/p.reshape(3,49).sum(1)[:,None]).ravel()
                yn = (200*y.reshape(141,49)/y.reshape(141,49).sum(1)[:,None]).ravel()
                rows.append(stats('post_normalize_only_diagnostic',seed,target,pn,dense,yn))
                curves.append(dense.assign(seed=seed,intervention='post_normalize_only_diagnostic',prediction=yn))
        initial = source.state_dict()
        final = model.state_dict()
        parameter_names = set(dict(model.named_parameters()))
        for alpha in [0.,.25,.5,.75,1.]:
            state = {k:(1-alpha)*initial[k]+alpha*final[k] if k in parameter_names else final[k]
                     for k in final}
            probe = copy.deepcopy(model);probe.load_state_dict(state)
            p,y = predict(probe,target),predict(probe,dense)
            paths.append(dict(alpha=alpha,**stats('parameter_interpolation',seed,target,p,dense,y)))
    pd.DataFrame(rows).to_csv(DEST/'interventions.csv',index=False)
    pd.DataFrame(domains).to_csv(DEST/'hidden_domains.csv',index=False)
    pd.DataFrame(weights).to_csv(DEST/'external_weights.csv',index=False)
    pd.DataFrame(paths).to_csv(DEST/'parameter_path.csv',index=False)
    pd.concat(curves,ignore_index=True).to_csv(DEST/'predictions.csv',index=False)
    # Algebraic compressibility diagnostic only. This SVD is not a trained KAN,
    # a selected rank, a target validation, or evidence of physical mode labels.
    g = gef.pivot(index='E',columns='Z',values='Yield').to_numpy()
    t = target.pivot(index='E',columns='Z',values='Yield').to_numpy()
    u,s,vt = np.linalg.svd(g,full_matrices=False)
    ranks=[]
    for rank in range(1,7):
        source_rec=(u[:,:rank]*s[:rank])@vt[:rank]
        projected=(t@vt[:rank].T)@vt[:rank]
        ranks.append(dict(rank=rank,source_rmse=float(np.sqrt(np.mean((source_rec-g)**2))),
            target_free_coefficient_projection_rmse=float(np.sqrt(np.mean((projected-t)**2))),
            source_relative_frobenius_error=float(np.linalg.norm(source_rec-g)/np.linalg.norm(g)),
            target_projection_min=float(projected.min())))
    write_json(DEST/'rank_diagnostic.json',ranks)
    assert all(sha(Path(p))==v for p,v in before_hashes.items())
    write_json(DEST/'audit.json',dict(status='complete',training_performed=False,
        checkpoint_hashes_unchanged=True,checkpoint_hashes=before_hashes,
        intervention_warning='posthoc interventions not refitted; fit changes do not establish a unique causal allocation',
        rank_warning='source matrix SVD with target projection; no target energy law or predictive validation',
        source_run=str(OUT)))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print('RANK '+json.dumps(ranks),flush=True)
    print('DOMAINS '+pd.DataFrame(domains).groupby(['seed','branch']).fraction_outside_source.max().to_string(),flush=True)


if __name__=='__main__':
    main()
