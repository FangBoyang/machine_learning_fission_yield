"""Export the remaining edge functions and verify the saved charge KAN."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import torch

from interpretability.charge_pilot import load_checkpoint, prepare_arrays, predict, sha256, d3_values


def main(folder):
    torch.set_num_threads(2)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete':
        raise ValueError('Training run is not complete')
    model, saved = load_checkpoint(folder/'selected_model.pth')
    frame = pd.read_csv(folder/'charge_data.csv')
    x, _, training, transform = prepare_arrays(frame)
    if transform != saved['transform']:
        raise ValueError('Checkpoint transform differs from saved training data')
    values, raw = predict(model, x, transform)
    recorded = pd.read_csv(folder/'predictions.csv')[manifest['selected']].to_numpy()
    np.testing.assert_allclose(values, recorded, atol=1e-12, rtol=1e-12)
    model.save_act = True
    with torch.no_grad():
        model(x)
        hidden = model.acts[1].detach().clone()
        # Independently compose the two layers and every node affine.
        first = model.act_fun[0](x)[2].sum(dim=2)
        first = (first*model.subnode_scale[0]+model.subnode_bias[0])*model.node_scale[0]+model.node_bias[0]
        second = model.act_fun[1](first)[2].sum(dim=2)
        second = (second*model.subnode_scale[1]+model.subnode_bias[1])*model.node_scale[1]+model.node_bias[1]
        torch.testing.assert_close(second[:,0], torch.tensor(raw), atol=1e-12, rtol=1e-12)
    count = model.width_in[1]
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'] if f in fonts), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'path'})
    fig, axes = plt.subplots(count, 3, figsize=(12.6, 3.2*count+1.2), squeeze=False)
    rows = []
    for node in range(count):
        for feature, label in enumerate(['Z', 'E']):
            physical = np.linspace(transform['lower'][feature], transform['upper'][feature], 501)
            u = 2*(physical-transform['lower'][feature])/(transform['upper'][feature]-transform['lower'][feature])-1
            query = torch.zeros((len(u),2),dtype=torch.float64)
            query[:,feature] = torch.tensor(u)
            with torch.no_grad():
                edge = model.act_fun[0](query)[2][:,node,feature].numpy()
                observed_x = torch.unique(x[:,feature])
                obs = torch.zeros((len(observed_x),2),dtype=torch.float64)
                obs[:,feature] = observed_x
                observed_y = model.act_fun[0](obs)[2][:,node,feature].numpy()
            physical_observed = ((observed_x.numpy()+1)/2*(transform['upper'][feature]-transform['lower'][feature])+
                                 transform['lower'][feature])
            axes[node,feature].plot(physical,edge,color='#1769aa',lw=1.6)
            axes[node,feature].scatter(physical_observed,observed_y,s=14,color='#202934',zorder=3)
            axes[node,feature].set_xlabel('电荷数 Z' if feature==0 else '入射中子能量 E / MeV')
            axes[node,feature].set_title(f'{label} → h{node+1} 的边函数')
            for p, scaled, y in zip(physical,u,edge):
                rows.append(dict(edge=f'L0_I{feature}_O{node}', input_physical=p, input_network=scaled, output=y))
        grid = torch.linspace(float(hidden[:,node].min()),float(hidden[:,node].max()),501,dtype=torch.float64)
        query = hidden[:1].repeat(len(grid),1)
        query[:,node] = grid
        with torch.no_grad():
            edge = model.act_fun[1](query)[2][:,0,node].numpy()
        axes[node,2].plot(grid.numpy(),edge,color='#a94b2f',lw=1.6)
        axes[node,2].set_xlabel(f'隐藏变量 h{node+1}')
        axes[node,2].set_title(f'h{node+1} → 输出的边函数')
        for p,y in zip(grid.numpy(),edge):
            rows.append(dict(edge=f'L1_I{node}_O0',input_physical=p,input_network=p,output=y))
        for ax in axes[node]:
            ax.set_ylabel('边函数值')
            ax.grid(alpha=.18)
    fig.suptitle(f'剪枝后需要符号化的 {count*3} 条真实边函数',fontsize=16,y=.995)
    fig.text(.5,.015,'线为训练后样条；黑点为已观测输入。E 只有三个取值，能量点之间的曲线尚未得到数据验证。',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.96))
    for ext in ['png','svg']:
        fig.savefig(folder/f'selected_edge_functions.{ext}',dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(folder/'selected_edge_samples.csv',index=False)

    per_energy=[]
    for energy in sorted(frame.E.unique()):
        for split in ['train','validation','all']:
            mask=frame.E.eq(energy).to_numpy()
            if split!='all':
                mask &= frame.split.eq(split).to_numpy()
            per_energy.append(dict(E=energy,split=split,n=int(mask.sum()),
                rmse=float(np.sqrt(np.mean((values[mask]-frame.Yield.to_numpy()[mask])**2)))))
    pd.DataFrame(per_energy).to_csv(folder/'selected_metrics_by_energy.csv',index=False)
    reference_d3=d3_values(frame,frame.Yield.to_numpy())
    selected_d3=d3_values(frame,values)
    parity=[]
    for energy in sorted(frame.E.unique()):
        mask=reference_d3.E.eq(energy).to_numpy()
        ref=reference_d3.loc[mask,'D3'].to_numpy()
        pred=selected_d3.loc[mask,'D3'].to_numpy()
        parity.append(dict(E=energy,d3_rmse=float(np.sqrt(np.mean((pred-ref)**2))),
                           reference_d3_rms=float(np.sqrt(np.mean(ref**2))),
                           prediction_d3_rms=float(np.sqrt(np.mean(pred**2)))))
    pd.DataFrame(parity).to_csv(folder/'selected_charge_structure.csv',index=False)
    graph = dict(width=saved['width'], grids=saved['grids'], target_transform=transform,
                 hidden_nodes_original= json.loads(saved['metadata'].get('original_hidden_ids','[]')),
                 numeric_active_parameters=sum(p.numel() for name,p in model.named_parameters()
                                               if p.requires_grad and not name.startswith('symbolic_fun.')),
                 registered_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 note='Registered count includes disabled symbolic affine parameters. '
                      'Numeric functions are still B-splines, not extracted elementary laws.',
                 affines={name:[v.detach().numpy().tolist() for v in getattr(model,name)]
                          for name in ['node_bias','node_scale','subnode_bias','subnode_scale']})
    (folder/'selected_graph.json').write_text(json.dumps(graph,ensure_ascii=False,indent=2),encoding='utf-8')
    hashes_verified = all(sha256(ROOT/path)==digest for path,digest in manifest['inputs'].items())
    assert hashes_verified
    assert sha256(folder/'source_snapshot/charge_pilot.py') == manifest['source_hash']
    validation=dict(status='passed', prediction_reload_max_error=float(np.max(np.abs(values-recorded))),
                    composition_max_error=float(np.max(np.abs(second[:,0].numpy()-raw))),
                    input_hashes_unchanged=hashes_verified,training_source_snapshot_matches=True,
                    no_explicit_parity_features=True,numeric_active_parameters=graph['numeric_active_parameters'],
                    active_edges=sum(int(torch.count_nonzero(layer.mask)) for layer in model.act_fun),
                    script_sha256=sha256(__file__), per_energy=per_energy, structure=parity)
    (folder/'validation.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(validation,indent=2,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    if Path(args.run_id).name!=args.run_id or any(c in args.run_id for c in '/\\:'):
        raise ValueError('run-id must be one directory name')
    main(ROOT/'pipeline/output/interpretability'/args.run_id)
