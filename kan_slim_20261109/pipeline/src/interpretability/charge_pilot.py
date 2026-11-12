"""Small two-input KAN for the mass-summed charge yield.

This is a new regression task, not deletion of the A input of an existing W.
Only the common JENDL support is aggregated. Original nuclear-row train/val
labels cannot be inherited after summation; the pilot uses explicit (Z,E)
holdouts and leaves the original split and checkpoints untouched.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from kan import KAN


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def aggregate_charge(frame, source='JENDL'):
    required = ['source', 'Z', 'A', 'E', 'Yield_ref', 'Yield_post']
    if not set(required) <= set(frame):
        raise ValueError('Missing physical prediction-table columns')
    f = frame.loc[frame.source.eq(source), required].copy()
    if f.empty or f.duplicated(['Z', 'A', 'E']).any():
        raise ValueError(f'{source} must have unique nuclear coordinates')
    if not np.isfinite(f[['Z', 'A', 'E', 'Yield_ref', 'Yield_post']]).all().all():
        raise ValueError('Nonfinite nuclear data')
    if (f[['Yield_ref', 'Yield_post']] < 0).any().any():
        raise ValueError('Negative reference or postprocessed yield')
    supports = [set(zip(g.Z, g.A)) for _, g in f.groupby('E')]
    if not all(s == supports[0] for s in supports):
        raise ValueError('Mass summation requires common observed nuclear support')
    result = f.groupby(['E', 'Z'], as_index=False).agg(
        Yield=('Yield_ref', 'sum'), W1_sum=('Yield_post', 'sum'), n_A=('A', 'size'))
    expected = f.groupby('E').Yield_ref.sum()
    np.testing.assert_allclose(result.groupby('E').Yield.sum(), expected, rtol=1e-13, atol=1e-14)
    return result.sort_values(['E', 'Z']).reset_index(drop=True)


def pilot_split(frame):
    """Hold out interior charge-energy cells; every charge remains in training.

    The energy-dependent shift prevents withholding an entire charge or only
    one parity. This is interpolation between observed charge-energy cells,
    not a test on a new energy or a never-seen charge number.
    """
    z0, z1 = int(frame.Z.min()), int(frame.Z.max())
    validation = np.zeros(len(frame), dtype=bool)
    for index, energy in enumerate(sorted(frame.E.unique())):
        validation |= (frame.E.eq(energy) & frame.Z.between(z0+5, z1-5) &
                       ((frame.Z-z0+2*index) % 5 == 2)).to_numpy()
    if not validation.any() or validation.all():
        raise ValueError('Insufficient domain for the charge pilot split')
    train = ~validation
    if set(frame.loc[train, 'Z']) != set(frame.Z):
        raise ValueError('Each charge must remain represented in training')
    return np.where(validation, 'validation', 'train')


def prepare_arrays(frame, power=.5):
    training = frame.split.eq('train').to_numpy()
    coordinates = frame[['Z', 'E']].to_numpy(dtype=float)
    lower, upper = coordinates[training].min(axis=0), coordinates[training].max(axis=0)
    if np.any(upper <= lower):
        raise ValueError('Degenerate input range')
    y_scale = float(frame.loc[training, 'Yield'].max())
    if y_scale <= 0:
        raise ValueError('No positive training yield')
    x = 2*(coordinates-lower)/(upper-lower)-1
    y = (frame.Yield.to_numpy()/y_scale)**power
    transform = dict(input_features=['Z', 'E'], lower=lower.tolist(), upper=upper.tolist(),
                     yield_scale=y_scale, power=float(power),
                     inverse='yield_scale * max(network_output, 0) ** (1 / power)',
                     normalization='No per-energy renormalization')
    return torch.tensor(x, dtype=torch.float64), torch.tensor(y[:, None], dtype=torch.float64), training, transform


def make_model(hidden, grids, seed=1):
    return KAN(width=[2, int(hidden), 1], grid=list(grids), k=3, seed=seed,
               grid_eps=1., grid_range=[-1., 1.], affine_trainable=True,
               symbolic_enabled=False, auto_save=False, save_act=False).double()


def snapshot(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def clone_model(model):
    fresh = make_model(model.width_in[1], [layer.num for layer in model.act_fun])
    fresh.load_state_dict(snapshot(model), strict=True)
    return fresh


def predict(model, x, transform):
    model.save_act = False
    with torch.no_grad():
        raw = model(x)[:, 0].cpu().numpy()
    physical = transform['yield_scale']*np.clip(raw, 0, None)**(1/transform['power'])
    return physical, raw


def fit_model(model, x, target, training, transform, *, adam_steps=1000,
              lbfgs_steps=50, penalty=0., label='', history=None, monitor='validation'):
    """Select the checkpoint on held-out physical-yield RMSE, never fit it."""
    xt, yt = x[training], target[training]
    if monitor not in ('validation', 'training'):
        raise ValueError('Unknown checkpoint selection monitor')
    selection = ~training if monitor == 'validation' else training
    if not np.any(selection):
        raise ValueError('Checkpoint selection requires a nonempty monitor set')
    xv = x[selection]
    truth_val = transform['yield_scale']*target[selection, 0].numpy()**(1/transform['power'])
    best, best_score, best_step = snapshot(model), float('inf'), -1
    start = time.perf_counter()
    history = [] if history is None else history

    def assess(step, optimizer_name):
        nonlocal best, best_score, best_step
        pred, _ = predict(model, xv, transform)
        score = float(np.sqrt(np.mean((pred-truth_val)**2)))
        with torch.no_grad():
            train_rmse = float(torch.mean((model(xt)-yt)**2).sqrt())
        history.append(dict(stage=label, step=step, optimizer=optimizer_name,
                            train_transformed_rmse=train_rmse, monitor=monitor,
                            monitor_yield_rmse=score,
                            validation_yield_rmse=score if monitor == 'validation' else None,
                            elapsed_seconds=time.perf_counter()-start))
        if np.isfinite(score) and score < best_score:
            best, best_score, best_step = snapshot(model), score, step
        return score

    def objective():
        model.save_act = penalty > 0
        prediction = model(xt)
        loss = torch.mean((prediction-yt)**2)
        if penalty > 0:
            loss = loss+penalty*model.reg('edge_forward_sum', 1., 2., 0., 0.)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite objective in {label}')
        return loss

    parameters = [p for p in model.parameters() if p.requires_grad]
    assess(0, 'initial')
    optimizer = torch.optim.Adam(parameters, lr=.015)
    for step in range(1, adam_steps+1):
        for group in optimizer.param_groups:
            group['lr'] = .002+.013*(1+np.cos(np.pi*step/max(adam_steps, 1)))/2
        optimizer.zero_grad()
        objective().backward()
        torch.nn.utils.clip_grad_norm_(parameters, 10.)
        optimizer.step()
        if step % 20 == 0 or step == adam_steps:
            assess(step, 'Adam')
    # Grids remain fixed in this pilot. In particular, repeated energy values
    # must not collapse an adaptive energy grid.
    model.load_state_dict(best)
    if lbfgs_steps:
        optimizer = torch.optim.LBFGS(parameters, lr=.6, max_iter=15, history_size=25,
                                      line_search_fn='strong_wolfe', tolerance_grad=1e-10,
                                      tolerance_change=1e-12)
        for step in range(1, lbfgs_steps+1):
            def closure():
                optimizer.zero_grad()
                loss = objective()
                loss.backward()
                return loss
            optimizer.step(closure)
            assess(adam_steps+step, 'LBFGS')
    model.load_state_dict(best)
    model.save_act = False
    info = dict(best_monitor_rmse=best_score, monitor=monitor, best_step=best_step,
                elapsed_seconds=time.perf_counter()-start)
    if monitor == 'validation':
        info['best_validation_rmse'] = best_score
    print(json.dumps(dict(stage=label, **info)), flush=True)
    return info


def prune_hidden(model, keep):
    """Physically resize a [2,H,1] KAN without pykan autosave side effects."""
    keep = list(keep)
    if not keep or len(set(keep)) != len(keep) or any(i < 0 or i >= model.width_in[1] for i in keep):
        raise ValueError('Invalid hidden node selection')
    result = make_model(len(keep), [layer.num for layer in model.act_fun])
    for layer, (inputs, outputs) in enumerate([([0, 1], keep), (keep, [0])]):
        result.act_fun[layer] = model.act_fun[layer].get_subset(inputs, outputs)
        result.symbolic_fun[layer] = model.symbolic_fun[layer].get_subset(inputs, outputs)
    with torch.no_grad():
        for name in ['node_bias', 'node_scale', 'subnode_bias', 'subnode_scale']:
            getattr(result, name)[0].copy_(getattr(model, name)[0][keep])
            getattr(result, name)[1].copy_(getattr(model, name)[1])
    return result.double()


def choose_node_to_remove(model, x_train, y_train):
    """Rank node removal by training loss after absorbing its mean in bias."""
    model.save_act = True
    with torch.no_grad():
        model(x_train)
        branch = model.spline_postacts[1][:, 0, :].detach()
        # Both output affines are retained by prune_hidden.
        factor = model.node_scale[1][0]*model.subnode_scale[1][0]
        shifts = (factor*branch.mean(dim=0)).cpu().numpy()
    model.save_act = False
    candidates = []
    for node in range(model.width_in[1]):
        candidate = prune_hidden(model, [i for i in range(model.width_in[1]) if i != node])
        with torch.no_grad():
            candidate.node_bias[1][0].add_(float(shifts[node]))
            loss = float(torch.mean((candidate(x_train)-y_train)**2))
        candidates.append((loss, node, float(shifts[node])))
    return min(candidates)


def d3_values(frame, yields):
    """Alternating third differences of raw yield, not a pairing-energy fit."""
    f = frame[['E', 'Z']].copy()
    f['y'] = yields
    rows = []
    for energy, g in f.groupby('E'):
        lookup = dict(zip(g.Z.astype(int), g.y))
        for z in range(32, 58):
            if all(z+i in lookup for i in range(4)):
                value = (-1)**z*sum(c*lookup[z+i] for i, c in enumerate([1, -3, 3, -1]))/8
                rows.append(dict(E=float(energy), Z_center=z+1.5, D3=float(value)))
    return pd.DataFrame(rows)


def metrics(model, frame, x, transform):
    prediction, raw = predict(model, x, transform)
    reference = frame.Yield.to_numpy()
    answer = dict(hidden=int(model.width_in[1]), edges=int(3*model.width_in[1]),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  negative_network_outputs=int((raw < 0).sum()))
    for split in ['train', 'validation', 'all']:
        mask = np.ones(len(frame), dtype=bool) if split == 'all' else frame.split.eq(split).to_numpy()
        answer[f'{split}_rmse'] = float(np.sqrt(np.mean((prediction[mask]-reference[mask])**2)))
    totals = pd.DataFrame(dict(E=frame.E, pred=prediction, ref=reference)).groupby('E').sum()
    answer['max_total_relative_error'] = float(np.max(np.abs(totals.pred/totals.ref-1)))
    actual_d3 = d3_values(frame, prediction).D3.to_numpy()
    reference_d3 = d3_values(frame, reference).D3.to_numpy()
    answer['d3_rmse'] = float(np.sqrt(np.mean((actual_d3-reference_d3)**2)))
    return answer, prediction


def save_checkpoint(path, model, transform, metadata):
    torch.save(dict(model_state=snapshot(model), width=[2, int(model.width_in[1]), 1],
                    grids=[layer.num for layer in model.act_fun], k=3, transform=transform,
                    metadata=metadata), path)


def load_checkpoint(path):
    data = torch.load(path, map_location='cpu', weights_only=False)
    model = make_model(data['width'][1], data['grids'])
    model.load_state_dict(data['model_state'], strict=True)
    return model, data


def plot_results(folder, frame, predictions, scores, selected, font):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'path', 'font.size': 10})
    energies = sorted(frame.E.unique())
    dense = scores.iloc[0].stage
    labels = ['热中子', '0.5 MeV', '14 MeV']
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.0))
    colors = {'dense': '#7489a0', 'selected': '#1769aa'}
    for i, (energy, label) in enumerate(zip(energies, labels)):
        mask = frame.E.eq(energy).to_numpy()
        part = frame[mask]
        for row in range(2):
            ax = axes[row, i]
            ax.plot(part.Z, part.Yield, '-o', color='#202934', ms=3.5, lw=1., label='JENDL 对 A 求和')
            ax.plot(part.Z, predictions[dense][mask], '--', color=colors['dense'], lw=1.3, label='剪枝前 [2,6,1]')
            ax.plot(part.Z, predictions[selected][mask], '-o', color=colors['selected'], ms=3, lw=1.6,
                    label=f'剪枝后 [2,{int(scores.set_index("stage").loc[selected, "hidden"])},1]')
            v = part.split.eq('validation')
            ax.scatter(part.loc[v, 'Z'], part.loc[v, 'Yield'], s=68, facecolors='none',
                       edgecolors='#d65f2d', linewidths=1.3, zorder=6, label='留出点')
            if row == 0:
                ax.set_title(label)
                ax.set_xlim(23, 71)
            else:
                ax.set_xlim(32, 59)
                ax.set_xticks(np.arange(32, 60, 3))
            ax.set_xlabel('电荷数 Z')
            ax.grid(alpha=.18)
        axes[0, i].set_ylim(bottom=0)
        axes[1, i].set_ylim(bottom=0)
    axes[0, 0].set_ylabel('电荷产额（原数据单位）')
    axes[1, 0].set_ylabel('峰区放大（原数据单位）')
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.5, .94), ncol=4, frameon=False)
    fig.suptitle('二维小型 KAN：电荷产额拟合与结构剪枝', fontsize=17, y=.995)
    fig.text(.5, .015, '只输入 Z、E；无奇偶标签。147 个聚合样本；预测未重新归一化。留出点用于模型选择，不是独立测试集。',
             ha='center', fontsize=9)
    fig.subplots_adjust(top=.84, bottom=.10, hspace=.32, wspace=.23)
    for ext in ['png', 'svg']:
        fig.savefig(folder/f'charge_predictions.{ext}', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.7, 4.2))
    chain = scores[scores.kind.eq('pruning') | scores.kind.eq('dense')]
    for ax, metric, ylabel in zip(axes, ['validation_rmse', 'd3_rmse', 'max_total_relative_error'],
                                  ['留出产额 RMSE', '三阶交替差分 RMSE', '最大总产额相对误差']):
        ax.plot(chain.edges, chain[metric], '-o', color='#1769aa')
        row = scores[scores.stage.eq(selected)].iloc[0]
        ax.scatter([row.edges], [row[metric]], color='#d65f2d', s=65, zorder=5, label='选用模型')
        ax.set_xlabel('保留边数')
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(chain.edges.unique()))
        ax.grid(alpha=.2)
    fig.suptitle('压缩程度与拟合误差', fontsize=16)
    fig.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(folder/f'pruning_tradeoff.{ext}', dpi=180)
    plt.close(fig)


def run(root, folder, *, grids=(24, 12), adam_steps=1000, lbfgs_steps=50, seed=1):
    root, folder = Path(root), Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    source = root/'pipeline/output/interpretability/quant_20261018_01/predictions/w1_ft_235UALL_power__target.csv'
    inputs = {str(source.relative_to(root)): sha256(source),
              'data/235UALL.csv': sha256(root/'data/235UALL.csv')}
    manifest = dict(status='running', purpose='New W-style charge-yield pilot; no parity features',
                    target='JENDL reference yields summed over observed A at each Z,E',
                    inputs=inputs, seed=seed, grids=list(grids), starting_width=[2, 6, 1],
                    direct_pruning_of_original_W=False, source_hash=sha256(__file__),
                    selection='Smallest model with validation RMSE <= 1.15*dense + 0.005*training Ymax, '
                              'all-support D3 RMSE <= 1.25*dense + 0.002*training Ymax, '
                              'max total relative error <= max(0.05, dense+0.01). '
                              'D3 and totals are diagnostics including training points; no independent test claim.')
    def write_manifest():
        (folder/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    write_manifest()
    try:
        snapshot_folder = folder/'source_snapshot'
        snapshot_folder.mkdir()
        for source_file in [Path(__file__), root/'tools/train_w_charge_pilot.py', root/'pipeline/tests/test_charge_pilot.py']:
            shutil.copy2(source_file, snapshot_folder/source_file.name)
        raw = pd.read_csv(source)
        # Saved physical coordinates reuse the verified inverse scalers, while
        # targets must still equal the original reference CSV, not W predictions.
        raw_reference = pd.read_csv(root/'data/235UALL.csv')
        jendl = raw[raw.source.eq('JENDL')].sort_values('row_id')
        np.testing.assert_array_equal(jendl.row_id, np.arange(3096))
        np.testing.assert_allclose(jendl.Yield_ref, raw_reference.iloc[:3096].Yield, rtol=1e-12, atol=1e-20)
        frame = aggregate_charge(raw)
        frame['split'] = pilot_split(frame)
        frame.to_csv(folder/'charge_data.csv', index=False)
        membership = raw[raw.source.eq('JENDL')][['row_id', 'Z', 'A', 'E', 'split']].rename(columns={'split': 'original_nuclear_split'})
        membership = membership.merge(frame[['Z', 'E', 'split']], on=['Z', 'E'], validate='many_to_one')
        membership.to_csv(folder/'aggregation_membership.csv', index=False)
        x, target, training, transform = prepare_arrays(frame)
        manifest.update(nuclear_rows=len(membership), charge_samples=len(frame),
                        training_samples=int(training.sum()), validation_samples=int((~training).sum()),
                        energies=sorted(frame.E.unique().tolist()), Z_range=[int(frame.Z.min()), int(frame.Z.max())],
                        transform=transform,
                        split='Entire (Z,E) aggregates assigned after summation. Interior cells held out with energy-dependent offset; all Z represented in training.')
        write_manifest()
        history, rows, predictions, models = [], [], {}, {}

        def record(model, name, kind, **extra):
            record_, prediction = metrics(model, frame, x, transform)
            record_.update(stage=name, kind=kind, **extra)
            rows.append(record_)
            predictions[name] = prediction
            models[name] = snapshot(model)
            save_checkpoint(folder/f'{name}.pth', model, transform, record_)
            pd.DataFrame(rows).to_csv(folder/'metrics.csv', index=False)
            pd.DataFrame(history).to_csv(folder/'training_history.csv', index=False)
            print(json.dumps(record_), flush=True)
            return record_

        model = make_model(6, grids, seed)
        fit_model(model, x, target, training, transform, adam_steps=adam_steps, lbfgs_steps=lbfgs_steps,
                  label='dense_h6', history=history)
        baseline = record(model, 'dense_h6', 'dense')
        fit_model(model, x, target, training, transform, adam_steps=adam_steps//2,
                  lbfgs_steps=lbfgs_steps//2, penalty=1e-4, label='sparse_h6', history=history)
        record(model, 'sparse_h6', 'sparse')
        original_nodes = list(range(6))
        for remaining in range(5, 0, -1):
            loss, node, shift = choose_node_to_remove(model, x[training], target[training])
            keep = [i for i in range(model.width_in[1]) if i != node]
            original_nodes = [original_nodes[i] for i in keep]
            model = prune_hidden(model, keep)
            with torch.no_grad():
                model.node_bias[1][0].add_(shift)
            before, _ = metrics(model, frame, x, transform)
            fit_model(model, x, target, training, transform, adam_steps=adam_steps//2,
                      lbfgs_steps=lbfgs_steps//2, label=f'pruned_h{remaining}', history=history)
            record(model, f'pruned_h{remaining}', 'pruning',
                   original_hidden_ids=json.dumps(original_nodes),
                   before_finetune_validation_rmse=before['validation_rmse'],
                   training_removal_loss=loss)
        scores = pd.DataFrame(rows)
        limit_val = 1.15*baseline['validation_rmse']+.005*transform['yield_scale']
        limit_d3 = 1.25*baseline['d3_rmse']+.002*transform['yield_scale']
        limit_total = max(.05, baseline['max_total_relative_error']+.01)
        acceptable = scores[(scores.validation_rmse <= limit_val) & (scores.d3_rmse <= limit_d3) &
                            (scores.max_total_relative_error <= limit_total)]
        selected = acceptable.sort_values(['edges', 'validation_rmse']).iloc[0].stage
        selected_model, selected_data = load_checkpoint(folder/f'{selected}.pth')
        selected_prediction, _ = predict(selected_model, x, transform)
        np.testing.assert_allclose(selected_prediction, predictions[selected], atol=1e-12, rtol=1e-12)
        save_checkpoint(folder/'selected_model.pth', selected_model, transform, selected_data['metadata'])
        output = frame.copy()
        for stage, value in predictions.items():
            output[stage] = value
        output.to_csv(folder/'predictions.csv', index=False)
        for stage, value in dict(reference=frame.Yield.to_numpy(), **predictions).items():
            d3 = d3_values(frame, value)
            d3['stage'] = stage
            d3.to_csv(folder/f'd3_{stage}.csv', index=False)
        from matplotlib import font_manager
        fonts = {f.name for f in font_manager.fontManager.ttflist}
        font = next((name for name in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'] if name in fonts), 'DejaVu Sans')
        plot_results(folder, frame, predictions, scores, selected, font)
        assert all(sha256(root/path) == digest for path, digest in inputs.items())
        manifest.update(status='complete', selected=selected, selected_metrics=selected_data['metadata'],
                        baseline_metrics=baseline, selection_limits=dict(validation_rmse=limit_val, d3_rmse=limit_d3,
                        max_total_relative_error=limit_total),
                        checks=['sum conservation', 'unique/common nuclear support', 'aggregate split separation',
                                'checkpoint reload prediction equality', 'source inputs unchanged'], font=font)
        write_manifest()
    except Exception as error:
        manifest.update(status='failed', error=repr(error))
        write_manifest()
        raise
    return manifest
