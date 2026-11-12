"""Config-driven orchestration with immutable run folders and failure manifests."""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import PROJECT_ROOT, load_config
from .audit import (balanced_probe, coverage_report, label_split, read_dataset,
                    reproduce_model, sha256, validate_preprocessing, validate_split,
                    versions, write_json)
from .model_adapter import ModelAdapter
from .report import summarize_predictions, write_report
from .quantification import (measurement_units, score_units, model_pairs, paired_scores,
                             seed_summary, intervention_contrasts)


def model_ids(cfg):
    if cfg.get('ids'):
        ids = list(cfg['ids'])
        if len(ids) != len(set(ids)):
            raise ValueError('Model selection must be unique')
        return ids
    out = []
    for family in cfg.get('families', ['w']):
        if family not in ('v', 'w'):
            raise ValueError(f'Unknown family: {family}')
        for seed in cfg.get('seeds', [1]):
            for stage in cfg.get('stages', ['pretrained','finetuned']):
                if stage not in ('pretrained','finetuned'):
                    raise ValueError(f'Unknown stage: {stage}')
                suffix = ('gef_isomer_delta_np' if family == 'v' else 'gef_isomer') if stage == 'pretrained' else ('ft_235UALL_power_delta_np' if family == 'v' else 'ft_235UALL_power')
                out.append(f'{family}{int(seed)}_{suffix}')
    if len(out) != len(set(out)) or not out:
        raise ValueError('Model selection must be nonempty and unique')
    return out


def attach_predictions(adapter, frame, prediction):
    out = pd.concat([frame.reset_index(drop=True), prediction.reset_index(drop=True)], axis=1)
    for name in ('model_id','family','seed','stage','arm','jendl_fraction'):
        out[name] = getattr(adapter, name)
    own_dataset = 'target' if adapter.stage in ('finetuned','scratch') else 'gef'
    out['model_training_split'] = np.where(out.dataset == own_dataset, out.split, 'external')
    if own_dataset == 'target' and (out.dataset == 'target').any():
        split = adapter.info['split']
        own_rows = out.dataset == 'target'
        out.loc[own_rows, 'model_training_split'] = np.select(
            [out.loc[own_rows, 'row_id'].isin(split['train_indices']),
             out.loc[own_rows, 'row_id'].isin(split['val_indices'])], ['train', 'val'], default='omitted')
        out.loc[own_rows, 'coordinate_in_train'] = out.loc[own_rows, 'group_id'].isin(adapter.training_groups)
    return out


def save_metrics(frame, folder, options):
    from .observables import compute_observables
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tables = compute_observables(frame, options)
    for name, table in tables.items():
        table.to_csv(folder/f'{name}.csv', index=False)
    return tables


def execute(config_path, run_id=None, audit_only=False):
    root = Path(PROJECT_ROOT)
    path = Path(config_path)
    if not path.is_absolute():
        path = root/path
    cfg = load_config(path)
    torch.set_num_threads(int(cfg['run'].get('num_threads', 4)))
    run_id = run_id or dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('run_id must be one directory name')
    output = root/cfg['run']['output_root']/run_id
    output.mkdir(parents=True, exist_ok=False)
    for name in ('audit','predictions','metrics','activations','interventions','figures'):
        (output/name).mkdir()
    manifest = dict(schema_version=1, run_id=run_id, status='running',
                    started_at=dt.datetime.now(dt.timezone.utc).isoformat(), config=cfg,
                    python=sys.version, executable=sys.executable, versions=versions(),
                    models=[], inputs={}, source_hashes={}, audit_only=audit_only)
    for source in (root/'pipeline/src').rglob('*.py'):
        manifest['source_hashes'][str(source.relative_to(root))] = sha256(source)
    manifest['inputs'][str(path.relative_to(root))] = sha256(path)
    write_json(output/'manifest.json', manifest)
    summaries, activations = [], {}
    quantified, units_by_model, intervention_summary = [], {}, []
    quantify = cfg.get('quantification', {}).get('enabled', False)
    try:
        reference = ModelAdapter(root, cfg['data']['reference_variant'], cfg['run']['device'])
        frames, raws = {}, {}
        for dataset in ('target','gef'):
            frame, raw, csv = read_dataset(root, dataset, reference.scalers, cfg['data']['jendl_rows'])
            manifest['inputs'][str(csv.relative_to(root))] = sha256(csv)
            if dataset == 'target':
                train, val = validate_split(reference.pdata, len(frame), cfg['data']['jendl_rows'])
                reference_train, reference_val = train.copy(), val.copy()
            else:
                train, val = np.arange(len(frame)), np.array([], int)
            frame = label_split(frame, train, val)
            frames[dataset], raws[dataset] = frame, raw
            write_json(output/'audit'/f'{dataset}_coverage.json', coverage_report(frame))
            frame.to_csv(output/'audit'/f'{dataset}_rows.csv', index=False)
        probe = balanced_probe(frames['target'], **cfg.get('probe', {}))
        probe.to_csv(output/'audit/probe.csv', index=False)
        del reference
        selected = model_ids(cfg['models'])
        for number, model_id in enumerate(selected, 1):
            print(f'[{number}/{len(selected)}] {model_id}', flush=True)
            adapter = ModelAdapter(root, model_id, cfg['run']['device'], cfg['models'].get('checkpoint', 'best'))
            own = 'target' if adapter.stage in ('finetuned','scratch') else 'gef'
            model_info = adapter.describe()
            model_info['preprocessing_check'] = validate_preprocessing(adapter, frames[own], raws[own])
            if own == 'target':
                tr, va = validate_split(adapter.pdata, len(frames[own]), cfg['data']['jendl_rows'])
                own_labeled = label_split(frames[own], tr, va)
                if not np.array_equal(va, reference_val) or not np.isin(tr, reference_train).all():
                    raise ValueError('Target controls must retain the reference validation and training pool')
                adapter.training_groups = set(frames[own].iloc[tr].group_id)
                model_info['training_split_id'] = own_labeled.split_id.iloc[0]
            for source in (adapter.checkpoint_path, adapter.preprocessed_path):
                manifest['inputs'][str(source.relative_to(root))] = sha256(source)
            model_info['reproduction'] = (reproduce_model(adapter, probe.iloc[:128], cfg['audit'].get('legacy_csv_rows', 512))
                if audit_only or cfg.get('audit', {}).get('reproduce', True) else {'status': 'not_requested'})
            # A reproduction discrepancy is visible in the manifest/report. It is
            # not silently repaired by changing the scaler or the checkpoint.
            if not model_info['reproduction'].get('legacy_csv_within_tolerance', True):
                raise ValueError(f'{model_id}: saved prediction CSV reproduction failed')
            manifest['models'].append(model_info)
            write_json(output/'manifest.json', manifest)
            if audit_only:
                continue
            model_units = []
            for dataset, frame in frames.items():
                pred = adapter.predict(adapter.encode(frame), int(cfg['run'].get('batch_size',512)))
                joined = attach_predictions(adapter, frame, pred)
                joined.to_csv(output/'predictions'/f'{model_id}__{dataset}.csv', index=False)
                summaries.append(summarize_predictions(joined))
                tables = save_metrics(joined, output/'metrics'/model_id/dataset, cfg.get('observables',{}))
                if quantify:
                    units = measurement_units(joined, tables, cfg.get('observables', {}))
                    model_units.append(units)
                    quantified.append(score_units(units, model_info))
                from .observables import compute_observables
                uncut = compute_observables(joined, dict(cfg.get('observables',{}), prediction_column='Yield_physical'))
                uncut['point_metrics'].to_csv(output/'metrics'/model_id/dataset/'point_metrics_unclipped.csv', index=False)
                if quantify:
                    uncut_units = measurement_units(joined, uncut, dict(cfg.get('observables', {}), prediction_column='Yield_physical'))
                    model_units.append(uncut_units)
                    quantified.append(score_units(uncut_units, model_info))
            if quantify:
                units_by_model[model_id] = pd.concat(model_units, ignore_index=True)
            if cfg.get('structure',{}).get('enabled', True):
                from .attribution import analyze_structure
                metadata = attach_predictions(adapter, probe, adapter.predict(adapter.encode(probe)))
                # Structural modules receive row metadata, not stale baseline outputs.
                metadata = metadata.drop(columns=['pred_norm','target_inverse','Yield_physical','Yield_post','clipped','invalid'])
                structural = analyze_structure(adapter, adapter.encode(probe), metadata,
                                               output/'activations'/model_id, cfg.get('structure',{}))
                model_info['structure'] = structural
                activations[model_id] = structural
                if cfg.get('interventions',{}).get('enabled', False):
                    from .interventions import run_interventions
                    # Full target support allows proper yield aggregates after intervention.
                    fullmeta = attach_predictions(adapter, frames['target'], adapter.predict(adapter.encode(frames['target'])))
                    fullmeta = fullmeta.drop(columns=['pred_norm','target_inverse','Yield_physical','Yield_post','clipped','invalid'])
                    changed = run_interventions(adapter, adapter.encode(frames['target']), fullmeta,
                        output/'activations'/model_id/'edges.csv', output/'interventions'/model_id,
                        cfg.get('interventions',{}))
                    model_info['interventions'] = changed['summary']
                    scenario_units = {}
                    for (scenario, dose), part in changed['predictions'].groupby(['scenario','dose'], sort=False):
                        folder = str(scenario).replace(':','_') + f'__dose_{dose:g}'
                        tables = save_metrics(part, output/'interventions'/model_id/'metrics'/folder, cfg.get('observables',{}))
                        if quantify:
                            scenario_units[(scenario, float(dose))] = measurement_units(part, tables, cfg.get('observables', {}))
                    if quantify:
                        effects, contrasts = intervention_contrasts(scenario_units, changed['plan'], model_info)
                        effects.to_csv(output/'interventions'/model_id/'physical_effects.csv', index=False)
                        contrasts.to_csv(output/'interventions'/model_id/'physical_contrasts.csv', index=False)
                        intervention_summary.append(contrasts)
                    del changed, scenario_units
            write_json(output/'manifest.json', manifest)
            del adapter
            gc.collect()
        if not audit_only:
            pairs = model_pairs(manifest['models'])
            if quantified:
                scores = pd.concat(quantified, ignore_index=True)
                paired = paired_scores(pairs, units_by_model)
                scores.to_csv(output/'metrics/physical_scores.csv', index=False)
                seed_summary(scores).to_csv(output/'metrics/physical_seed_summary.csv', index=False)
                paired.to_csv(output/'metrics/physical_paired.csv', index=False)
                seed_summary(paired, paired=True, **cfg.get('quantification', {}).get('bootstrap', {})).to_csv(
                    output/'metrics/physical_paired_seed_summary.csv', index=False)
                if intervention_summary:
                    pd.concat(intervention_summary, ignore_index=True).to_csv(output/'metrics/intervention_physical_contrasts.csv', index=False)
                manifest['quantification'] = dict(metrics=sorted(scores.metric.unique()),
                    model_pairs=[dict(left=p['left']['model_id'], right=p['right']['model_id'], comparison=p['comparison']) for p in pairs],
                    comparison_support='finite intersection of identified physical units',
                    uncertainty='paired seed bootstrap; not data uncertainty')
                del units_by_model
            if activations:
                from .attribution import linear_cka
                similarity, drift = [], []
                for pair in pairs:
                        left, right = pair['left'], pair['right']
                        family, seed = right['family'], right['seed']
                        pair_meta = dict(family=family, seed=seed, left_model=left['model_id'], right_model=right['model_id'], comparison=pair['comparison'])
                        with np.load(output/'activations'/left['model_id']/'activations.npz') as pre, np.load(output/'activations'/right['model_id']/'activations.npz') as post:
                            for key in pre.files:
                                if key.startswith('layer_') and key in post:
                                    similarity.append(dict(**pair_meta, layer=key,
                                        linear_cka=linear_cka(pre[key], post[key]), n_probe=len(probe)))
                                if key.startswith('edge_layer_') and key in post and pre[key].shape == post[key].shape:
                                    delta = np.mean(np.abs(post[key]-pre[key]), axis=0)
                                    for out_idx, in_idx in np.ndindex(delta.shape):
                                        drift.append(dict(**pair_meta,layer=key,out_node=out_idx,
                                                          in_node=in_idx,mean_abs_edge_activation_change=delta[out_idx,in_idx]))
                pd.DataFrame(similarity).to_csv(output/'metrics/paired_cka.csv', index=False)
                pd.DataFrame(drift).to_csv(output/'metrics/paired_edge_activation_change.csv', index=False)
            # Raw GEF reference is kept as a separate table, not conflated with
            # the neural approximation or asserted to cover target coordinates.
            rawgef = frames['gef'].copy()
            rawgef['model_id'], rawgef['family'], rawgef['stage'], rawgef['seed'] = 'GEF_table','GEF','reference',0
            rawgef['Yield_post'] = rawgef['Yield_physical'] = rawgef.Yield_ref
            rawgef['clipped'], rawgef['invalid'] = False, False
            save_metrics(rawgef, output/'metrics/raw_gef', cfg.get('observables',{}))
            if cfg.get('transfer_controls',{}).get('prepare',False):
                from .transfer_study import prepare_controls
                manifest['transfer_controls'] = prepare_controls(root, output/'transfer_controls',
                    families=tuple(cfg['models'].get('families',['w'])),
                    seeds=tuple(cfg['models'].get('seeds',[1])), options={'device': cfg['run']['device']})
        for file, digest in manifest['inputs'].items():
            if sha256(root/file) != digest:
                raise RuntimeError(f'Input changed during analysis: {file}')
        manifest['status'] = 'complete'
        manifest['completed_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
        if summaries:
            write_report(output, manifest, pd.concat(summaries, ignore_index=True))
        else:
            (output/'report.md').write_text(f'# Audit complete\n\n{len(selected)} checkpoints verified. See manifest.json and audit/.\n', encoding='utf-8')
        write_json(output/'manifest.json', manifest)
        print(f'Complete: {output / "report.md"}', flush=True)
        return output
    except Exception as exc:
        manifest.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        write_json(output/'manifest.json', manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='pipeline/configs/interpretability/w_exploratory.yaml')
    parser.add_argument('--run-id')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    execute(args.config, args.run_id, args.audit_only)
