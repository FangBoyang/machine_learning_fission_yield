"""Small, matched edits of already validated native W edge formulas.

Follow-up motivated by large changes from full component deletion. This is an
exploratory dose check, not an independent confirmation after model selection.
"""
from pathlib import Path
import argparse
import copy
import datetime as dt
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))

import numpy as np
import pandas as pd
import torch

from interpretability.audit import write_json, sha256
from interpretability.model_adapter import ModelAdapter
from interpretability.symbolic import evaluate, replace_edges
from interpretability.native_mechanisms import capture, compare_predictions, components, edge_name
from interpretability.native_perturbation import add_edge_terms


def execute(sources, run_id, mode='native_residual'):
    if Path(run_id).name != run_id or any(c in run_id for c in '/\\:'):
        raise ValueError('run-id must be a single name')
    out = ROOT/'pipeline/output/interpretability'/run_id
    out.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    models = []
    for source in sources:
        path = ROOT/'pipeline/output/interpretability'/source
        manifest = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
        if manifest['status'] != 'complete':
            raise ValueError(f'Incomplete source: {source}')
        models.extend((path, model['model_id']) for model in manifest['models'])
    if len({name for _, name in models}) != len(models):
        raise ValueError('Duplicate models')
    manifest = dict(status='running', started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    source_runs=sources, models=[], component_dose=.05, source_hash=sha256(__file__), mode=mode,
                    perturbation_source_hash=sha256(ROOT/'pipeline/src/interpretability/native_perturbation.py'),
                    rationale='Pilot full deletion changed global outputs substantially; use 5% component reduction and equal-native-RMS constant offsets.',
                    evidence_scope='Exploratory small-dose edits of fitted edge components. Native-residual mode retains the original edge residual exactly; symbolic-replacement mode uses the approximate edge baseline. Neither is independent physical confirmation.', inputs={})
    write_json(out/'manifest.json', manifest)
    records, changes, selected_tables = [], [], []
    try:
        for source, name in models:
            model_out = out/name
            model_out.mkdir()
            folder = source/name
            fits = pd.read_csv(folder/'edge_fits.csv')
            qualified = fits[fits.qualified_local_formula & fits.selected_candidate]
            selected_tables.append(pd.read_csv(folder/'selected_edges.csv').assign(model_id=name))
            formulas = json.loads((folder/'formulas.json').read_text(encoding='utf-8'))
            lookup = {edge_name(r['edge']):r for r in formulas}
            frame = pd.read_csv(source/'assessment_support.csv')
            fit_frame = pd.read_csv(source/'edge_selection_support.csv')
            adapter = ModelAdapter(ROOT, name)
            if adapter.family != 'w':
                raise ValueError('W only')
            state = {k:v.detach().clone() for k,v in adapter.model.state_dict().items()}
            x = adapter.encode(frame)
            original = adapter.predict(x)
            acts, _, _ = capture(adapter, fit_frame)
            for file in [folder/'formulas.json', folder/'edge_fits.csv', adapter.checkpoint_path, adapter.preprocessed_path]:
                manifest['inputs'][str(file.relative_to(ROOT))] = sha256(file)
            model_rows = []
            for row in qualified.itertuples():
                edge = tuple(lookup[row.edge_id]['edge'])
                spec = lookup[row.edge_id]['selected']
                if mode=='native_residual':
                    symbolic_base = original
                else:
                    with replace_edges(adapter.model, {edge:spec}):
                        symbolic_base = adapter.predict(x)
                for label, indices in components(spec):
                    removed = copy.deepcopy(spec)
                    for i in indices:
                        removed['coefficients'][i] = 0.
                    z = acts[edge[0]][:,edge[1]]
                    amplitude = float(np.sqrt(np.mean((evaluate(spec,z)-evaluate(removed,z))**2)))
                    if amplitude < 1e-9:
                        continue
                    for kind in ['component_5pct', 'constant_plus', 'constant_minus']:
                        changed = copy.deepcopy(spec)
                        if kind == 'component_5pct':
                            for i in indices:
                                changed['coefficients'][i] *= .95
                        else:
                            changed['coefficients'][0] += (.05 if kind=='constant_plus' else -.05)*amplitude
                        if mode=='native_residual':
                            delta = copy.deepcopy(spec)
                            delta['coefficients'] = [a-b for a,b in zip(changed['coefficients'],spec['coefficients'])]
                            with add_edge_terms(adapter.model,{edge:delta}):
                                prediction = adapter.predict(x)
                        else:
                            with replace_edges(adapter.model, {edge:changed}):
                                prediction = adapter.predict(x)
                        metrics, effects = compare_predictions(frame, symbolic_base, prediction)
                        key = dict(model_id=name, seed=adapter.seed, edge_id=row.edge_id, component=label, kind=kind)
                        records.append(dict(**key, native_perturbation_rms=.05*amplitude, **metrics))
                        model_rows.append(records[-1])
                        changes.append(effects.assign(**key))
            restored = adapter.predict(x)
            error = float(np.max(abs(restored.pred_norm-original.pred_norm)))
            assert error == 0 and all(torch.equal(v, adapter.model.state_dict()[k]) for k,v in state.items())
            pd.DataFrame(model_rows).to_csv(model_out/'component_controls.csv',index=False)
            manifest['models'].append(dict(model_id=name,n_edits=len(model_rows),restored_max_abs=error))
            write_json(out/'manifest.json',manifest)
            print(f'{name}: {len(model_rows)} matched small edits; exact restoration',flush=True)
        pd.DataFrame(records).to_csv(out/'component_controls.csv',index=False)
        pd.concat(changes,ignore_index=True).to_csv(out/'observable_changes.csv',index=False)
        pd.concat(selected_tables,ignore_index=True).to_csv(out/'selected_edges.csv',index=False)
        for file, expected in manifest['inputs'].items():
            assert sha256(ROOT/file)==expected
        manifest.update(status='complete',finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        write_json(out/'manifest.json',manifest)
    except Exception as error:
        manifest.update(status='failed',error=repr(error));write_json(out/'manifest.json',manifest)
        raise
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',nargs='+',required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--mode',choices=['native_residual','symbolic_replacement'],default='native_residual')
    args=parser.parse_args()
    print(execute(args.sources,args.run_id,args.mode))
