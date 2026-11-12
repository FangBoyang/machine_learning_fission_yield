"""Predeclared small fixed-edge comparison, with source-only model selection."""
from pathlib import Path
from argparse import ArgumentParser, Namespace
import copy
import importlib.util
import json
import os
import shutil
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import torch
from interpretability.fixed_shape_edges import (PriorSource, FixedCore, FixedModel,
    features, shape_digest, numpy_predict, export_standalone, save_model, load_model, tensor)
from interpretability.charge_depth import native_samples, folded_affines
from interpretability.symbolic import fit_univariate, fidelity, expression
from interpretability.gef_guided import metrics, diagnostics
from run_modified_edge_study import source_data, train, predict, grid, write_json, sha
from run_elementary_full_data_study import prepare

OUT = ROOT/'pipeline/output/interpretability/fixed_shape_transfer_20261020_01'
SOURCE_ARGS = Namespace(steps=3000, lbfgs=60, refine_steps=0, refine_lbfgs=0)
TARGET_ARGS = Namespace(steps=3000, lbfgs=60, refine_steps=3000, refine_lbfgs=60)
ARMS = {'tanh_none': ('tanh', 'tanh', True),
        'baseline_only': ('modified', 'tanh', True),
        'energy_only': ('tanh', 'modified', True),
        'both': ('modified', 'modified', True),
        'relu_none': ('relu', 'relu', True),
        'tanh_no_parity': ('tanh', 'tanh', False)}


def initialize():
    OUT.mkdir(exist_ok=False)
    target, inputs, provenance = prepare()
    gef = source_data()
    target.to_csv(OUT/'target.csv', index=False)
    gef.to_csv(OUT/'source.csv', index=False)
    inputs['data/GEF_isomer_merged.csv'] = sha(ROOT/'data/GEF_isomer_merged.csv')
    paths = [Path(__file__), ROOT/'pipeline/src/interpretability/fixed_shape_edges.py',
        ROOT/'pipeline/src/interpretability/modified_edges.py',
        ROOT/'pipeline/src/interpretability/elementary_guided.py',
        ROOT/'pipeline/src/interpretability/symbolic.py',
        ROOT/'pipeline/src/interpretability/charge_depth.py', ROOT/'tools/run_modified_edge_study.py',
        ROOT/'tools/run_elementary_full_data_study.py']
    snap = OUT/'code'; snap.mkdir()
    for p in paths:
        shutil.copy2(p, snap/p.name)
    protocol = dict(status='initialized', seeds=[1, 2, 3], target_rows=147, target_holdout=0,
        source_rows=441, source_selection_energies=[4., 10.], source_energy_grids=[1, 3],
        source_selection='minimum mean GEF 4/10 MeV selection RMSE over all 3 seeds; these are reused diagnostic energies, not an independent final test',
        source_refit='selected grid refitted on all 441 GEF labels for each seed',
        inputs=inputs, provenance=provenance, code_hashes={str(p.relative_to(ROOT)): sha(p) for p in paths},
        common_features=['(Z-47)/24', '(E-7)/7', 'cos(pi*Z)'], width_per_core=[3, 4, 2, 1],
        common_prior='period-2 charge feature; no fixed double Gaussian, mirror symmetry, energy cutoff or decay law',
        target_equation='Y=20*softplus(B(Z,14)+D(Z,E)-D(Z,14))',
        fixed_edge='sum_i w_ji * phi_GEF_ji(h_i) + bias_j; no trainable input scaling/translation or internal coefficients',
        relu_domain_shift='first-layer ReLU uses fixed +1 for scaled Z/E, zero for parity; avoids erasing Z<47/E<7; never trained',
        parameters_per_target=58, arms=ARMS,
        baseline_loss='all 147 targets, normalized yield MSE + square-root yield MSE; no GEF replay, parity loss, energy loss, normalization loss or post-normalization',
        symbolic_candidates='polynomial degree <=5, Gaussian including 2 terms, harmonic, harmonic+Gaussian, tanh, Lorentzian; GEF-query selection; parity-input edges reduced exactly on +/-1',
        symbolic_gate='dense physical-domain whole-graph NRMSE <=.05, every energy-slice <=.05, six energy-curves <=.05, D3 relative error <=.10; otherwise exact piecewise edge formula',
        optimizer_source=vars(SOURCE_ARGS), optimizer_target=vars(TARGET_ARGS),
        limitations=['equal trainable counts do not equalize stored frozen information or function complexity',
            'attribution is conditional on anchor14 and pre-softplus coordinates, not unique physical mechanism decomposition',
            'no independent intermediate target yields; seed bands are ranges, not confidence intervals',
            'GEF source initialization is bundled with function transfer',
            'fixed local functions do not mathematically freeze the response of their trained composition'])
    write_json(OUT/'protocol.json', protocol)
    print('INITIALIZED '+str(OUT), flush=True)


def source_selection(seed):
    folder = OUT/f'seed{seed}'; folder.mkdir(exist_ok=False)
    manifest = dict(status='running', phase='source_selection', seed=seed)
    write_json(folder/'selection_status.json', manifest)
    gef = pd.read_csv(OUT/'source.csv')
    held = np.isclose(gef.E, 4., atol=1e-6)|np.isclose(gef.E, 10., atol=1e-6)
    rows = []
    start = time.perf_counter()
    try:
        for eg in [1, 3]:
            dest = folder/f'selection_grid{eg}'
            model = PriorSource(seed, eg)
            info, _ = train(model, gef.loc[~held].reset_index(drop=True), dest,
                SOURCE_ARGS, f's{seed}/selection_grid{eg}', source=True)
            yp = predict(model, gef)
            row = dict(seed=seed, energy_grid=eg, **info,
                **metrics(gef, yp, {'training': ~held, 'selection': held}),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            rows.append(row)
            torch.save(dict(config=model.config, state=model.state_dict()), dest/'selected.pth')
            gef.assign(prediction=yp, selection=held).to_csv(dest/'predictions.csv', index=False)
            write_json(dest/'metrics.json', row)
            print('SOURCE_SELECTION '+json.dumps(row), flush=True)
        pd.DataFrame(rows).to_csv(folder/'source_selection.csv', index=False)
        manifest.update(status='complete', elapsed_seconds=time.perf_counter()-start)
        write_json(folder/'selection_status.json', manifest)
    except Exception as e:
        manifest.update(status='failed', error=repr(e)); write_json(folder/'selection_status.json', manifest); raise


def select():
    rows = []
    for seed in [1, 2, 3]:
        folder = OUT/f'seed{seed}'
        assert json.loads((folder/'selection_status.json').read_text())['status'] == 'complete'
        rows.append(pd.read_csv(folder/'source_selection.csv'))
    frame = pd.concat(rows, ignore_index=True)
    means = frame.groupby('energy_grid').selection_rmse.mean()
    selected = int(means.idxmin())
    frame.to_csv(OUT/'source_selection.csv', index=False)
    gef = pd.read_csv(OUT/'source.csv')
    errors = []
    for _, g in gef.groupby('Z'):
        held = np.isclose(g.E, 4., atol=1e-6)|np.isclose(g.E, 10., atol=1e-6)
        errors.extend(g.loc[held, 'Yield']-np.interp(g.loc[held, 'E'], g.loc[~held, 'E'], g.loc[~held, 'Yield']))
    result = dict(energy_grid=selected, mean_selection_rmse={str(k):float(v) for k,v in means.items()},
                  linear_source_selection_rmse=float(np.sqrt(np.mean(np.square(errors)))))
    write_json(OUT/'source_selection.json', result)
    print('SELECTED '+json.dumps(result), flush=True)


def compact_probe(source, gef, folder):
    folder.mkdir(exist_ok=True)
    dense = grid(np.linspace(0., 14., 141))
    # Sample hidden activation domains over the source's full requested domain.
    records, ranges = native_samples(source.core, features(tensor(dense[['Z','E']].to_numpy())), n=241)
    affines = folded_affines(source.core)
    specs, rows = {}, []
    for r in records:
        y = r['y']*affines[r['layer']]['scale'][r['output']]
        if r['layer'] == 0 and r['input'] == 2:
            # Only +/-1 is observable at integer Z; do not interpret an arbitrary off-lattice continuation.
            c0, c1 = float((y[-1]+y[0])/2), float((y[-1]-y[0])/2)
            s = dict(kind='polynomial', degree=1, parameters=[], coefficients=[c0,c1], center=0., scale=1.,
                     complexity=2, selection=dict(normalized_rmse=0.), domain='integer-Z parity values +/-1 only')
            candidates = [s]
        else:
            choose = np.arange(len(y)) % 3 == 1
            s, candidates = fit_univariate(r['x'][~choose], y[~choose], r['x'][choose], y[choose],
                max_degree=5, max_frequency=80., gaussian_terms=2, harmonic_with_gaussian=True,
                max_condition_number=1e10, max_component_ratio=100.)
        specs[r['key']] = s
        rows.append(dict(key=r['key'], family=s['kind'], constants=s['complexity'],
                         selection_nrmse=s['selection']['normalized_rmse']))
        write_json(folder/(r['key']+'_candidates.json'), candidates)
    formula = dict(format='compact_fixed_edges_v1', width=[3,4,2,1], scale=source.scale,
        features=['(Z-47)/24','(E-7)/7','cos(pi*Z)'],
        layers=[dict(specs=[[specs[f'L{l}_I{i}_O{j}'] for i in range(ni)] for j in range(no)],
                     bias=affines[l]['bias']) for l,(ni,no) in enumerate(zip([3,4,2],[4,2,1]))])
    model = FixedModel('modified','modified',formula=formula)
    a, b = predict(source, dense).reshape(141,49), predict(model, dense).reshape(141,49)
    checks = fidelity(a.ravel(), b.ravel())
    checks['max_energy_slice_nrmse'] = float(np.max(np.sqrt(np.mean((b-a)**2,1))/np.maximum(a.std(1),.01)))
    checks['energy_curve_nrmse'] = [float(np.sqrt(np.mean((b[:,z-23]-a[:,z-23])**2))/max(a[:,z-23].std(),.02*a.max()))
                                  for z in [38,40,46,50,54,56]]
    d3 = lambda y: np.diff(y,n=3,axis=1)
    checks['d3_relative_error'] = float(np.sqrt(np.mean((d3(b)-d3(a))**2))/max(np.sqrt(np.mean(d3(a)**2)),.01))
    checks['accepted'] = bool(np.isfinite(b).all() and max(checks['normalized_rmse'], checks['max_energy_slice_nrmse'],
        *checks['energy_curve_nrmse']) <= .05 and checks['d3_relative_error'] <= .1)
    checks['meaning'] = 'GEF source-function approximation check, not target validation or proof of physical laws'
    write_json(folder/'formula.json',formula); write_json(folder/'fidelity.json',checks)
    write_json(folder/'native_ranges.json',ranges)
    pd.DataFrame(rows).to_csv(folder/'edge_summary.csv',index=False)
    (folder/'expressions.txt').write_text('\n\n'.join(k+' = '+str(expression(v)) for k,v in specs.items()),encoding='utf-8')
    dense.assign(source=a.ravel(),compact=b.ravel()).to_csv(folder/'predictions.csv',index=False)
    print('COMPACT '+json.dumps(checks),flush=True)
    return formula, checks


def transfer(seed):
    folder = OUT/f'seed{seed}'
    protocol = json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    chosen = json.loads((OUT/'source_selection.json').read_text())
    target, gef = pd.read_csv(OUT/'target.csv'), pd.read_csv(OUT/'source.csv')
    assert len(target)==147 and len(gef)==441
    info = dict(status='running',seed=seed,completed=[],source_grid=chosen['energy_grid'])
    status = lambda:write_json(folder/'transfer_status.json',info)
    status();start=time.perf_counter()
    try:
        source = PriorSource(seed, chosen['energy_grid'])
        checkpoint=folder/'source/selected.pth'
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert saved['config']==source.config
            source.load_state_dict(saved['state'],strict=True)
            row=json.loads((folder/'source/metrics.json').read_text())
            np.testing.assert_allclose(row['fit_rmse'],np.sqrt(np.mean((predict(source,gef)-gef.Yield)**2)),rtol=1e-10)
            info['resumed_source_checkpoint']=True
        else:
            selected, _ = train(source, gef, folder/'source', SOURCE_ARGS, f's{seed}/full_source', source=True)
            torch.save(dict(config=source.config,state=source.state_dict()),checkpoint)
            row = dict(**selected,**metrics(gef,predict(source,gef),{'fit':np.ones(441,bool)}),
                trainable_parameters=sum(p.numel() for p in source.parameters() if p.requires_grad))
            write_json(folder/'source/metrics.json',row)
        exact = source.export_edges();write_json(folder/'source/exact_edges.json',exact)
        dense=grid(np.linspace(0,14,141));source_values=predict(source,dense)
        dense.assign(prediction=source_values).to_csv(folder/'source/dense_predictions.csv',index=False)
        source_model=FixedModel('modified','modified',seed,exact)
        exact_error=float(np.max(abs(predict(source_model,dense)-source_values)))
        assert exact_error<1e-8
        compact,check=compact_probe(source,gef,folder/'source/compact')
        formula=compact if check['accepted'] else exact
        write_json(folder/'source/selected_edges.json',formula)
        info.update(source_fit=row,exact_conversion_error=exact_error,compact=check,selected_formula=formula['format']);status()
        scores=[]; audits=[]
        for arm,(bk,ek,parity) in ARMS.items():
            m=FixedModel(bk,ek,seed,formula,parity=parity)
            assert sum(p.numel() for p in m.parameters())==58
            assert all(n.endswith(('.a','.bias')) for n,p in m.named_parameters())
            before=shape_digest(m)
            initial=float(np.sqrt(np.mean((predict(m,target)-target.Yield)**2)))
            selected,baseline=train(m,target,folder/arm,TARGET_ARGS,f's{seed}/{arm}')
            assert shape_digest(m)==before
            yp=predict(m,target);q=dense.assign(prediction=predict(m,dense))
            totals=q.groupby('E').prediction.sum()
            row=dict(seed=seed,arm=arm,**selected,**metrics(target,yp,{'fit':np.ones(147,bool)}),
                trainable_parameters=58,initial_rmse=initial,baseline_rmse=baseline['fit_rmse'],
                frozen_shape_digest=before,total_min=float(totals.min()),total_max=float(totals.max()),
                total_rms_deviation_200=float(np.sqrt(np.mean((totals-200)**2))))
            target.assign(prediction=yp).to_csv(folder/arm/'target_predictions.csv',index=False)
            q.to_csv(folder/arm/'dense_predictions.csv',index=False)
            slices=grid(np.arange(0,15,2));slices['prediction']=predict(m,slices)
            slices.to_csv(folder/arm/'energy_slices.csv',index=False)
            pd.DataFrame(diagnostics(target,yp)).to_csv(folder/arm/'diagnostics.csv',index=False)
            save_model(folder/arm/'selected.pth',m,row);export_standalone(folder/arm,m.export())
            loaded,_=load_model(folder/arm/'selected.pth')
            np.testing.assert_array_equal(predict(loaded,dense),q.prediction)
            independent=numpy_predict(m.export(),q.Z,q.E)
            np.testing.assert_allclose(independent,q.prediction,atol=1e-8,rtol=1e-9)
            # Execute the exported standalone file, with no repository imports.
            spec=importlib.util.spec_from_file_location(f'formula_s{seed}_{arm}',folder/arm/'formula_numpy.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            np.testing.assert_allclose(module.yield_ze(q.Z,q.E),q.prediction,atol=1e-8,rtol=1e-9)
            audits.append(dict(arm=arm,shape_unchanged=True,reload_exact=True,
                numpy_max_error=float(np.max(abs(independent-q.prediction))),all_147_labels=True))
            scores.append(row);write_json(folder/arm/'metrics.json',row)
            info['completed'].append(arm);status()
            print('FIXED_TARGET '+json.dumps(row),flush=True)
        assert all(sha(ROOT/p)==v for p,v in protocol['inputs'].items())
        assert all(sha(ROOT/p)==v for p,v in protocol['code_hashes'].items())
        pd.DataFrame(scores).to_csv(folder/'metrics.csv',index=False)
        write_json(folder/'audit.json',dict(status='complete',models=audits,input_and_code_hashes_unchanged=True))
        info.update(status='complete',elapsed_seconds=time.perf_counter()-start);status()
        print('COMPLETE '+str(folder),flush=True)
    except Exception as e:
        info.update(status='failed',error=repr(e));status();raise


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['init','source','select','transfer'],required=True)
    p.add_argument('--seed',type=int,choices=[1,2,3])
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if a.phase=='init':initialize()
    elif a.phase=='select':select()
    elif a.phase=='source':source_selection(a.seed)
    else:transfer(a.seed)
