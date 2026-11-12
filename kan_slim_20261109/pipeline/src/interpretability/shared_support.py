"""Compare every seed on the intersection valid for all arms in its cohort.

This is a sensitivity analysis alongside per-pair intersections. It records all
excluded units and does not impute missing or clipped log-observable values.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import sha256, write_json
from .quantification import SCOPE, _groups, _score, _support_hash, measurement_units, model_pairs, seed_summary
from .report import markdown_table


def shared_scores(pairs, units_by_model):
    cohorts = {}
    for pair in pairs:
        right = pair['right']
        key = (right['family'], right['arm'], right['jendl_fraction'], pair['comparison'])
        cohorts.setdefault(key, []).append(pair)
    results, support = [], []
    for (family, arm, fraction, comparison), cohort in cohorts.items():
        if len({p['right']['seed'] for p in cohort}) != len(cohort):
            raise ValueError('Cohort has multiple pairs for the same seed')
        members = sorted({m['model_id'] for p in cohort for m in (p['left'], p['right'])})
        if len(members) != 2*len(cohort):
            raise ValueError('Each seed/arm must have its own model in a shared cohort')
        indices = {name:i for i,name in enumerate(members)}
        combined = None
        for i, name in enumerate(members):
            units = units_by_model[name]
            if units.duplicated(SCOPE+['unit_id']).any():
                raise ValueError(f'Duplicate unit in {name}')
            part = units[SCOPE+['unit_id','reference','error','valid']].rename(
                columns={k:f'{k}_{i}' for k in ('reference','error','valid')})
            combined = part if combined is None else combined.merge(part, on=SCOPE+['unit_id'], how='outer', validate='one_to_one')
        identity = dict(family=family, arm=arm, jendl_fraction=fraction, comparison=comparison)
        for meta, part in _groups(combined, SCOPE):
            validity = np.column_stack([part[f'valid_{i}'].eq(True).to_numpy() &
                np.isfinite(part[f'error_{i}']) & np.isfinite(part[f'reference_{i}']) for i in range(len(members))])
            common = part.loc[validity.all(axis=1)]
            reference_anchor = part[[f'reference_{i}' for i in range(len(members))]].replace([np.inf,-np.inf],np.nan).bfill(axis=1).iloc[:,0]
            for i in range(len(members)):
                # Also reject inconsistent references on units whose predictions
                # are invalid; restricting support must not hide a data mismatch.
                finite = np.isfinite(reference_anchor) & np.isfinite(part[f'reference_{i}'])
                if not np.allclose(reference_anchor.loc[finite], part.loc[finite,f'reference_{i}'], rtol=1e-7, atol=1e-12):
                    raise ValueError('Cohort reference values disagree')
            for row, count in zip(part.itertuples(), validity.sum(axis=1)):
                support.append(dict(**identity, **meta, unit_id=row.unit_id, n_models_valid=int(count),
                    n_models_required=len(members), shared_valid=bool(count == len(members))))
            for pair in cohort:
                a, b = indices[pair['left']['model_id']], indices[pair['right']['model_id']]
                left = _score(common[f'error_{a}'], meta['metric']) if len(common) else np.nan
                right = _score(common[f'error_{b}'], meta['metric']) if len(common) else np.nan
                results.append(dict(**identity, **meta, seed=pair['right']['seed'],
                    left_model=pair['left']['model_id'], right_model=pair['right']['model_id'],
                    left_value=left, right_value=right, delta_right_minus_left=right-left,
                    n_units_union=len(part), n_left_valid=int(validity[:,a].sum()), n_right_valid=int(validity[:,b].sum()),
                    n_common=len(common), common_fraction=len(common)/len(part),
                    common_support_hash=_support_hash(common.unit_id),
                    n_models_in_intersection=len(members), n_pairs_in_cohort=len(cohort),
                    support_definition='all seeds and both arms within family/arm/fraction/comparison'))
    return pd.DataFrame(results), pd.DataFrame(support)


def execute(source_run, output):
    source, output = Path(source_run).resolve(), Path(output).resolve()
    original_path = source/'manifest.json'
    original = json.loads(original_path.read_text(encoding='utf-8'))
    if original['status'] != 'complete':
        raise ValueError('Source analysis must be complete')
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        source_run=str(source), inputs={str(original_path):sha256(original_path)},
        source_hashes={str(p):sha256(p) for p in [Path(__file__),Path(__file__).with_name('quantification.py')]})
    write_json(output/'manifest.json', manifest)
    try:
        pairs = model_pairs(original['models'])
        if not pairs:
            raise ValueError('No explicit model pairs found')
        units = {}
        required = sorted({m['model_id'] for pair in pairs for m in [pair['left'], pair['right']]})
        options = dict(original['config'].get('observables', {}), prediction_column='Yield_post')
        table_names = ['charge_yields', 'mass_yields', 'log_d3', 'energy_deltas', 'odd_even']
        for model_id in required:
            path = source/'predictions'/f'{model_id}__target.csv'
            manifest['inputs'][str(path)] = sha256(path)
            frame = pd.read_csv(path)
            tables = {}
            for name in table_names:
                path = source/'metrics'/model_id/'target'/f'{name}.csv'
                manifest['inputs'][str(path)] = sha256(path)
                try:
                    tables[name] = pd.read_csv(path)
                except pd.errors.EmptyDataError:
                    tables[name] = pd.DataFrame()
            units[model_id] = measurement_units(frame, tables, options)
        scores, support = shared_scores(pairs, units)
        summary = seed_summary(scores, paired=True)
        scores.to_csv(output/'shared_paired.csv', index=False)
        summary.to_csv(output/'shared_seed_summary.csv', index=False)
        support.to_csv(output/'support_units.csv.gz', index=False)
        view = summary.loc[summary.source.eq('JENDL') & summary.support_scope.eq('by_split') & summary.split.eq('val')]
        coverage = scores.loc[scores.source.eq('JENDL') & scores.support_scope.eq('by_split') & scores.split.eq('val')]
        coverage = coverage.drop_duplicates(['family','arm','jendl_fraction','comparison','metric'])
        report = ['# 全种子共同支持敏感性分析', '',
            '每个family/arm/fraction/comparison内，将所有seed的两臂同时取有限有效交集，再分别计算每对误差差值；没有填补缺失值。与原逐对交集结果并列使用，不用它替代全覆盖信息。', '',
            markdown_table(view, ['family','metric','n_seeds_valid','mean','bootstrap_seed_mean_low','bootstrap_seed_mean_high','support_identical_across_seeds']), '',
            '## 共同支持覆盖', '',
            markdown_table(coverage, ['family','metric','n_models_in_intersection','n_common','n_units_union','common_fraction']), '',
            '仅分析目标数据Yield_post。负差值表示右臂（transfer或finetuned）误差更小。种子区间不含数据不确定性；过滤后支持域更窄，对失效/裁剪区域没有结论。所有被排除单元及有效模型数见support_units.csv.gz。']
        (output/'report.md').write_text('\n'.join(report), encoding='utf-8')
        for path,digest in manifest['inputs'].items():
            if sha256(path) != digest:
                raise RuntimeError(f'Source changed: {path}')
        manifest.update(status='complete', completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            n_models=len(required), n_pairs=len(pairs), n_scores=len(scores), n_support_units=len(support))
        write_json(output/'manifest.json',manifest)
        print(f'Complete: {output / "report.md"}',flush=True)
        return output
    except Exception as exc:
        manifest.update(status='failed',error=str(exc))
        write_json(output/'manifest.json',manifest)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    execute(args.source_run,args.output)


if __name__=='__main__':
    main()
