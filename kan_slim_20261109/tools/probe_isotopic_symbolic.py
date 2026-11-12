"""Conditional isotope-chain pilot: fix Z before fitting log yield versus N.

Predefined Z congruence classes avoid selecting only attractive chains. This
pilot saves all fits/failures; it does not by itself establish an internal KAN
mechanism. Marginal curves can hide conditional alternating components.
"""
from pathlib import Path
import argparse
import datetime as dt
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pipeline/src'))

import numpy as np
import pandas as pd
from interpretability.audit import write_json, sha256
from interpretability.runner import model_ids
from interpretability.observable_symbolic import fit_curve, _plot
from interpretability.report import markdown_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--source-run', default='quant_20261018_01')
    parser.add_argument('--seeds', nargs='+', type=int, default=[1])
    parser.add_argument('--families', nargs='+', choices=['v', 'w'], default=['w'])
    args = parser.parse_args()
    if any(Path(value).name != value or any(c in value for c in '/\\:') for value in (args.run_id, args.source_run)):
        raise ValueError('Run IDs must be single folder names')
    source = ROOT/'pipeline/output/interpretability'/args.source_run
    if json.loads((source/'manifest.json').read_text(encoding='utf-8'))['status'] != 'complete':
        raise ValueError('Source analysis must be complete')
    output = ROOT/'pipeline/output/interpretability'/args.run_id
    output.mkdir(parents=True, exist_ok=False)
    options = dict(split_seed=42, residual_search=False,
        regression=dict(max_degree=5, background_degree=2, gaussian_terms=1,
                        max_condition_number=1e5, max_component_ratio=10., complexity_weight=.001),
        maximum_assessment_nrmse=.15, minimum_background_improvement=.1, period_tolerance=.2)
    manifest = dict(status='running', started_utc=dt.datetime.now(dt.timezone.utc).isoformat(), options=options,
        fixed_coordinate_rule='all observed integer Z congruent to 2 modulo 4; fixed before outcomes',
        inputs={}, results=[], tool_sha256=sha256(__file__),
        source_hashes={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'pipeline/src').rglob('*.py')})
    write_json(output/'manifest.json', manifest)
    rows=[]
    try:
        ids=model_ids(dict(families=args.families, seeds=args.seeds, stages=['pretrained','finetuned']))
        for mi, model in enumerate(ids):
            print(f'[{mi+1}/{len(ids)}] Isotope-chain proxy: {model}', flush=True)
            path=source/'predictions'/f'{model}__target.csv'
            manifest['inputs'][str(path)]=sha256(path)
            frame=pd.read_csv(path)
            frame=frame.loc[frame.source.eq('JENDL')]
            if not np.allclose(frame.Z, np.round(frame.Z), rtol=0, atol=1e-8):
                raise ValueError('Fixed coordinate must be integer')
            for ei, (energy, energy_rows) in enumerate(frame.groupby('E',sort=True)):
                for fixed_z in sorted(z for z in energy_rows.Z.unique() if int(z)%4==2):
                    chain=energy_rows.loc[energy_rows.Z.eq(fixed_z)].copy()
                    finite=np.isfinite(chain.Yield_ref)&np.isfinite(chain.Yield_post)
                    chain.loc[~finite,['Yield_ref','Yield_post']]=np.nan
                    curve=chain.groupby('N',sort=True)[['Yield_ref','Yield_post']].mean().reset_index()
                    sources=[(model,'Yield_post')]+([('JENDL_reference','Yield_ref')] if mi==0 else [])
                    for label,column in sources:
                        identity=dict(model_id=label, family=chain.family.iloc[0] if column=='Yield_post' else 'reference',
                            seed=int(chain.seed.iloc[0]) if column=='Yield_post' else -1,
                            stage=chain.stage.iloc[0] if column=='Yield_post' else 'reference',
                            fixed_Z=int(fixed_z), axis='N', E=float(energy), n_observed=len(curve))
                        folder=output/label/f'Z_{int(fixed_z)}_energy_{ei}'
                        folder.mkdir(parents=True)
                        try:
                            record,details,points=fit_curve(curve.N,curve[column],'N',options)
                        except ValueError as exc:
                            rows.append(dict(**identity,status='fit_failed',error=str(exc)))
                            curve.to_csv(folder/'unfitted_curve.csv',index=False)
                            continue
                        identity.pop('n_observed')
                        rows.append(dict(**identity,status='ok',**record))
                        points.to_csv(folder/'points.csv',index=False)
                        write_json(folder/'formulas.json',details)
                        if record['parity_candidate'] or record['shell_candidate']:
                            _plot(points,details,folder/'decomposition.png',f'{label} | Z={int(fixed_z)} | E={energy:g}')
            manifest['results']=rows
            write_json(output/'manifest.json',manifest)
        for path,digest in manifest['inputs'].items():
            if sha256(path)!=digest:
                raise RuntimeError(f'Input changed: {path}')
        table=pd.DataFrame(rows)
        table.to_csv(output/'chain_summary.csv',index=False)
        candidate=table.loc[table.parity_candidate.eq(True)|table.shell_candidate.eq(True)]
        report=['# 固定Z的同位素链解析试验','',
            '取全部观测Z中Z mod 4=2的链，每个能量分别拟合log Y(N|Z,E)。不合并不同Z；重复坐标仍按来源内均值。链选择只依赖坐标，所有不足支持的链也保存。', '',
            markdown_table(candidate,['model_id','fixed_Z','E','kind','period','assessment_nrmse','background_improvement','parity_projection','parity_candidate','shell_candidate']), '',
            '函数库、留出和保真阈值沿用既定协议，背景含多项式和自由局部函数，频率自由搜索。这里是条件输出代理；v含显式delta_np先验，不能称自主发现。曲线来自原all_rows，留出只检验代理。', '',
            '本pilot尚未把条件代理接入原网络干预；合格候选还需跨种子和条件支持域上的匹配干预，不能直接认定内部机制。完整失败者见chain_summary.csv。']
        (output/'report.md').write_text('\n'.join(report),encoding='utf-8')
        manifest.update(status='complete',completed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        write_json(output/'manifest.json',manifest)
        print(f'Complete: {output / "report.md"}',flush=True)
    except Exception as exc:
        manifest.update(status='failed',error=str(exc),results=rows)
        write_json(output/'manifest.json',manifest)
        raise


if __name__=='__main__':
    main()
