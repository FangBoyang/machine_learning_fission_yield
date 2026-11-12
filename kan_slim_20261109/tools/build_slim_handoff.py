"""Stage or package a minimal current-results handoff without deleting history."""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from verify_bundle import digest

ROOT=Path(__file__).resolve().parents[1]
CURRENT=Path('pipeline/output/interpretability/jendl_z_capacity_20261025_01')
SOURCE=Path('pipeline/output/interpretability/direct_grouped_selection_20261023_01')

def collect():
    selected=set()
    for folder in ['data','pipeline/src','pipeline/configs','pipeline/tests','tools','docs/handoff_20261028']:
        selected.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    selected.update(ROOT/p for p in ['.gitignore','HANDOFF.md','NEXT_AGENT_PROMPT.txt','docs/SLIM_HANDOFF.md',
        'docs/yield_unit_audit_20261019.json','pipeline/requirements-analysis.txt','pipeline/requirements-analysis-lock.txt',
        'output/pdf/kan_progress_20261028.pdf'])
    rec=json.loads((ROOT/CURRENT/'report/recommendation.json').read_text(encoding='utf-8'))
    for v in rec['comparison'].values():
        folder=(ROOT/CURRENT/v['model_path']).parent
        selected.update(folder/n for n in ['model.json','fit_info.json','formula_numpy.py','FORMULA.txt'])
    for name in ['target.csv','protocol.json','completion.json','comparison.csv','positive/comparison.csv',
                 'bounded/comparison.csv','report/recommendation.json','report/comparison.json','report/REPORT.txt','report/validation.json']:
        selected.add(ROOT/CURRENT/name)
    for suffix in ['*.png','*.svg']:selected.update((ROOT/CURRENT/'report').glob(suffix))
    for name in ['source.csv','target.csv','protocol.json','selection.json','source_summary.csv']:
        selected.add(ROOT/SOURCE/name)
    for fold in ['full']+[f'holdout{i}' for i in range(1,8)]:
        folder=ROOT/SOURCE/'source'/fold/'z12_linear_exp_a1'
        selected.update(folder/n for n in ['model.json','fit_info.json','formula_numpy.py','FORMULA.txt'])
    for path in selected:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):raise ValueError(path)
    return sorted(selected)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['stage','pack'])
    parser.add_argument('--name',default='kan_slim_20261109')
    args=parser.parse_args()
    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):raise ValueError(args.name)
    stage=ROOT/'exports'/args.name/'kan'
    if args.action=='stage':
        stage.mkdir(parents=True,exist_ok=False)
        for p in collect():
            target=stage/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        for name in ['START_HERE.md','README.md']:shutil.copy2(ROOT/'docs/SLIM_HANDOFF.md',stage/name)
        policy=dict(packaged_on='2026-11-09',scientific_results_through='2026-10-25',target_models=6,source_models=8,
            exclusions=['Other historical model scans','Intermediate checkpoints','Dense prediction CSVs','Repeated code snapshots','.venv','caches'],
            supported_entrypoint='tools/current_pipeline.py',historical_scripts_may_require_omitted_outputs=True,
            original_workspace_history_deleted=False)
        (stage/'PACKAGE_SCOPE.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(dict(stage=str(stage),files=sum(p.is_file() for p in stage.rglob('*')))))
        return
    if not stage.is_dir():raise FileNotFoundError(stage)
    destination=ROOT/'exports'/f'{args.name}.zip'
    if destination.exists():raise FileExistsError(destination)
    files=sorted(p for p in stage.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'
        and p.name!='BUNDLE_MANIFEST.json')
    entries=[dict(path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in files]
    manifest=dict(schema_version=1,created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        archive_root='kan',file_count=len(entries),uncompressed_bytes=sum(e['bytes'] for e in entries),
        package_kind='current_results_slim',files=entries)
    data=json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8')
    (stage/'BUNDLE_MANIFEST.json').write_bytes(data)
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,e in zip(files,entries):
            if digest(p)!=e['sha256']:raise RuntimeError('Input changed: '+str(p))
            z.write(p,'kan/'+e['path'])
        z.writestr('kan/BUNDLE_MANIFEST.json',data)
    with zipfile.ZipFile(destination) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(entries)+1
        for e in entries:
            if hashlib.sha256(z.read('kan/'+e['path'])).hexdigest()!=e['sha256']:raise RuntimeError(e['path'])
        assert z.read('kan/BUNDLE_MANIFEST.json')==data
    checksum=digest(destination)
    destination.with_suffix('.zip.sha256').write_text(checksum+'  '+destination.name+'\n',encoding='ascii')
    print(json.dumps(dict(archive=str(destination),files=len(entries),bytes=destination.stat().st_size,
        uncompressed_bytes=manifest['uncompressed_bytes'],sha256=checksum,all_files_verified=True),indent=2))

if __name__=='__main__':main()
