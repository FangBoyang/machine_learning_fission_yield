"""Provenance and isolated persistence for post-first-pass source diagnostics."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'pipeline/output/interpretability/direct_grouped_selection_20261023_01'
OUT=ROOT/'pipeline/output/interpretability/direct_grouped_refinement_20261025_01/source_diagnostics'
OUT.mkdir(parents=True,exist_ok=True)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def protocol(name,hypers):
    inputs=[BASE/'source.csv',BASE/'protocol.json']+[BASE/'source'/f/'z12.json' for f in ['full']+[f'holdout{i}' for i in range(1,8)]]
    save(OUT/name/'protocol.json',dict(status='running',phase='post-first-pass source-only exploration',source_labels_only=True,target_labels_read=False,historical_target_results_known=True,hypers=hypers,input_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs}))
    shutil.copy2(BASE/'source.csv',OUT/name/'source.csv')
def case(name,fold,candidate,spec,info,et,held):
    dest=OUT/name/fold/candidate
    save(dest/'model.json',spec);save(dest/'fit_info.json',info)
    save(dest/'fold.json',dict(train_energies=et.tolist(),held_energy=None if held is None else float(held),source_csv_sha256=sha(BASE/'source.csv'),z_dictionary_sha256=sha(BASE/'source'/fold/'z12.json')))
def finish(name,rows,summaries,script):
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT/name/'fold_summary.csv',index=False)
    save(OUT/name/'summary.json',summaries)
    p=OUT/name/'protocol.json';obj=json.loads(p.read_text());obj.update(status='complete',cases=len(rows),summaries=len(summaries));save(p,obj)
    shutil.copy2(script,OUT/name/Path(script).name)
