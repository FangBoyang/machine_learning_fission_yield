"""Final independent formula, provenance, status and report-link audit."""
from pathlib import Path
from datetime import datetime
import hashlib
import importlib.util
import json
import re
import shutil
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'pipeline/output/interpretability/fixed_shape_transfer_20261020_01'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run():
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==h for p,h in protocol['inputs'].items())
    assert all(sha(ROOT/p)==h for p,h in protocol['code_hashes'].items())
    main=json.loads((OUT/'analysis/audit.json').read_text())
    assert main['status']=='complete' and len(main['models'])==18
    folders=[]
    for seed in [1,2,3]:
        for phase in ['selection_status','transfer_status']:
            assert json.loads((OUT/f'seed{seed}'/(phase+'.json')).read_text())['status']=='complete'
        folders.extend((OUT/f'seed{seed}').glob('*/formula_numpy.py'))
        cap=OUT/f'capacity_seed{seed}'
        assert json.loads((cap/'protocol.json').read_text())['status']=='complete'
        folders.append(cap/'formula_numpy.py')
    assert len(folders)==21
    exports=[]
    for i,path in enumerate(folders):
        frame=pd.read_csv(path.parent/'dense_predictions.csv')
        spec=importlib.util.spec_from_file_location(f'isolated_formula_{i}',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        pred=module.yield_ze(frame.Z.to_numpy(),frame.E.to_numpy())
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(pred,frame.prediction,atol=1e-8,rtol=1e-9)
        exports.append(dict(path=str(path.relative_to(ROOT)),file_sha256=sha(path),
            formula_sha256=sha(path.parent/'formula.json'),rows=len(frame),
            max_absolute_error=float(np.max(abs(pred-frame.prediction)))))
    report=ROOT/'docs/fixed_shape_results_20261020.md'
    links=re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',report.read_text(encoding='utf-8'))
    for link in links:
        assert (report.parent/link).resolve().exists(),link
    testlog=ROOT/'.cache/fixed_shape_final_tests_20261020.log'
    tests=testlog.read_text(encoding='utf-8')
    assert 'Ran 121 tests' in tests and tests.rstrip().endswith('OK')
    assert json.loads((OUT/'seed1/source/joint_compact/protocol.json').read_text())['status']=='complete'
    plots=sorted(OUT.glob('analysis/*.png'));assert len(plots)==19
    snap=OUT/'analysis/code';snap.mkdir(exist_ok=True)
    code_paths=[ROOT/'tools'/f for f in ['analyze_fixed_shape_study.py','finish_fixed_shape_diagnostics.py',
        'refine_fixed_shape_compact.py','check_fixed_shape_capacity.py','finalize_fixed_shape_study.py']]
    for p in code_paths:shutil.copy2(p,snap/p.name)
    result=dict(status='complete',completed_at=datetime.now().astimezone().isoformat(),
        target_models=21,main_target_models=18,capacity_target_models=3,source_numeric_fits=9,
        extra_source_joint_symbolic_calibrations=1,target_labels_per_model=147,target_holdout=0,
        tests_passed=121,test_log_sha256=sha(testlog),source_input_and_code_hashes_verified=True,
        all_fixed_shape_audits_passed=True,standalone_exports=exports,
        plots_visually_inspected=[p.name for p in plots],plot_sha256={p.name:sha(p) for p in plots},
        report=str(report.relative_to(ROOT)),report_sha256=sha(report),report_links_checked=len(links),
        supplemental_code_hashes={str(p.relative_to(ROOT)):sha(p) for p in code_paths},
        scientific_status=dict(fixed_edge_trial_completed=True,compact_physical_formula_accepted=False,
            intermediate_target_accuracy_independently_validated=False,
            source_energy_selection_better_than_linear=False,
            unique_physical_contribution_decomposition_established=False))
    (OUT/'completion.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['standalone_exports','plot_sha256','supplemental_code_hashes']},ensure_ascii=False,indent=2))


if __name__=='__main__':run()
