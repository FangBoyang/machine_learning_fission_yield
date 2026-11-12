"""Final arithmetic, preservation and provenance checks after visual review."""
from pathlib import Path
import argparse
import importlib.util
import json
import shutil
import run_compact_source_study as study
import numpy as np
import pandas as pd
from interpretability.product_symbolic import numpy_predict
from interpretability.grouped_product_transfer import grid

RUN_NAMES=["compact_source_study_20261020_01","compact_joint_study_20261020_01","compact_stable_study_20261020_01"]
OUT=study.BASE/"compact_transfer_summary_20261020_01"

def run(visual):
    if not visual:raise ValueError("Review all seven plots before marking this report complete")
    logs=[study.ROOT/".cache/compact_final_tests_20261020.log",
          study.ROOT/".cache/compact_complexity_tests_20261020.log"]
    for log,count in zip(logs,[6,5]):
        text=log.read_text(encoding="utf-8-sig")
        assert f"Ran {count} tests" in text and "\nOK" in text
    archive=study.read(study.BASE/"stage1_product_preserved_20261020_01/archive_manifest.json")
    for name,checksum in archive["files_sha256"].items():
        assert study.sha(Path(archive["original"])/name)==checksum
        assert study.sha(Path(archive["copied_result"])/name)==checksum
    source_checks=[];fit_success=0;target_checks=[]
    for name in RUN_NAMES:
        folder=study.BASE/name
        protocol=study.read(folder/"protocol.json")
        assert study.sha(folder/"source.csv")==protocol["source_sha256"]
        selection=study.read(folder/"selection.json")
        training=study.read(folder/"training_completion.json")
        assert study.sha(folder/"selection.json")==training["selection_sha256"]
        assert not selection["target_yield_labels_accessed"]
        for path in sorted((folder/"source").glob("*/*/formula.json")):
            spec=study.read(path)
            info=study.read(path.parent/"fit_info.json")
            fold=study.read(path.parent.parent/"fold.json")
            if fold["held_energy"] is not None:
                assert fold["held_energy"] not in fold["train_energies"]
                points=grid(np.array([fold["held_energy"]]))
            else:
                points=grid(np.linspace(0,14,141))
            loader=importlib.util.spec_from_file_location("independent_source",path.parent/"formula_numpy.py")
            module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module)
            expected=numpy_predict(spec,points)
            actual=module.yield_ze(points[:,0],points[:,1])
            np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=1e-10)
            if fold["held_energy"] is not None:
                saved=study.read(path.parent/"held_prediction.json")
                np.testing.assert_allclose(expected,saved["prediction"],atol=1e-8,rtol=1e-10)
            assert np.isfinite(expected).all() and np.min(expected)>=0
            source_checks.append(dict(path=str(path),points=len(points),
                max_abs_export_error=float(abs(actual-expected).max()),fit_stopped=info["success"]))
            fit_success+=info["success"]
        audits=study.read(folder/"transfer_audit.json")
        for audit in audits:
            assert audit["source_frozen"] and audit["finite"] and audit["nonnegative"]
        target_checks.extend(dict(run=name,**a) for a in audits)
        protocol.update(status="complete",summary=str(OUT),active_jobs=0)
        study.write(folder/"protocol.json",protocol)
    assert len(source_checks)==272 and len(target_checks)==96
    figures=sorted(p.name for p in OUT.glob("*.png"));assert len(figures)==7
    validation=dict(status="passed",tests_passed=11,new_tests=6,existing_complexity_tests=5,
        original_and_backup_files_unchanged=87,source_models_checked=len(source_checks),
        source_solver_stopped=fit_success,source_budget_limited=len(source_checks)-fit_success,
        source_max_export_error=max(a["max_abs_export_error"] for a in source_checks),
        target_models_checked=len(target_checks),target_points_each=27489,
        target_max_export_error=max(a["independent_numpy_max_error"] for a in target_checks),
        source_fold_provenance_checked=True,source_selection_frozen_before_target=True,
        test_logs={str(p):study.sha(p) for p in logs},visually_reviewed_figures=figures)
    assert all(a["checked_points"]==27489 for a in target_checks)
    study.write(OUT/"source_export_audit.json",source_checks)
    study.write(OUT/"target_export_audit.json",target_checks)
    study.write(OUT/"validation.json",validation)
    completion=study.read(OUT/"completion.json")
    completion.update(status="complete",validation="validation.json",active_jobs=0,
                      scientific_goal_confirmed=False)
    study.write(OUT/"completion.json",completion)
    final=OUT/"code_final";final.mkdir(exist_ok=True)
    for path in [Path(__file__),study.ROOT/"tools/report_compact_study.py",
        study.ROOT/"tools/run_compact_source_study.py",study.ROOT/"tools/run_compact_joint_study.py",
        study.ROOT/"tools/run_compact_stable_study.py",study.ROOT/"pipeline/src/interpretability/compact_source.py",
        study.ROOT/"pipeline/src/interpretability/compact_joint.py",
        study.ROOT/"pipeline/tests/test_compact_source.py",study.ROOT/"pipeline/tests/test_compact_joint.py"]:
        shutil.copy2(path,final/path.name)
    study.write(OUT/"artifacts_sha256.json",{str(p.relative_to(OUT)):study.sha(p)
        for p in OUT.rglob("*") if p.is_file() and p.name!="artifacts_sha256.json"})
    study.emit(validation)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--visual-reviewed",action="store_true")
    args=parser.parse_args();run(args.visual_reviewed)
