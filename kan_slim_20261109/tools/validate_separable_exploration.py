"""Verify fold provenance, frozen banks and standalone source/target exports."""
from pathlib import Path
import argparse
import importlib.util
import shutil
import run_separable_exploration as run
import run_compact_source_study as study
from export_separable_formula import export
from interpretability import separable_exploration as model
from interpretability.grouped_product_transfer import grid
from interpretability.frozen_product_transfer import digest
import numpy as np
import pandas as pd


def independent(folder,points):
    export(folder)
    loader=importlib.util.spec_from_file_location("standalone_formula",folder/"formula_numpy.py")
    module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module)
    return module.yield_ze(points[:,0],points[:,1])


def validate(visual):
    if not visual:raise ValueError("Review all eight figures first")
    out=run.OUT;report=out/"report";protocol=study.read(out/"protocol.json")
    assert study.sha(out/"source.csv")==protocol["source_sha256"]
    log=study.ROOT/".cache/separable_final_tests_20261021.log"
    assert "Ran 14 tests" in log.read_text(encoding="utf-8-sig") and "\nOK" in log.read_text(encoding="utf-8-sig")
    archive=study.read(study.BASE/"stage1_product_preserved_20261020_01/archive_manifest.json")
    for path,expected in archive["files_sha256"].items():
        assert study.sha(Path(archive["original"])/path)==expected
        assert study.sha(Path(archive["copied_result"])/path)==expected
    # Check the immediately previous compact report and model artifact bundle too.
    previous=study.BASE/"compact_transfer_summary_20261020_01"
    for path,expected in study.read(previous/"artifacts_sha256.json").items():
        assert study.sha(previous/path)==expected
    source_audit=[];target_audit=[]
    z,e,y=study.load_source(out)
    target=pd.read_csv(out/"target.csv",float_precision="round_trip").sort_values(["E","Z"])
    ze=target[["Z","E"]].to_numpy();truth=target.Yield.to_numpy()
    dense=grid(np.linspace(0,14,281));shifted=grid(np.arange(.025,14,.05))
    points=np.vstack([dense,shifted]);rng=np.random.default_rng(17)
    # Fractional Z checks verify export arithmetic, not physical interpolation claims.
    fractional=np.column_stack([rng.uniform(23,71,100),rng.uniform(0,14,100)])
    points=np.vstack([points,fractional])
    assert len(points)==27589
    for phase in ["shallow","stable","depth"]:
        for fold in run.FOLDS:
            fp=out/"source"/phase/fold;fold_info=study.read(fp/"fold.json")
            bank=protocol["fold_local_bank_provenance"][fold]
            assert study.sha(Path(bank["path"]))==bank["sha256"]
            original=study.read(Path(bank["path"]))
            held=fold_info["held_energy"]
            if held is not None:assert held not in fold_info["train_energies"]
            for path in fp.glob("*/model.json"):
                spec=study.read(path);info=study.read(path.parent/"fit_info.json")
                assert spec["z"]==original["z"]
                check=grid(np.array([held])) if held is not None else points
                expected=model.source_predict(spec,check);actual=independent(path.parent,check)
                np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-7)
                assert np.isfinite(expected).all() and (expected>=0).all()
                if held is not None:
                    saved=study.read(path.parent/"held_prediction.json")
                    np.testing.assert_allclose(expected,saved["prediction"],atol=1e-8,rtol=1e-10)
                source_audit.append(dict(path=str(path.relative_to(out)),points=len(check),
                    error=float(abs(actual-expected).max()),success=info["success"],fold_local_bank=True))
    for batch in ["shallow","depth"]:
        selection_sha=study.sha(out/f"{batch}_selection.json")
        for path in (out/"target"/batch).glob("*/*/*/*/model.json"):
            spec=study.read(path);info=study.read(path.parent/"fit_info.json")
            source=study.read(out/"source"/info["phase"]/"full"/info["source"]/"model.json")
            assert digest(source)==info["source_digest"]==digest(spec["source"])
            assert info["source_selection_sha256"]==selection_sha
            bank=model.make_bank(source,z,e,y,info["mode"])
            np.testing.assert_allclose(bank,spec["z_bank"],atol=1e-9,rtol=1e-10)
            expected=model.target_predict(spec,points);actual=independent(path.parent,points)
            np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-6,err_msg=str(path))
            assert np.isfinite(expected).all() and (expected>=0).all()
            pred=model.target_predict(spec,ze)
            np.testing.assert_allclose(study.rmse(pred,truth),info["rmse"],atol=1e-10)
            target_audit.append(dict(path=str(path.relative_to(out)),points=len(points),
                error=float(abs(actual-expected).max()),success=info["success"],source_frozen=True,
                source_selection_frozen=True,retained_z_derived_from_source=True))
    assert len(source_audit)==152 and len(target_audit)==180
    figures=sorted(p.name for p in report.glob("*.png"));assert len(figures)==8
    validation=dict(status="passed",tests_passed=14,source_models=len(source_audit),
        target_models=len(target_audit),target_points_each=len(points),
        source_success=sum(r["success"] for r in source_audit),
        source_budget_limited=sum(not r["success"] for r in source_audit),
        target_success=sum(r["success"] for r in target_audit),
        source_max_export_error=max(r["error"] for r in source_audit),
        target_max_export_error=max(r["error"] for r in target_audit),
        original_87_files_and_backups_unchanged=True,previous_compact_report_unchanged=True,
        fold_local_source_banks_verified=True,selection_before_target_verified=True,
        visually_reviewed=figures,test_log_sha256=study.sha(log))
    association=study.read(report/"numerical_association_diagnostic.json")
    validation["algebraic_reassociation_max_abs_change"]=max(r["max_abs_different_association"] for r in association)
    validation["reassociation_note"]="Standalone exports preserve the trained arithmetic contract; alternate contraction sensitivity is separately recorded, not silently tolerated."
    study.write(report/"source_export_audit.json",source_audit);study.write(report/"target_export_audit.json",target_audit)
    study.write(report/"validation.json",validation)
    completion=study.read(report/"completion.json")
    completion.update(status="complete",active_jobs=0,validation="validation.json",scientific_goal_confirmed=False)
    study.write(report/"completion.json",completion)
    protocol.update(status="complete",active_jobs=0);study.write(out/"protocol.json",protocol)
    final=report/"code_final";final.mkdir(exist_ok=True)
    files=[Path(__file__),Path(__file__).with_name("run_separable_exploration.py"),
           Path(__file__).with_name("report_separable_exploration.py"),Path(__file__).with_name("export_separable_formula.py"),
           study.ROOT/"pipeline/src/interpretability/separable_exploration.py",
           study.ROOT/"pipeline/tests/test_separable_exploration.py"]
    for path in files:shutil.copy2(path,final/path.name)
    study.write(report/"artifacts_sha256.json",{str(p.relative_to(report)):study.sha(p)
        for p in report.rglob("*") if p.is_file() and p.name!="artifacts_sha256.json"})
    study.emit(validation)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--visual-reviewed",action="store_true")
    validate(parser.parse_args().visual_reviewed)
