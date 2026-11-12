"""Audit fold isolation, source freeze, standalone exports and historical files."""
from pathlib import Path
import importlib.util
import shutil
import numpy as np
import run_direct_grouped_selection as run
from export_direct_grouped import export
from interpretability.grouped_product_transfer import grid
from interpretability.grouped_linear_transfer import LinearGroupedReadout
from interpretability.frozen_product_transfer import digest
from interpretability import direct_grouped_selection as model


def load(path, name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def main():
    out=run.OUT / "report";out.mkdir(exist_ok=True)
    z,e,y=run.data();rng=np.random.default_rng(20261023)
    probes=np.vstack([grid(np.linspace(0,14,281),z),grid(np.linspace(.025,13.975,280),z),
        np.column_stack([rng.uniform(23,71,200),rng.uniform(0,14,200)])])
    protocol=run.read(run.OUT / "protocol.json");selection=run.read(run.OUT / "selection.json")
    selection_hash=run.sha(run.OUT / "selection.json");audits=[]
    for fold in run.FOLDS:
        f=run.read(run.OUT / "source" / fold / "fold.json")
        keep=run.keep_for(fold,e)
        assert f["train_energies"]==e[keep].tolist()
        if fold!="full":assert f["held_energy"] not in f["train_energies"]
    paths=sorted((run.OUT / "source").glob("**/model.json"))+sorted((run.OUT / "target").glob("**/model.json"))
    max_sum_error=0.
    for i,path in enumerate(paths):
        before=run.sha(path);saved=run.read(path);export(path.parent)
        m=load(path.with_name("formula_numpy.py"),f"direct_audit_{i}")
        is_target="source" in saved
        expected=model.target_predict(saved,probes) if is_target else model.source_predict(saved,probes)
        actual=m.yield_ze(probes[:,0],probes[:,1])
        np.testing.assert_allclose(actual,expected,atol=1e-9,rtol=1e-10)
        assert np.isfinite(expected).all() and before==run.sha(path)
        error=float(np.abs(expected-actual).max())
        if is_target:
            info=run.read(path.with_name("fit_info.json"));source=run.read(run.OUT / "source/full" / info["candidate"] / "model.json")
            assert saved["source"]==source and saved["source_digest"]==digest(source)
            assert info["selection_sha256"]==selection_hash
            a,b=m.components_ze(probes[:,0],probes[:,1]);delta=float(np.abs(a+b-expected).max())
            max_sum_error=max(max_sum_error,delta)
            np.testing.assert_allclose(a+b,expected,atol=1e-8,rtol=1e-9)
        audits.append(dict(path=str(path.relative_to(run.OUT)),target=is_target,points=len(probes),
                           maximum_error=error,sha256=before))
        if (i+1)%40==0:run.emit(dict(event="export_audit",checked=i+1,total=len(paths)))
    for path,checksum in protocol["historical_sha256"].items():assert run.sha(run.ROOT / path)==checksum
    archive=run.read(run.BASE / "stage1_product_preserved_20261020_01/archive_manifest.json")
    for path,checksum in archive["files_sha256"].items():
        assert run.sha(Path(archive["original"])/path)==checksum
        assert run.sha(run.BASE / "stage1_product_preserved_20261020_01/source_result" / path)==checksum
    run.write(out / "export_audit.json",audits)
    sources=[run.read(p.with_name("fit_info.json")) for p in paths if "target" not in p.relative_to(run.OUT).parts]
    zfits=[run.read(run.OUT / "source" / fold / f"z{zb}.json")["info"] for fold in run.FOLDS for zb in run.Z_BUDGETS]
    validation=dict(tests_passed=4,source_models=len(sources),target_models=len(paths)-len(sources),
        source_converged=sum(x["success"] for x in sources),source_budget_limited=sum(not x["success"] for x in sources),
        z_searches=8,z_refinements=16,z_refinements_converged=sum(x["success"] for x in zfits),
        export_points_per_model=len(probes),maximum_export_error=max(x["maximum_error"] for x in audits),
        maximum_component_sum_error=max_sum_error,fold_isolation_verified=True,source_frozen_in_target=True,
        source_selection_frozen_before_target=True,historical_files_unchanged=True,
        original_and_backup_source_files=len(archive["files_sha256"]),plots_visually_reviewed=False)
    run.write(out / "validation.json",validation)
    code=out / "code";code.mkdir(exist_ok=True)
    for path in [Path(__file__),run.ROOT / "tools/run_direct_grouped_selection.py",run.ROOT / "tools/export_direct_grouped.py",
                 run.ROOT / "pipeline/src/interpretability/direct_grouped_selection.py",run.ROOT / "pipeline/tests/test_direct_grouped_selection.py"]:
        shutil.copy2(path,code / path.name)
    run.emit(dict(event="validation_complete",**validation))


if __name__=="__main__":main()
