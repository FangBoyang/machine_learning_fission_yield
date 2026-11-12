"""Portable current-result verification, plotting, and fixed-source target fitting."""
from pathlib import Path
import argparse
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[name]='1'
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'pipeline/output/interpretability/jendl_z_capacity_20261025_01'
SOURCE=ROOT/'pipeline/output/interpretability/direct_grouped_selection_20261023_01'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def load(p):
    spec=importlib.util.spec_from_file_location('standalone',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
def rows(p):
    with Path(p).open(encoding='utf-8',newline='') as f:
        r=list(csv.DictReader(f))
    a=np.array([[float(v[k]) for k in ['Z','E','Yield']] for v in r])
    return a[np.lexsort((a[:,0],a[:,1]))]

def verify(out):
    target=subprocess.run([sys.executable,str(ROOT/'tools/verify_current_handoff.py')],
        check=True,capture_output=True,encoding='utf-8')
    target=json.loads(target.stdout)
    data=rows(SOURCE/'source.csv');energies=np.unique(data[:,1]);residual=[];folds=[]
    for i in range(1,8):
        f=load(SOURCE/f'source/holdout{i}/z12_linear_exp_a1/formula_numpy.py')
        held=data[data[:,1]==energies[i]]
        delta=f.yield_ze(held[:,0],held[:,1])-held[:,2]
        residual.extend(delta.tolist());folds.append(dict(fold=i,energy=float(energies[i]),rmse=float(np.sqrt(np.mean(delta**2)))))
    f=load(SOURCE/'source/full/z12_linear_exp_a1/formula_numpy.py')
    full=float(np.sqrt(np.mean((f.yield_ze(data[:,0],data[:,1])-data[:,2])**2)))
    cv=float(np.sqrt(np.mean(np.square(residual))))
    with (SOURCE/'source_summary.csv').open(encoding='utf-8',newline='') as stream:
        expected=next(r for r in csv.DictReader(stream) if r['candidate']=='z12_linear_exp_a1')
    assert abs(full-float(expected['source_rmse']))<1e-8
    assert abs(cv-float(expected['cv_rmse']))<1e-8
    source=dict(source_rmse=full,cv_rmse=cv,folds=folds,
        scope='Recomputed saved full/fold models; not rerunning dictionary selection or creating independent validation')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'target_verification.json',target);write(out/'source_verification.json',source)
    print(json.dumps(dict(status='passed',target_models=6,source_models=8,source_rmse=full,source_cv=cv,output=str(out))))

def refit(args,out):
    sys.path.insert(0,str(ROOT/'pipeline/src'))
    from interpretability import direct_grouped_refinement as core
    from interpretability.product_symbolic import matrix
    from interpretability.grouped_product_transfer import grid
    from report_direct_grouped_refinement import export
    from verify_bundle import digest
    rec=read(RUN/'report/recommendation.json')['comparison']
    p=RUN/rec[args.case]['model_path'];original=read(p);settings=read(p.with_name('fit_info.json'))
    data_path=(args.target or RUN/'target.csv').resolve();data=rows(data_path)
    if not np.isfinite(data).all():raise ValueError('Nonfinite input')
    z=np.arange(23,72);energies=np.unique(data[:,1])
    if (energies<0).any() or (energies>14).any():raise ValueError('E must lie in [0,14] MeV')
    for en in energies:
        if not np.array_equal(data[data[:,1]==en,0],z):
            raise ValueError('Each energy must contain exactly one row for every integer Z=23..71')
    ze,y=data[:,:2],data[:,2];source=original['source'];banks=[np.asarray(b) for b in original['z_banks']]
    if np.linalg.matrix_rank(core.design(original,ze))!=len(original['weights']):
        raise ValueError('Target design is not full rank; supply enough distinct energy data')
    if args.minimum_yield is not None:
        floor=args.minimum_yield
    else:
        floor=settings.get('minimum_yield_bound',0. if settings.get('positive') else None)
    smooth=settings['smooth'] if args.smooth is None else args.smooth
    if smooth<0:raise ValueError('smooth must be nonnegative')
    totals=settings['anchor_totals'];dense=grid(np.linspace(0,14,29),z)
    fitted,info=core.fit_target(source,banks,ze,y if floor is None else y-floor,dense,
        smooth=smooth,positive=floor is not None,anchor_totals=totals,constraint_steps=24)
    if floor is not None:
        phi=matrix(source['z'],(z-47)/24)
        constant=np.linalg.lstsq(phi@banks[0],np.ones(len(z)),rcond=1e-11)[0]
        if np.max(np.abs(phi@banks[0]@constant-1))>1e-10:raise ValueError('Missing constant direction')
        weights=np.asarray(fitted['weights']);weights[:3*banks[0].shape[1]:3]+=floor*constant
        fitted['weights']=weights.tolist();fitted['training_minimum_yield_bound']=floor
        for key in ['constraint_minimum','continuous_minimum_search']:
            info[key]+=floor
        for step in info['constraint_trace']:step['minimum']+=floor
        info.update(positive=floor==0,minimum_yield_bound=floor)
    pred=core.target_predict(fitted,ze);points,minimum=core.continuous_minima(fitted,z)
    info.update(rmse=float(np.sqrt(np.mean((pred-y)**2))),min_yield=float(minimum.min()))
    assert fitted['source']==source
    if not info['success'] or (floor is not None and minimum.min()<floor-2e-9):
        raise RuntimeError('Fit did not satisfy convergence/bound checks: '+json.dumps(info))
    info['same_data_prediction_max_difference']=float(np.max(np.abs(pred-core.target_predict(original,ze)))) if digest(data_path)==digest(RUN/'target.csv') else None
    out.mkdir(parents=True,exist_ok=False)
    write(out/'model.json',fitted);write(out/'fit_info.json',info)
    shutil.copy2(data_path,out/'target.csv');export(out)
    independent=load(out/'formula_numpy.py');probe=grid(np.linspace(0,14,561),z)
    error=float(np.max(np.abs(independent.yield_ze(probe[:,0],probe[:,1])-core.target_predict(fitted,probe))))
    assert error<1e-8
    write(out/'protocol.json',dict(action='Refit existing target weights with frozen source and Z banks',
        source_model=p.relative_to(ROOT).as_posix(),source_model_sha256=digest(p),target_sha256=digest(data_path),
        smooth=smooth,minimum_yield=floor,anchor_totals=totals,export_max_error=error,
        held_out_target=False,new_scientific_validation=False))
    print(json.dumps(dict(status='refit_passed',case=args.case,rmse=info['rmse'],min_yield=info['min_yield'],
        prediction_difference=info['same_data_prediction_max_difference'],output=str(out))))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','plot','refit'])
    parser.add_argument('--out',type=Path,required=True,help='New output directory; refuses overwrite')
    parser.add_argument('--case',default='working48',choices=['old36','compact42','working48','positive42','full66','bounded66'])
    parser.add_argument('--target',type=Path,help='Restored-scale CSV with Z,E,Yield; complete Z23..71 per energy')
    parser.add_argument('--smooth',type=float)
    parser.add_argument('--minimum-yield',type=float,help='Override the saved floor, e.g. 0 for a nonnegative experiment')
    args=parser.parse_args();out=args.out.resolve()
    if out.exists():raise FileExistsError(out)
    if out.is_relative_to(RUN) or out.is_relative_to(SOURCE):raise ValueError('Write outside retained model folders')
    if args.action=='verify':verify(out)
    elif args.action=='plot':
        from report_jendl_z_capacity import main as plot
        plot(selected_only=True,output=out)
    else:refit(args,out)

if __name__=='__main__':main()
