"""Reuse the prior, unchanged symbolic-fidelity protocol on fixed seed-1 ablations."""
from pathlib import Path
import argparse
import json
import shutil
import torch

from extract_w_depth_formulas import extract, ROOT


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-run', default='w_charge_adaptation_20261019_01')
    p.add_argument('--arms', nargs='+', choices=['extended','identity_plain','identity_simple'],
                   default=['extended','identity_plain','identity_simple'])
    p.add_argument('--joint-steps',type=int,default=600)
    args = p.parse_args()
    if Path(args.training_run).name != args.training_run or any(c in args.training_run for c in '/\\:'):
        raise ValueError('Invalid run ID')
    torch.set_num_threads(2)
    src = ROOT/'pipeline/output/interpretability'/args.training_run
    out = src/'symbolic_seed1'
    out.mkdir(exist_ok=True)
    for name in ['tools/extract_w_adaptation_formulas.py','tools/extract_w_depth_formulas.py',
                 'pipeline/src/interpretability/charge_depth.py','pipeline/src/interpretability/charge_formula.py',
                 'pipeline/src/interpretability/symbolic.py']:
        path=ROOT/name
        shutil.copy2(path,out/path.name)
    for arm in args.arms:
        checkpoint = src/f'seed1/{arm}/selected.pth'
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        extract(checkpoint,out/arm,args.joint_steps)
        path=out/arm/'manifest.json'
        info=json.loads(path.read_text())
        info.update(arm=arm,training_run=args.training_run,metric_units='CSV scaled units',
                    note='Fixed seed 1; same grammar, teacher sampling, optimization and acceptance as previous depth trial')
        path.write_text(json.dumps(info,indent=2),encoding='utf-8')
