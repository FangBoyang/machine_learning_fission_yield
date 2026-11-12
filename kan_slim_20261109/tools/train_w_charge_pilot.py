"""Train and structurally prune the two-input charge-yield KAN pilot."""
from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.path.insert(0, str(ROOT/'pipeline/src'))

import matplotlib
matplotlib.use('Agg')
import torch
from interpretability.charge_pilot import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--grids', type=int, nargs=2, default=[24, 12])
    parser.add_argument('--adam-steps', type=int, default=1000)
    parser.add_argument('--lbfgs-steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or any(x in args.run_id for x in '/\\:'):
        raise ValueError('run-id must be a single folder name')
    if min(args.grids) < 3 or args.adam_steps < 0 or args.lbfgs_steps < 0:
        raise ValueError('Invalid training budget or grid')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    result = run(ROOT, ROOT/'pipeline/output/interpretability'/args.run_id,
                 grids=args.grids, adam_steps=args.adam_steps, lbfgs_steps=args.lbfgs_steps, seed=args.seed)
    print('Selected:', result['selected'], flush=True)
