from pathlib import Path
import argparse
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import torch
from interpretability.charge_energy import extract_energy

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--training-run',default='w_charge_transfer_20261018_01')
    p.add_argument('--run-id',required=True);p.add_argument('--hidden',type=int,default=6)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--joint-steps',type=int,default=600)
    args=p.parse_args()
    for name in [args.training_run,args.run_id]:
        if Path(name).name!=name or any(c in name for c in '/\\:'):raise ValueError('Invalid run ID')
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    out=ROOT/'pipeline/output/interpretability'/args.run_id;out.mkdir(parents=True,exist_ok=False)
    stage='dense_h6' if args.hidden==6 else f'pruned_h{args.hidden}'
    for arm in ['gef','scratch']:
        extract_energy(ROOT/'pipeline/output/interpretability'/args.training_run/f'seed{args.seed}'/arm/f'{stage}.pth',
            out/arm,joint_steps=args.joint_steps)
