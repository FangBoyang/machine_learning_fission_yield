from pathlib import Path
import argparse
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
sys.path.insert(0,str(ROOT/'pipeline/src'))
import pandas as pd
import torch
from interpretability.charge_formula import extract

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--training-run',required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--hidden',type=int,default=2)
    p.add_argument('--gaussian-terms',type=int,default=4)
    p.add_argument('--joint-steps',type=int,default=1500)
    p.add_argument('--calibration',choices=['training','continuous'],default='training')
    p.add_argument('--residual-terms',type=int,default=0)
    args=p.parse_args()
    for s in [args.training_run,args.run_id]:
        if Path(s).name!=s or any(c in s for c in '/\\:'):raise ValueError('Invalid run ID')
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    src=ROOT/'pipeline/output/interpretability'/args.training_run
    out=ROOT/'pipeline/output/interpretability'/args.run_id
    out.mkdir(parents=True,exist_ok=False)
    frame=pd.read_csv(src/'target_charge_data.csv')
    for arm in ['scratch','gef']:
        extract(src/f'seed{args.seed}'/arm/f'pruned_h{args.hidden}.pth',frame,out/arm,
                gaussian_terms=args.gaussian_terms,joint_steps=args.joint_steps,calibration=args.calibration,
                residual_terms=args.residual_terms)
