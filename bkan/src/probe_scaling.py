# -*- coding: utf-8 -*-
"""
bkan/src/probe_scaling.py — 并行扩展性探针（**不写任何文件**）

用途：测「同时跑 N 个训练」时的聚合吞吐、扩展效率、以及内存余量，用来定"最大并行数"。

做法：
  - 复用**真实**训练循环：importlib 加载 `02_train.py`（数字文件名不能直接 import），
    调 `run_training(..., ckpt_path=None, ckpt_every=0)` → 一张 checkpoint 都不写。
  - 只读现有 `preprocessed_*.pkl`。
  - 输出一行可解析结果，含稳定段吞吐、torch 实际线程数、以及运行期间
    系统可用物理内存的**最小值**（ctypes GlobalMemoryStatusEx，无需第三方库）。

用法：
    OMP_NUM_THREADS=3 python -u bkan/src/probe_scaling.py --epochs 6
"""

import os
import sys
import time
import ctypes
import argparse
import pickle
import importlib.util

import numpy as np
import torch

# 线程上限必须在重活开始前生效（torch 初始化时读 OMP_NUM_THREADS）
_n_omp = os.environ.get('OMP_NUM_THREADS')
if _n_omp:
    torch.set_num_threads(int(_n_omp))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _vendor  # noqa: F401
from data import load_config, get_variant, output_path   # noqa: E402
from model import build_model, build_noise               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem_snapshot():
    """返回 (可用物理内存 MB, 可用提交内存 MB)。"""
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1048576.0, m.ullAvailPageFile / 1048576.0


def load_train_module():
    """importlib 加载 02_train.py（文件名以数字开头，不能直接 import）。"""
    p = os.path.join(HERE, '02_train.py')
    spec = importlib.util.spec_from_file_location('train02', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='bkan/configs/gef_isomer.yaml')
    ap.add_argument('--epochs', type=int, default=6, help="每个进程跑几轮")
    ap.add_argument('--discard', type=int, default=2, help="丢弃前几轮（预热）")
    ap.add_argument('--tag', default='', help="标识（写在输出里方便区分）")
    args = ap.parse_args()

    cfg = load_config(args.config)
    variant = get_variant(cfg)
    dev = torch.device('cpu')

    pkl = output_path(variant, 'data', f'preprocessed_{variant}.pkl')
    with open(pkl, 'rb') as f:
        d = pickle.load(f)

    X = torch.tensor(np.asarray(d['X_train'], np.float32), device=dev)
    y = torch.tensor(np.asarray(d['y_train'], np.float32), device=dev)
    sigma2 = torch.tensor(np.asarray(d['sigma_train'], np.float32) ** 2, device=dev)
    msk = d.get('mask_train')
    mask_t = torch.tensor(np.asarray(msk), device=dev) if msk is not None else None

    dims = list(cfg['model']['hidden_layers'])
    model = build_model({'layers_hidden': dims,
                         'num_inducing': cfg['model']['num_inducing'],
                         'kernel': cfg['model']['kernel']}, dev)
    noise = build_noise(cfg.get('noise'), X.shape[1], dev)
    train02 = load_train_module()

    a0, c0 = mem_snapshot()
    mem_min = [a0]
    per_ep = []
    t_all0 = time.time()
    for k in range(args.epochs):
        t0 = time.time()
        # total=k+1 / start_global=k → 只跑 1 轮；warm 取极大 → 恒定 warm-up 阶段，跨进程可比
        train02.run_training(model, noise, X, y, sigma2, mask_t, cfg, dev,
                             total=k + 1, warm=10 ** 9, start_global=k,
                             ckpt_path=None, ckpt_every=0, verbose=False)
        per_ep.append(time.time() - t0)
        print(f"  EP {k:3d}  {per_ep[-1]:7.2f}s", flush=True)
        a, _ = mem_snapshot()
        mem_min.append(a)
    wall = time.time() - t_all0

    steady = per_ep[args.discard:] or per_ep
    eps_steady = len(steady) / sum(steady)
    eps_all = args.epochs / wall

    print(f"PROBE tag={args.tag} pid={os.getpid()} variant={variant} "
          f"epochs={args.epochs} wall={wall:.1f}s "
          f"eps_steady={eps_steady:.4f} eps_all={eps_all:.4f} "
          f"s_per_ep_steady={1.0/eps_steady:.2f} "
          f"torch_threads={torch.get_num_threads()} omp={_n_omp} "
          f"avail_phys_start_MB={a0:.0f} avail_phys_min_MB={min(mem_min):.0f} "
          f"avail_commit_start_MB={c0:.0f}", flush=True)


if __name__ == '__main__':
    main()
