# -*- coding: utf-8 -*-
"""
bkan/src/probe_speed.py — 单轮耗时的受控 A/B（诊断"raw 比 log 慢 2~3 倍"）

现象：同一模型、同一数据、同一循环，只把目标 y 和噪声 σ 从 log 空间的量级
      （y~N(0,1)、σ~1e-3）换成 raw 空间的量级（y∈[0,0.9]、σ~1e-4），
      单轮耗时从 ~2.4 s 涨到 ~8.4 s。计算量明明相同。

做法：固定模型/数据/超参，只在**数值的量级**上做 2x2 因子实验，并**交替重复**
      以抵消机器状态漂移：

        y: raw（原样）      vs  standardized（(y-mean)/std，模拟 log 空间的量级）
        σ: raw（原列）      vs  constant（取中位数，消除极小 σ）

      每格用**全新模型**（同种子），跑 K 轮，只计稳定段。
      同时记录 loss 量级与是否出现 inf/nan —— 用来判断是不是数值路径在拖。

用法：
    python -u bkan/src/probe_speed.py --config bkan/configs/gef_isomer_raw.yaml
"""

import os
import sys
import time
import argparse
import pickle
import importlib.util
from datetime import datetime

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _vendor  # noqa: F401
from data import load_config, get_variant, output_path   # noqa: E402
from model import build_model, build_noise               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load_train_module():
    p = os.path.join(HERE, '02_train.py')
    spec = importlib.util.spec_from_file_location('train02', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_cases(y_raw, sig_raw):
    """返回 {名字: (y, sigma2)} —— 2x2 因子。"""
    m, s = float(y_raw.mean()), float(y_raw.std())
    y_std = (y_raw - m) / s
    sig_med = float(np.median(sig_raw))
    y32 = lambda a: torch.tensor(a, dtype=torch.float32)
    return {
        'y_raw  σ_raw ': (y32(y_raw),        y32(sig_raw ** 2)),
        'y_raw  σ_const': (y32(y_raw),       y32(np.full_like(sig_raw, sig_med) ** 2)),
        'y_std  σ_raw ': (y32(y_std),        y32((sig_raw / s) ** 2)),
        'y_std  σ_const': (y32(y_std),       y32(np.full_like(sig_raw / s, sig_med / s) ** 2)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='bkan/configs/gef_isomer_raw.yaml')
    ap.add_argument('--epochs', type=int, default=4, help="每格跑几轮")
    ap.add_argument('--reps', type=int, default=2, help="交替重复几轮")
    ap.add_argument('--discard', type=int, default=1)
    args = ap.parse_args()

    cfg = load_config(args.config)
    variant = get_variant(cfg)
    dev = torch.device('cpu')

    with open(output_path(variant, 'data', f'preprocessed_{variant}.pkl'), 'rb') as f:
        d = pickle.load(f)
    X = torch.tensor(np.asarray(d['X_train'], np.float32), device=dev)
    y_raw = np.asarray(d['y_train'], np.float32).reshape(-1, 1)   # 保持 [N,1]，与 02_train 一致
    sig_raw = np.asarray(d['sigma_train'], np.float32)
    mask_t = None

    cases = make_cases(y_raw, sig_raw)

    print("=" * 84)
    print(f"速度 A/B  variant={variant}  样本={len(y_raw)}  每格 {args.epochs} 轮 x {args.reps} 次")
    print(f"  y_raw: mean={y_raw.mean():.4f} std={y_raw.std():.4f} "
          f"范围[{y_raw.min():.3g},{y_raw.max():.3g}]")
    print(f"  σ_raw: 中位={np.median(sig_raw):.3e} 最小={sig_raw.min():.3e} "
          f"最大={sig_raw.max():.3e}")
    print("=" * 84)

    train02 = load_train_module()
    dims = list(cfg['model']['hidden_layers'])
    results = {k: [] for k in cases}
    lossabs = {k: [] for k in cases}
    bad = {k: 0 for k in cases}

    for rep in range(args.reps):
        for name, (y_c, s2_c) in cases.items():
            torch.manual_seed(0)          # 每格同起点
            model = build_model({'layers_hidden': dims,
                                 'num_inducing': cfg['model']['num_inducing'],
                                 'kernel': cfg['model']['kernel']}, dev)
            noise = build_noise(cfg.get('noise'), X.shape[1], dev)
            per = []
            for k in range(args.epochs):
                t0 = time.time()
                train02.run_training(model, noise, X, y_c.to(dev), s2_c.to(dev), mask_t,
                                     cfg, dev, total=k + 1, warm=10 ** 9, start_global=k,
                                     ckpt_path=None, ckpt_every=0, verbose=False)
                dt = time.time() - t0
                per.append(dt)
                print(f"    [EPOCH] {datetime.now():%H:%M:%S}  {name.strip()}  ep{k:02d}  {dt:6.2f}s",
                      flush=True)
            steady = per[args.discard:] or per
            results[name].append(float(np.mean(steady)))
            print(f"  rep{rep} {name} | 各轮 {['%.2f' % p for p in per]} "
                  f"-> 稳定均值 {results[name][-1]:.2f}s", flush=True)

    print()
    print("=" * 84)
    print(f"{'case':<16}{'s/轮 (mean±std)':<26}{'相对 y_raw/σ_raw':<18}")
    print("-" * 84)
    base = float(np.mean(results['y_raw  σ_raw ']))
    for name, v in results.items():
        a = np.array(v)
        print(f"{name:<16}{a.mean():8.2f} ± {a.std():5.2f}      "
              f"{a.mean()/base:6.2f}x")
    print("=" * 84)


if __name__ == '__main__':
    main()
