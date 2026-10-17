# -*- coding: utf-8 -*-
"""
bkan/src/02_train.py — BKAN 训练（底层 GPKAN + 手写循环）

为什么不用 `GPKANRegressor.fit()`：
  - 需要权重续接（state_dict 存取）与**断点续训**
  - 损失要按"逐点 σ + 可学 δ"改（库的 obs_noise 是标量）

损失（= 论文 arXiv:2607.04148 的 Eq.(2)，**保留 log 项**）：
    total_var = f_var + σ_i² + δ_i²
    loss = gaussian_nll_loss(mu, total_var, y) + kl_weight·KL + sparsity·L1

  ⚠ 必须保留 log 项。若换成裸 χ²（Eq.4）且 δ 可学，∂L/∂δ² 恒为负 → δ→∞（奖励劫持）。
    详见方案文件。

两个正交的"不确定性"开关（都在 config 里）：
  - σ_i²  : 已知实验误差（由 01_preprocess 由第 4/5 列算好，**固定**）
  - δ_i²  : 可学噪声（config `noise.mode` = none / scalar / point）

训练配方沿用官方 examples 的两段式：warm-up(sparsity=0) → pruning(sparsity>0)。
本实现把两段合并为一个**全局轮次循环**，按 `ep < warmup_epochs` 切换阶段参数，
因此断点续训只需记录一个全局轮次。

用法：
    python -u bkan/src/02_train.py --config bkan/configs/gef_isomer.yaml
    python -u bkan/src/02_train.py --config <cfg> --resume        # 断点续训
    python -u bkan/src/02_train.py --config <cfg> --epochs 20     # 冒烟
"""

import os
import sys
import time
import pickle
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _vendor  # noqa: F401
from svgp_kan import gaussian_nll_loss                    # noqa: E402
from data import load_config, get_variant, output_path    # noqa: E402
from model import build_model, build_noise                # noqa: E402


def _l1_sparsity(model):
    """对第一层的核方差做 L1（库的 ARD 稀疏项），与 GPKANRegressor 一致。"""
    return torch.exp(model.layers[0].log_variance).sum()


def _delta_summary(noise):
    """δ 的当前值摘要（仅 scalar 模式可读；point 模式给参数范数）。"""
    if noise.mode == 'none':
        return "δ=off"
    if noise.mode == 'fixed':
        return f"δ²={noise.fixed_delta2:g} (fixed)"
    if noise.mode == 'scalar':
        d = float(torch.exp(noise.log_delta2).detach().cpu())
        return f"δ={np.sqrt(d):.4f} (δ²={d:.4f})"
    return f"δ=point(net|w|={sum(p.norm().item() for p in noise.net.parameters()):.2f})"


def run_training(model, noise, X, y, sigma2, mask, cfg, device,
                 total, warm, start_global=0,
                 ckpt_path=None, ckpt_every=0, ckpt_extra=None, verbose=True):
    """从全局轮次 start_global 训练到 total。阶段由 ep < warm 决定。"""
    tr = cfg['train']
    lr = float(tr.get('lr', 0.02))
    kl_weight = float(tr.get('kl_weight', 0.01))
    batch_size = int(tr.get('batch_size', 256))
    grad_clip = float(tr.get('grad_clip', 1.0))
    log_every = max(1, int(tr.get('log_every', 25)))
    sparsity_weight = float(tr.get('sparsity_weight', 0.05))

    params = list(model.parameters()) + list(noise.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    cur_phase = None
    n = X.shape[0]
    hist = []
    t0 = time.time()

    for ep in range(start_global, total):
        phase = 'warm-up' if ep < warm else 'pruning'
        if phase != cur_phase:
            # 进入新阶段：重建优化器（与官方两段式的写法一致）
            opt = torch.optim.Adam(params, lr=lr)
            cur_phase = phase
        sp = 0.0 if phase == 'warm-up' else sparsity_weight

        model.train()
        noise.train()
        perm = torch.randperm(n)
        ep_loss = ep_nll = ep_kl = 0.0
        nb = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            bx, by = X[idx], y[idx]
            bvar = sigma2[idx].reshape(-1, 1).expand_as(by)     # 逐点已知 σ²
            if mask is not None:
                m = mask[idx].reshape(-1, 1).float()
                keep = m.squeeze(-1) > 0
                if keep.sum() == 0:
                    continue
                bx, by, bvar = bx[keep], by[keep], bvar[keep]

            mu, f_var = model(bx)
            total_var = f_var + bvar + noise(bx)                 # ★ +δ²
            nll = gaussian_nll_loss(mu, total_var, by)
            kl = model.compute_total_kl()
            loss = nll + kl_weight * kl
            if sp > 0:
                loss = loss + sp * _l1_sparsity(model)

            opt.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()

            ep_loss += loss.item(); ep_nll += nll.item(); ep_kl += kl.item(); nb += 1

        rec = {'epoch': ep, 'loss': ep_loss / max(nb, 1),
               'nll': ep_nll / max(nb, 1), 'kl': ep_kl / max(nb, 1),
               'phase': phase}
        hist.append(rec)

        # 周期性落盘：中途被打断不至于全丢（断点续训读的就是这个文件）
        if ckpt_path and ckpt_every > 0 and ((ep + 1) % ckpt_every == 0):
            torch.save({**(ckpt_extra or {}),
                        'model_state': model.state_dict(),
                        'noise_state': noise.state_dict(),
                        'noise_cfg': cfg.get('noise') or {'mode': 'none'},
                        'history': hist, 'global_epoch': ep + 1, 'phase': phase},
                       ckpt_path)

        if verbose and ((ep + 1) % log_every == 0 or ep == total - 1):
            print(f"  [{phase}] ep {ep+1:5d}/{total} | "
                  f"nll {rec['nll']:+.4f} | kl {rec['kl']:8.2f} | "
                  f"loss {rec['loss']:+.4f} | {_delta_summary(noise)}",
                  flush=True)

    print(f"  训练段结束：{start_global} -> {total}，用时 {time.time()-t0:.1f}s", flush=True)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--resume', action='store_true', help="从 bkan_latest_<variant>.pth 续训")
    ap.add_argument('--epochs', type=int, default=None, help="覆盖 train.epochs（冒烟用）")
    ap.add_argument('--warmup-epochs', type=int, default=None, help="覆盖 train.warmup_epochs")
    ap.add_argument('--checkpoint-every', type=int, default=None, help="覆盖 train.checkpoint_every")
    args = ap.parse_args()

    cfg = load_config(args.config)
    variant = get_variant(cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(int(cfg['model'].get('seed', 42)))

    print("=" * 70)
    print(f"BKAN 训练  variant={variant}  device={device}")
    print("=" * 70)

    pkl = output_path(variant, 'data', f'preprocessed_{variant}.pkl')
    with open(pkl, 'rb') as f:
        d = pickle.load(f)
    X = torch.tensor(np.asarray(d['X_train'], dtype=np.float32), device=device)
    y = torch.tensor(np.asarray(d['y_train'], dtype=np.float32), device=device)
    sig = np.asarray(d['sigma_train'], dtype=np.float32)
    msk = np.asarray(d['mask_train']) if d.get('mask_train') is not None else None
    sigma2 = torch.tensor(sig ** 2, device=device)
    mask_t = torch.tensor(msk, device=device) if msk is not None else None

    n_feat = X.shape[1]
    dims = list(cfg['model']['hidden_layers'])          # 完整层宽，首维=输入维，末维=1
    if dims[0] != n_feat:
        raise ValueError(f"model.hidden_layers[0]={dims[0]} 与数据特征维 {n_feat} 不一致")
    if dims[-1] != 1:
        raise ValueError(f"model.hidden_layers[-1]={dims[-1]} 必须为 1")
    print(f"样本 {X.shape[0]}  特征 {n_feat}  网络 {dims}  "
          f"M={cfg['model']['num_inducing']}  kernel={cfg['model']['kernel']}")
    print(f"σ（固定）：中位 {np.median(sig):.4f}  90分位 {np.percentile(sig,90):.4f}")

    model = build_model({'layers_hidden': dims,
                         'num_inducing': cfg['model']['num_inducing'],
                         'kernel': cfg['model']['kernel']}, device)
    noise = build_noise(cfg.get('noise'), n_feat, device)
    print(f"噪声项: {noise}")

    tr = cfg['train']
    warm = int(args.warmup_epochs if args.warmup_epochs is not None else tr.get('warmup_epochs', 0))
    total = int(args.epochs if args.epochs is not None else tr.get('epochs', 2000))
    ckpt_every = int(args.checkpoint_every if args.checkpoint_every is not None
                     else tr.get('checkpoint_every', 0))

    latest_path = output_path(variant, 'models', f'bkan_latest_{variant}.pth') if ckpt_every > 0 else None
    extra = {'config': cfg, 'variant': variant,
             'arch': {'layers_hidden': dims,
                      'num_inducing': int(cfg['model']['num_inducing']),
                      'kernel': cfg['model']['kernel']}}

    start_global = 0
    if args.resume:
        if latest_path and os.path.exists(latest_path):
            ck = torch.load(latest_path, map_location=device, weights_only=False)
            model.load_state_dict(ck['model_state'])
            if ck.get('noise_state') is not None:
                noise.load_state_dict(ck['noise_state'])
            start_global = int(ck.get('global_epoch', 0))
            print(f"[resume] {latest_path} -> 从全局第 {start_global} 轮继续（目标 {total}）")
        else:
            print(f"[resume] 未找到 {latest_path}，从头开始")

    if start_global >= total:
        print(f"[skip] 已完成 {start_global} >= {total} 轮，无需训练")
    else:
        run_training(model, noise, X, y, sigma2, mask_t, cfg, device,
                     total=total, warm=warm, start_global=start_global,
                     ckpt_path=latest_path, ckpt_every=ckpt_every, ckpt_extra=extra)

    mp = output_path(variant, 'models', f'bkan_{variant}.pth')
    torch.save({**extra, 'model_state': model.state_dict(),
                'noise_state': noise.state_dict(),
                'noise_cfg': cfg.get('noise') or {'mode': 'none'},
                'history': [], 'global_epoch': total, 'phase': 'done'}, mp)
    print(f"\n已保存: {mp}")
    print(f"最终 {_delta_summary(noise)}")


if __name__ == '__main__':
    main()
