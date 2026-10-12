# -*- coding: utf-8 -*-
"""
bkan/src/model.py — 模型与噪声项的**共享**构造（供 02_train / 03_plots / 04_uq 复用）

为什么单独一个文件：
  03_plots / 04_uq 必须按 checkpoint 里的 arch / noise 配置**重建**同一个模型。
  若各自复制一份构造逻辑，就会出现"训练用一套、评估用另一套"的静默分歧
  （本项目在 pykan 线上吃过 target_power 静默回退的亏）。

总预测方差（与论文 arXiv:2607.04148 的分解一致）：
    total_var = f_var          +  σ_expt²      +  δ²
                （GP 认知）        （已知误差）     （可学噪声，本文件）
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _vendor  # noqa: F401  （把 bkan/vendor 加入 sys.path）
from svgp_kan import GPKAN  # noqa: E402


def build_model(arch, device):
    """按 arch dict 重建 GPKAN。arch: {layers_hidden, num_inducing, kernel}"""
    return GPKAN(layers_hidden=list(arch['layers_hidden']),
                 num_inducing=int(arch['num_inducing']),
                 kernel_type=arch['kernel']).to(device)


class AuxNoise(nn.Module):
    """
    额外的可学噪声项 δ²，加到总方差里：  total_var = f_var + σ_expt² + δ²

    mode:
      'none'   : 无参数，δ² ≡ 0（基线：分母只有 GP 认知项 + 已知实验误差）
      'scalar' : 一个全局可学标量 log δ²（**字面意义上的"GEF 话语权"旋钮**）
      'point'  : 由输入 X 经小 MLP 预测逐点 log δ²（异方差，Kendall&Gal 风格）

    ⚠ 必须与 **带 log 项的 NLL**（库的 `gaussian_nll_loss`）配合。
      若换成裸 χ²（无 log 项），δ² 对损失的偏导恒为负 → δ²→∞ 发散（奖励劫持）。
      见方案文件与 2026-10-12 的推导。
    """

    def __init__(self, mode='none', n_feat=4, hidden=32, init_delta=0.1, delta2=0.0):
        super().__init__()
        self.mode = mode
        self.n_feat = int(n_feat)
        self.hidden = int(hidden)
        self.init_delta = float(init_delta)
        self.fixed_delta2 = float(delta2)
        init_log_var = float(np.log(max(self.init_delta, 1e-6) ** 2))

        if mode == 'none':
            self.register_parameter('log_delta2', None)
            self.net = None
        elif mode == 'fixed':
            # δ² 固定为超参（不参与优化）。
            # 为什么需要这个模式：δ 可学时，NLL 的 log 项奖励"把总方差压小"，
            # 实测 scalar 模式的 log δ² 一路撞到 clamp 下限 -20（δ²=2e-9），
            # 等于 δ 被彻底关闭。固定成超参才能干净地扫这个旋钮。
            # 用 buffer 而非普通属性，保证 δ² 随 checkpoint 存取（评估端不会静默漂移）。
            self.register_parameter('log_delta2', None)
            self.register_buffer('delta2_const',
                                 torch.tensor([self.fixed_delta2], dtype=torch.float32))
            self.net = None
        elif mode == 'scalar':
            self.log_delta2 = nn.Parameter(torch.tensor(init_log_var, dtype=torch.float32))
            self.net = None
        elif mode == 'point':
            self.log_delta2 = nn.Parameter(torch.tensor(init_log_var, dtype=torch.float32))
            self.net = nn.Sequential(
                nn.Linear(self.n_feat, self.hidden), nn.Tanh(),
                nn.Linear(self.hidden, 1))
            # 初始输出接近 0 -> δ² ≈ init_delta²，避免一上来就主导分母
            with torch.no_grad():
                self.net[-1].weight.mul_(0.1)
                self.net[-1].bias.zero_()
        else:
            raise ValueError(f"noise.mode 只支持 none / fixed / scalar / point，实得 {mode!r}")

    def forward(self, x):
        """返回逐点 δ²（**方差**，shape [N,1]）。"""
        if self.mode == 'none':
            return torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
        if self.mode == 'fixed':
            return self.delta2_const.expand(x.shape[0], 1).to(x.dtype)
        if self.mode == 'scalar':
            v = self.log_delta2.expand(x.shape[0], 1)
        else:  # point
            v = self.net(x) + self.log_delta2
        # clamp 防 exp 溢出（也顺带挡住病态解）
        return torch.exp(torch.clamp(v, -20.0, 20.0))

    def extra_repr(self):
        s = f"mode={self.mode}, n_feat={self.n_feat}, init_delta={self.init_delta}"
        if self.mode == 'fixed':
            s += f", delta2={self.fixed_delta2:g}"
        return s


def build_noise(noise_cfg, n_feat, device):
    """按 config 的 noise 段构造 AuxNoise。"""
    noise_cfg = noise_cfg or {}
    m = AuxNoise(mode=noise_cfg.get('mode', 'none'),
                 n_feat=n_feat,
                 hidden=int(noise_cfg.get('hidden', 32)),
                 init_delta=float(noise_cfg.get('init_delta', 0.1)),
                 delta2=float(noise_cfg.get('delta2', 0.0)))
    return m.to(device)


def restore_noise(ckpt, n_feat, device):
    """从 checkpoint 里重建 AuxNoise 并载入权重（评估阶段用）。"""
    noise = build_noise(ckpt.get('noise_cfg'), n_feat, device)
    st = ckpt.get('noise_state')
    if st:
        noise.load_state_dict(st)
    noise.eval()
    return noise
