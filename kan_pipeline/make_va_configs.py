#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 va 族配置：v1（power p=0.35, delta_np）只缩短 GEF warmup 预算的消融。

设计（与用户 2026-10-17 商定）
--------------------------------
动机：v1_ft 的 finetune 全部 best@epoch 26-30 后 val_loss 单调上升 —— GEF warmup
      已经把模型放在 val 最优附近，finetune 一上手就朝过拟合走，早停是唯一防线。
      假说：warmup 跑满 1460 轮会把「有偏的理论数据」记得太牢。

变量（唯一）：train.epochs on GEF warmup: 2000 -> 200。其余逐字继承 v1 / v1_ft。
      - patience 400 > epochs 200 是**刻意**的：早停永不触发，训练必然跑满 200 轮预算
        （对比 v1 的 best@1073 早停）。想扫 patience 时改这里即可。
      - scheduler (CosineHoldAtMin, T_max=400) 不动：ep200 时 lr 仍 ~3.6e-2，
        即「热 lr 快照」而非「欠拟合但收敛」。这是与 v1 保持严格单变量的代价。

命名：va{N}_..._ep200_delta_np —— a = 字母表首位（新家族），epochs 进名字。
      finetune 的 1000/200 不进名字（它是配套设置，ep200 才是本家族标识）。

幂等：已存在且内容一致则跳过。
"""
import os
import sys

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')
sys.path.insert(0, os.path.join(PIPE, 'src'))

WARM_TMPL = """\
# {name} — va 族 warmup（第 {i}/10 个 seed）
#
# 继承链：v1_gef_isomer_delta_np -> n -> p3 -> j_power（power p=0.35, [16,16]/grid15/k3）
# 唯一改动：train.epochs 2000 -> 200（只缩短 GEF 预训练预算）
# 其余逐字继承 v1：data=GEF_isomer_merged/full_train, target.power=0.35,
#                   lr=0.05, CosineHoldAtMin(T_max=400, eta_min=1e-5), monitor=train_loss
inherit: v1_gef_isomer_delta_np.yaml
experiment:
  name: {name}
  description: "va{i}: v1(p=0.35,delta_np)仅把GEF warmup epochs 2000->200；patience 400>200 故永不早停，跑满预算；seed={seed}。"
model:
  seed: {seed}
train:
  epochs: 200
"""

FT_TMPL = """\
# {name} — va 族 235UALL finetune（第 {i}/10 个 seed）
#
# 继承链：v1_ft_235UALL_power_delta_np -> j_power_delta_np -> base
# 改动三处：
#   1. init_from / reuse_scalers_from -> va{i} 的 warmup（ep200 版）
#   2. train.epochs 1000（v1_ft 继承 base 的 2000，此处显式下调）
#   3. train.early_stopping.patience 200（v1_ft 是 100）
# 未改动：data=235UALL/held_out(val_from_first_n=3096, ratio=0.2, seed=42),
#         target.power=0.35, [16,16]/grid15/k3, lr=0.001, monitor=val_loss
# 说明：warmup 欠拟合给 finetune 留出下降空间，patience=200 是配套放宽；
#       训练是否真的跑满 200 轮以上由 val_loss 曲线形状决定（V 型才说明前提成立）。
inherit: v1_ft_235UALL_power_delta_np.yaml
experiment:
  name: {name}
  description: "va{i}_ft: 235UALL finetune，init_from=va{i}(ep200 warmup)；epochs<=1000, patience=200, val_loss早停, lr=0.001, seed={seed}。"
model:
  seed: {seed}
finetune:
  init_from: va{i}_gef_isomer_ep200_delta_np
  reuse_scalers_from: va{i}_gef_isomer_ep200_delta_np
train:
  epochs: 1000
  early_stopping:
    patience: 200
"""

ENS_TMPL = """\
# {name} — va 族集成（由 05_ensemble.py 消费）
#
# 性质：本配置不参与训练（无 01/02 阶段），成员列表指向已训练好的 finetune 变体。
# 成员：10 个 va{{1..10}}_ft_235UALL_ep200_delta_np（各自 init_from 对应 ep200 warmup）。
# 目的：与 v_ens_seed_p3（6 成员、warmup 2000 轮）对比 —— 短 warmup 预算对
#       ① 集成精度 ② 高产额区表现 ③ 成员间 σ 的 UQ 校准 的影响。
# 注意：成员数 10 vs v_ens 的 6，集成指标不可直接比；干净判据是配对单成员
#       （v1 vs va1、v2 vs va2 ... 同 seed、只差 warmup 轮数）。
inherit: base.yaml
experiment:
  name: {name}
  description: "10 个同构 va*_ft（p=0.35, delta_np, warmup 仅 200 轮）的多种子集成：短 warmup 预算 vs v_ens(2000轮) 的精度与 UQ 对比。"

ensemble:
  members:
{members}
  drop_members: []
  eval_set: val
"""


def write_if_changed(path, content):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            if f.read() == content:
                return 'skip'
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    return 'write'


def main():
    n_written = n_skipped = 0
    for i in range(1, 11):
        # ---- warmup ----
        name = f'va{i}_gef_isomer_ep200_delta_np'
        r = write_if_changed(os.path.join(CFG, name + '.yaml'),
                             WARM_TMPL.format(name=name, i=i, seed=i))
        n_written += r == 'write'
        n_skipped += r == 'skip'

        # ---- finetune ----
        fname = f'va{i}_ft_235UALL_ep200_delta_np'
        r = write_if_changed(os.path.join(CFG, fname + '.yaml'),
                             FT_TMPL.format(name=fname, i=i, seed=i))
        n_written += r == 'write'
        n_skipped += r == 'skip'

    # ---- ensemble ----
    ename = 'va_ens_seed_ep200_delta_np'
    members = '\n'.join(
        f'    - va{i}_ft_235UALL_ep200_delta_np' for i in range(1, 11))
    r = write_if_changed(os.path.join(CFG, ename + '.yaml'),
                         ENS_TMPL.format(name=ename, members=members))
    n_written += r == 'write'
    n_skipped += r == 'skip'

    print(f'va 族配置生成完成：写入 {n_written}，跳过(内容一致) {n_skipped}')
    print(f'  warmup   : va{{1..10}}_gef_isomer_ep200_delta_np')
    print(f'  finetune : va{{1..10}}_ft_235UALL_ep200_delta_np')
    print(f'  ensemble : {ename} (10 成员)')


if __name__ == '__main__':
    main()
