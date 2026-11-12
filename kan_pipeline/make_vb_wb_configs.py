#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 vb / wb 族配置：**完全不用 GEF**，只在 235UALL 上从零训练。

实验动机（承接 va / wa 的结论）
--------------------------------
va（有 delta_np, warmup 200->2000）与 wa（无 delta_np, warmup 50->2000）两轮实验都
未检测到"短warmup 预算"对 235UALL 泛化的影响（配对均值差 <=0.0013，同族种子极差 0.008）。
机制推断：GEF 只提供"物理形状粗骨架"，这部分极少轮次就学会；多训只是把 GEF 的数值
偏差刻得更深，而那些偏差在 finetune 头20 轮内就被 235UALL 真实数据冲掉。

=> 极端化：**把 GEF 这一段整个删掉**，直接在 235UALL 上从零训练。这是"迁移学习
   到底有没有必要"的判决性实验：
     - 若 vb/wb≈v/w  ->  GEF 预训练对 235UALL 没有贡献，迁移链路可省
     - 若 vb/wb << v/w -> GEF 确实提供了不可替代的先验（形状骨架），迁移必要

与 va/wa 的关键差异（不是单变量，是刻意的极端化）
--------------------------------------------------
va/wa 继承了 finetune 的 lr=0.001 + CosineAnnealingWarmRestarts —— 那是**为微调
设计的**超参：有 GEF 预训练做起点，小 lr 足够。从零训练用 lr=0.001 会严重欠拟合
（v1 warmup 用的是 lr=0.05）。故本族按"从零训练"的常规配方设lr=0.05。

命名：vb{N}_uall_only_delta_np / wb{N}_uall_only_nodnp
      b = "bypass GEF"（跳过预训练）。'uall_only' 直接说明只在 235UALL 上训练。
幂等：已存在且内容一致则跳过。
"""
import os
import sys

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')

N_SEEDS = 10
EPOCHS = 1000
PATIENCE = 200

# lr=0.05：从零训练配方（对齐 v1_gef_isomer 的 warmup lr，而非 finetune 的 0.001）
LR = 0.05
BATCH = 512
# 从零训练用 warmup 线的调度器（CosineHoldAtMin，T_max=400）：lr 单调衰减到 eta_min，
# 不像 WarmRestarts 那样周期性回升到 0.05（回升会不断把已收敛的模型打散）。
SCHEDULER = 'CosineHoldAtMin'
T_MAX = 400
ETA_MIN = 1e-5


TMPL = """\
# {name} — {fam} 族第 {i}/10 个 seed：**只用 235UALL，从零训练（不用 GEF）**
#
# 继承链：{parent}
# 目的：判决"GEF 迁移学习是否必要"。va/wa 两轮已证明缩短 warmup 预算无效果，
#       这里把 GEF 段整个删除，做极端对照。
#
# 与 va/wa 的差异（刻意，非单变量）：
#   - 无 finetune 段（没有 init_from，模型随机初始化）
#   - lr {lr}（va/wa 继承 finetune 的 0.001，那是给"已有预训练起点"设计的；
#     从零训练必须用 warmup 线的 0.05，否则严重欠拟合）
#   - scheduler {sched}(T_max={tmax}) —— 单调衰减，不过 WarmRestarts 的周期回升
#   - epochs {ep} / patience {pat} / monitor val_loss
#
# 划分沿用 held_out(val_from_first_n=3096, ratio=0.2, seed=42)：与 v/w/va/wa 完全一致，
# val 集相同 => 指标可直接并排比较。
inherit: {parent}
experiment:
  name: {name}
  description: "{fam}{i}: 不做 GEF 预训练，直接在 235UALL 上从零训练（{feat_desc}）；power p=0.35, [16,16]/grid15/k3, lr={lr}, {sched}(T_max={tmax}), epochs={ep}, patience={pat}, seed={seed}。"
data:
  source: csv
  csv_path: data/235UALL.csv
  header: true
  columns: [Z, A, E, Yield, Error]
  split:
    mode: held_out
    val_from_first_n: 3096
    val_ratio: 0.2
    seed: 42
{feature_block}model:
  hidden_layers: [16, 16]
  grid: 15
  k: 3
  seed: {seed}
target:
  power: 0.35
#关键：显式清空继承来的 finetune 段。父配置（v1_ft / w1_ft）带
#     init_from=<GEF warmup 变体>，若不覆盖，本族会真的加载 GEF 权重 ——
#     那样就不是"从零训练"了，整个实验作废。02_train 用 `if init_from:` 判断，
#     None 为假值 -> 跳过加载，走随机初始化。
finetune:
  init_from: null
  reuse_scalers_from: null
  freeze: []
train:
  epochs: {ep}
  batch_size: {batch}
  optimizer:
    lr: {lr}
  scheduler:
    type: {sched}
    T_max: {tmax}
    eta_min: {eta_min}
  early_stopping:
    monitor: val_loss
    patience: {pat}
  checkpoint_every: 50
"""

ENS_TMPL = """\
# {name} — {fam} 族集成（由 05_ensemble.py 消费）
#
# 性质：本配置不参与训练（无 01/02 阶段），成员列表指向已训练好的变体。
# 成员：10 个 {prefix}{{1..10}}_uall_only_{feat_tag}（各自独立从零训练，seed=1..10）。
# 用途：与 v_ens / w_ens（GEF 预训练 + finetune）对比 —— 集成精度、高产额区表现、
#       成员间 σ 的 UQ 校准，逐项看"去掉 GEF 迁移"的代价。
# 注意：成员数 10 vs v_ens/w_ens 的 6，集成指标不可直接比；
#       干净判据是配对单成员（v1 vs vb1、w1 vs wb1 ...）。
inherit: base.yaml
experiment:
  name: {name}
  description: "10 个 {prefix}*_uall_only（p=0.35, {feat_desc}, 无 GEF 预训练）的多种子集成：与 v_ens/w_ens（GEF 迁移线）对比精度与 UQ。"
ensemble:
  members:
{members}
  drop_members: []
  eval_set: val
"""

# 有/无 delta_np 两族
FAMILIES = [
    # (前缀, 父配置, 特征块, 特征描述, 集成名后缀)
    ('vb', 'v1_ft_235UALL_power_delta_np.yaml',
     "  features: [Z_norm, A_norm, E_norm, delta_np]\n  use_delta_np: true\n",
     '4 特征含 delta_np', 'delta_np'),
    ('wb', 'w1_ft_235UALL_power.yaml',
     "  features: [Z_norm, A_norm, E_norm]\n  use_delta_np: false\n",
     '3 特征无 delta_np', 'nodnp'),
]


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
    for prefix, parent, feat_block, feat_desc, feat_tag in FAMILIES:
        for i in range(1, N_SEEDS + 1):
            name = f'{prefix}{i}_uall_only_{feat_tag}'
            r = write_if_changed(
                os.path.join(CFG, name + '.yaml'),
                TMPL.format(name=name, fam=prefix.upper(), i=i, seed=i,
                            parent=parent, feature_block=feat_block,
                            feat_desc=feat_desc, lr=LR, batch=BATCH,
                            sched=SCHEDULER, tmax=T_MAX, eta_min=ETA_MIN,
                            ep=EPOCHS, pat=PATIENCE))
            n_written += r == 'write'
            n_skipped += r == 'skip'

        # 集成
        ename = f'{prefix}_ens_seed_uall_only_{feat_tag}'
        members = '\n'.join(
            f'    - {prefix}{i}_uall_only_{feat_tag}'
            for i in range(1, N_SEEDS + 1))
        r = write_if_changed(
            os.path.join(CFG, ename + '.yaml'),
            ENS_TMPL.format(name=ename, fam=prefix.upper(), prefix=prefix,
                            feat_desc=feat_desc, feat_tag=feat_tag,
                            members=members))
        n_written += r == 'write'
        n_skipped += r == 'skip'

    print(f'vb/wb 族配置生成完成：写入 {n_written}，跳过(内容一致) {n_skipped}')
    print(f'  vb (含 delta_np) : vb{{1..10}}_uall_only_delta_np + vb_ens_seed_uall_only_delta_np')
    print(f'  wb (无 delta_np) : wb{{1..10}}_uall_only_nodnp+ wb_ens_seed_uall_only_nodnp')
    print(f'  共同参数: epochs={EPOCHS} patience={PATIENCE} lr={LR} {SCHEDULER}(T_max={T_MAX})')


if __name__ == '__main__':
    main()
