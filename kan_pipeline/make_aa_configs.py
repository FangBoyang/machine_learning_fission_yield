#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 aa 族配置：**正统路线** —— raw 空间 + 固定 delta^2 高斯似然，两阶段都用。

实验定位
--------
补齐唯一缺失的证据：raw + NLL 在**迁移线**上从未被公平测过。此前的
`z1_ft_235UALL_nll_d2_*` 是单 seed、best@epoch 1~30，噪声 ±0.01，分辨不出 0.005 的差异。
本族用 10 seed + 集成把分辨率提到 ~±0.002。

设计（用户 2026-10-18 确认）
----------------------------
- 目标空间 raw（power=1.0）：sigma 与 delta^2 同为列单位，权重比自洽；这是 Pei 组三篇
  论文的做法，且 2026 篇明确否决了 log offset（数据含 1e-30 量级产额，会被过度强调）。
- 损失 gaussian_nll，**两阶段都用**（预训练与 finetune 同一似然）。
- delta^2 扫描 {1e-1, 1e-2, 1e-3}：大端权重近均匀 ≈ MSE 锚点；下界 1e-3 是因为 GEF 有
  878 个 sigma=0 行，权重 1/delta^2，再小会开始主导（y 族实测 delta^2<=1e-4 灾难）。
- 特征两条：dnp（4 维，继承 v1 线）/ nodnp（3 维，继承 w1 线）。
- 预训练 50 轮（短预算，先跑快的）；patience 继承 400 > 50，故永不早停、跑满 50 轮。
- finetune patience=100，epochs 继承 2000（patience 会在 ~130 轮停，到不了上限）。
- 10 seed / 组，共 3 x 2 x 10 = 60 个成员 + 6 个集成。

两个必须在报告里写明的限定
--------------------------
1. **固定 delta^2 时 NLL 数学上等价于加权 MSE**（log(sigma^2+delta^2) 对参数是常数）。
   本族测的是**权重剖面**，不是"对数项"的作用；后者需要 delta 可学。
2. **delta^2 同时作用于两个阶段**，不可分离。预训练也在用 GEF 的 Error 列（模型差异估计，
   非实验误差）加权，delta^2 越小加权越激进 => 三组之间比的是"整条管线的最佳 delta^2"。
3. **50 轮 != 收敛**（此时 lr 仍 ~4.6e-2）。结论只能表述为"50 轮 NLL 预训练"。

输出（6 个组目录平铺在 output/ 下，每组 s01..s10 + ens）
--------------------------------------------------------
    output/aa_ep50_d2_1e-1_dnp/{s01..s10, ens}
    output/aa_ep50_d2_1e-1_nodnp/{...}
    output/aa_ep50_d2_1e-2_dnp/{...}      依此类推共 6 组

幂等：内容一致的配置跳过；注册表按条目合并（不覆盖其他族）。
"""
import json
import os

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')
REGISTRY = os.path.join(CFG, 'variant_groups.json')

N_SEEDS = 10
EP = 50                                  # GEF 预训练预算
DELTA2_LIST = ['1e-1', '1e-2', '1e-3']
FT_PATIENCE = 100

# (特征标记, 预训练父配置, finetune 父配置)
FEATURES = [
    ('dnp', 'v1_gef_isomer_delta_np.yaml', 'v1_ft_235UALL_power_delta_np.yaml'),
    ('nodnp', 'w1_gef_isomer.yaml', 'w1_ft_235UALL_power.yaml'),
]

PRE_TMPL = """\
# {name} — aa 族（正统路线）GEF 预训练，第 {i}/{n} 个 seed
#
# 继承：{parent}（{feat_desc}, power p=0.35, [16,16]/grid15/k3, full_train）
# 改动：
#   1. 目标空间 -> raw（显式 power=1.0，否则会继承 0.35 偷偷跑在幂空间）
#   2. 损失 -> gaussian_nll，固定 delta^2={d2}（两阶段同似然）
#   3. epochs -> {ep}（短预算；patience 400 > {ep} 故永不早停，跑满 {ep} 轮）
# 说明：GEF 的 Error 列是模型差异估计而非实验误差，用它对预训练加权是**有意为之**
#       （用户要求两阶段统一似然）；delta^2<=1e-4 在这份 sigma 上会灾难，故下界取 1e-3。
inherit: {parent}
experiment:
  name: {name}
  description: "aa ep{ep} {d2} seed{i}: raw空间+固定delta^2={d2}高斯似然，GEF预训练{ep}轮({feat_desc})；lr=0.05, CosineHoldAtMin(T_max=400)。"
model:
  seed: {seed}
target:
  space: raw
  power: 1.0
train:
  criterion:
    type: gaussian_nll
    delta2: '{d2}'
  epochs: {ep}
"""

FT_TMPL = """\
# {name} — aa 族 235UALL finetune，第 {i}/{n} 个 seed
#
# 继承：{parent}（{feat_desc}, held_out(val_from_first_n=3096, ratio=0.2, seed=42)）
# 改动：
#   1. init_from / reuse_scalers_from -> 对应 aa 预训练变体
#   2. 目标空间 -> raw（power=1.0）
#   3. 损失 -> gaussian_nll，固定 delta^2={d2}（与预训练同值）
#   4. early_stopping.patience -> {pat}（v1_ft/w1_ft 原本就是 100，此处显式固化）
# 未改动：epochs 继承 2000（patience {pat} 会在 ~130 轮停，到不了上限）、lr=0.001、
#         monitor=val_loss、CosineAnnealingWarmRestarts(T_0=400)
inherit: {parent}
experiment:
  name: {name}
  description: "aa ep{ep} {d2} seed{i} finetune: init_from=aa 预训练({feat_desc})；raw空间+固定delta^2={d2}高斯似然，epochs<=2000, patience={pat}, lr=0.001。"
model:
  seed: {seed}
target:
  space: raw
  power: 1.0
finetune:
  init_from: {pre_name}
  reuse_scalers_from: {pre_name}
train:
  criterion:
    type: gaussian_nll
    delta2: '{d2}'
  early_stopping:
    patience: {pat}
"""

ENS_TMPL = """\
# {name} — aa 族 {d2} {feat_tag} 组的 10 seed 集成（05_ensemble + 04_energy_dep 消费）
#
# 性质：不参与训练。成员为同组 s01..s10（GEF 预训练 {ep} 轮 + 235UALL finetune，
#       raw 空间固定 delta^2={d2} 高斯似然）。
# 产物落 output/{group}/ens/：集成指标 + UQ 校准 + yield_vs_A/Z（肉眼判据）。
inherit: base.yaml
experiment:
  name: {name}
  description: "aa ep{ep} {d2} ({feat_desc})：10 个成员的集成，raw空间固定delta^2高斯似然，GEF预训练{ep}轮。"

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


def merge_registry(entries):
    reg = {}
    if os.path.exists(REGISTRY):
        try:
            with open(REGISTRY, 'r', encoding='utf-8') as f:
                reg = json.load(f)
        except ValueError:
            reg = {}
    reg.update(entries)
    with open(REGISTRY, 'w', encoding='utf-8') as f:
        json.dump(reg, f, indent=2, ensure_ascii=False, sort_keys=True)
    return len(reg)


def main():
    n_written = n_skipped = 0
    entries = {}
    groups = []

    for feat_tag, pre_parent, ft_parent in FEATURES:
        feat_desc = '4 特征含 delta_np' if feat_tag == 'dnp' else '3 特征无 delta_np'
        for d2 in DELTA2_LIST:
            group = f'aa_ep{EP}_d2_{d2}_{feat_tag}'
            groups.append(group)
            members = []

            for i in range(1, N_SEEDS + 1):
                s = f's{i:02d}'

                # ---- 预训练 ----
                pre_name = f'{group}_{s}'
                entries[pre_name] = f'{group}/{s}'
                r = write_if_changed(
                    os.path.join(CFG, pre_name + '.yaml'),
                    PRE_TMPL.format(name=pre_name, i=i, n=N_SEEDS, seed=i,
                                    parent=pre_parent, feat_desc=feat_desc,
                                    d2=d2, ep=EP))
                n_written += r == 'write'
                n_skipped += r == 'skip'

                # ---- finetune ----
                ft_name = f'{group}_{s}_ft'
                entries[ft_name] = f'{group}/{s}_ft'
                r = write_if_changed(
                    os.path.join(CFG, ft_name + '.yaml'),
                    FT_TMPL.format(name=ft_name, i=i, n=N_SEEDS, seed=i,
                                   parent=ft_parent, feat_desc=feat_desc,
                                   d2=d2, ep=EP, pat=FT_PATIENCE,
                                   pre_name=pre_name))
                n_written += r == 'write'
                n_skipped += r == 'skip'
                members.append(ft_name)

            # ---- 集成 ----
            ens_name = f'{group}_ens'
            entries[ens_name] = f'{group}/ens'
            r = write_if_changed(
                os.path.join(CFG, ens_name + '.yaml'),
                ENS_TMPL.format(name=ens_name, d2=d2, ep=EP, group=group,
                                feat_tag=feat_tag, feat_desc=feat_desc,
                                members='\n'.join(f'    - {m}' for m in members)))
            n_written += r == 'write'
            n_skipped += r == 'skip'

    n_reg = merge_registry(entries)
    n_members = len(DELTA2_LIST) * len(FEATURES) * N_SEEDS
    print(f'aa 族配置生成完成：写入 {n_written}，跳过(内容一致) {n_skipped}')
    print(f'  成员 : {n_members} 个（{len(FEATURES)} 特征 x {len(DELTA2_LIST)} delta^2 x {N_SEEDS} seed）')
    print(f'  集成 : {len(groups)} 个（每组 10 成员）')
    print(f'  预训练: GEF_isomer_merged {EP} 轮 | finetune: 235UALL patience={FT_PATIENCE}, epochs<=2000')
    print(f'  输出 : 6 个组目录平铺在 output/ 下：')
    for g in groups:
        print(f'         output/{g}/{{s01..s10, ens}}')
    print(f'  注册表: {n_reg} 条（本族 {len(entries)} 条）')


if __name__ == '__main__':
    main()
