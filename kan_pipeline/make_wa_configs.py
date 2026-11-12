#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 wa 族配置：w1（power p=0.35, 无 delta_np）只缩短 GEF warmup 预算的消融。

与 va 族的关系
--------------
va 族（已跑完）的结论：GEF warmup 从 2000 轮缩到 200 轮，配对单成员 val R² 均值
逐位相同（0.9777 vs 0.9777），集成的 UQ 反而更差（高产区 1σ 覆盖 34.8%）。
=> 「防止记住有偏 GEF」这条假说在**有** delta_np 时不成立。

wa 族把同一实验搬到**无** delta_np 的w 线上（3 特征：Z/A/E）。warmup 预算可参数化：
    python make_wa_configs.py            # ep50（默认，已跑完那一代）
    python make_wa_configs.py --epochs 10  # ep10（更极端：只训 10 轮）
两代因命名带 epochs 而共存，互不覆盖。finetune patience 固定 50。

变量：train.epochs on GEF warmup: 2000 -> {EPOCHS}；finetune patience: 100 -> 50
      （w1_ft 的 patience 是 100，此处收紧）。其余逐字继承 w1 / w1_ft。
      - warmup patience 400 > epochs {EPOCHS} 是**刻意**的：早停永不触发，必然跑满预算。
      - finetune epochs 上限 1000，patience 50 —— 上限几乎不会触及（w1_ft 的 best@26，
        加 warmup 预算变化后仍在几十轮量级），实际是 patience 说了算。
      - scheduler (CosineHoldAtMin, T_max=400) 不动：ep50 时 lr ~4.6e-2、ep10 时 ~4.9e-2，
        即「热 lr 快照」。这是与 w1 保持严格单变量的代价。

命名：wa{N}_..._ep{EPOCHS}_nodnp ——沿用 va 的约定（w 族 + a 后缀），epochs 进名字。
      finetune 的 1000/50 不进名字（配套设置，warmup 预算才是本家族标识）。

幂等：已存在且内容一致则跳过。
"""
import json
import os
import sys

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')
REGISTRY = os.path.join(CFG, 'variant_groups.json')

N_SEEDS = 10
WARMUP_EPOCHS = 50      # 可被 --epochs 覆盖
FT_EPOCHS = 1000
FT_PATIENCE = 50

# 已按「平铺目录」跑完的历史代：不能注册分组，否则 common.output_path 会把路径
# 解析到 output/wa_ep50/... 而实际产物在 output/wa{N}_...，05_ensemble 会找不到
# 成员的 pkl（静默失败风险）。新增代默认分组。
FLAT_EPOCHS = {50}

WARM_TMPL = """\
# {name} — wa 族 warmup（第 {i}/10 个 seed）
#
# 继承链：w1_gef_isomer -> n_power_delta_np -> p3 -> j_power
#         (power p=0.35, [16,16]/grid15/k3, 3 特征无 delta_np)
# 唯一改动：train.epochs 2000 -> {we}（只缩短 GEF 预训练预算）
# 其余逐字继承 w1：data=GEF_isomer_merged/full_train, features=[Z,A,E],
#                   use_delta_np=false, lr=0.05,
#                   CosineHoldAtMin(T_max=400, eta_min=1e-5), monitor=train_loss
# patience 400 > epochs {we} 是刻意的：早停永不触发，必然跑满 {we} 轮预算。
inherit: w1_gef_isomer.yaml
experiment:
  name: {name}
  description: "wa{i}: w1(p=0.35,无delta_np)仅把GEF warmup epochs 2000->{we}；patience 400>{we} 故永不早停，跑满预算；seed={seed}。"
model:
  seed: {seed}
train:
  epochs: {we}
"""

FT_TMPL = """\
# {name} — wa 族 235UALL finetune（第 {i}/10 个 seed）
#
# 继承链：w1_ft_235UALL_power -> j_power_delta_np -> base
# 改动三处：
#   1. init_from / reuse_scalers_from -> wa{i} 的 warmup（ep{we} 版）
#   2. train.epochs {fe}（w1_ft 继承 base 的 2000，此处显式下调）
#   3. train.early_stopping.patience {fp}（w1_ft 是 100，此处收紧至 {fp}）
# 未改动：data=235UALL/held_out(val_from_first_n=3096, ratio=0.2, seed=42),
#         features=[Z,A,E], use_delta_np=false, target.power=0.35,
#         [16,16]/grid15/k3, lr=0.001, monitor=val_loss
inherit: w1_ft_235UALL_power.yaml
experiment:
  name: {name}
  description: "wa{i}_ft: 235UALL finetune(无delta_np)，init_from=wa{i}(ep{we} warmup)；epochs<={fe}, patience={fp}, val_loss早停, lr=0.001, seed={seed}。"
model:
  seed: {seed}
finetune:
  init_from: wa{i}_gef_isomer_ep{we}_nodnp
  reuse_scalers_from: wa{i}_gef_isomer_ep{we}_nodnp
train:
  epochs: {fe}
  early_stopping:
    patience: {fp}
"""

ENS_TMPL = """\
# {name} — wa 族集成（由 05_ensemble.py 消费）
#
# 性质：本配置不参与训练（无 01/02 阶段），成员列表指向已训练好的 finetune 变体。
# 成员：10 个 wa{{1..10}}_ft_235UALL_ep{we}_nodnp（各自 init_from 对应 ep{we} warmup）。
# 目的：与 w_ens_seed_p3（6 成员、warmup 2000 轮）对比 —— 短 warmup 预算在
#       **无 delta_np** 下对① 集成精度 ② 高产额区 ③ 成员间 σ 的 UQ 校准 的影响；
#       并与 va_ens（有 delta_np, ep200）构成 2x2 对照。
# 注意：成员数 10 vs w_ens 的 6，集成指标不可直接比；干净判据是配对单成员
#       （w1 vs wa1、w2 vs wa2 ... 同 seed、只差 warmup轮数）。
inherit: base.yaml
experiment:
  name: {name}
  description: "10 个同构 wa*_ft（p=0.35, 无delta_np, warmup仅 {we} 轮）的多种子集成：短 warmup 预算 vs w_ens(2000轮) 的精度与 UQ 对比。"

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
    """把本族的变体->组目录映射并入 variant_groups.json（保留其他族的条目）。

    组目录结构（用户要求：一个文件夹装完，只看 ens）：
        output/wa_ep{N}/warmup/s01..s10/
        output/wa_ep{N}/ft/s01..s10/
        output/wa_ep{N}/ens/
    """
    reg = {}
    if os.path.exists(REGISTRY):
        with open(REGISTRY, 'r', encoding='utf-8') as f:
            try:
                reg = json.load(f)
            except ValueError:
                reg = {}
    reg.update(entries)
    with open(REGISTRY, 'w', encoding='utf-8') as f:
        json.dump(reg, f, indent=2, ensure_ascii=False, sort_keys=True)
    return len(reg)


def main():
    n_written = n_skipped = 0
    group = f'wa_ep{WARMUP_EPOCHS}'
    entries = {}
    for i in range(1, N_SEEDS + 1):
        # ---- warmup ----
        name = f'wa{i}_gef_isomer_ep{WARMUP_EPOCHS}_nodnp'
        entries[name] = f'{group}/warmup/s{i:02d}'
        r = write_if_changed(
            os.path.join(CFG, name + '.yaml'),
            WARM_TMPL.format(name=name, i=i, seed=i, we=WARMUP_EPOCHS))
        n_written += r == 'write'
        n_skipped += r == 'skip'

        # ---- finetune ----
        fname = f'wa{i}_ft_235UALL_ep{WARMUP_EPOCHS}_nodnp'
        entries[fname] = f'{group}/ft/s{i:02d}'
        r = write_if_changed(
            os.path.join(CFG, fname + '.yaml'),
            FT_TMPL.format(name=fname, i=i, seed=i, we=WARMUP_EPOCHS,
                           fe=FT_EPOCHS, fp=FT_PATIENCE))
        n_written += r == 'write'
        n_skipped += r == 'skip'

    # ---- ensemble ----
    ename = f'wa_ens_seed_ep{WARMUP_EPOCHS}_nodnp'
    entries[ename] = f'{group}/ens'
    members = '\n'.join(
        f'    - wa{i}_ft_235UALL_ep{WARMUP_EPOCHS}_nodnp'
        for i in range(1, N_SEEDS + 1))
    r = write_if_changed(os.path.join(CFG, ename + '.yaml'),
                         ENS_TMPL.format(name=ename, we=WARMUP_EPOCHS,
                                         members=members))
    n_written += r == 'write'
    n_skipped += r == 'skip'

    n_reg = merge_registry(entries) if WARMUP_EPOCHS not in FLAT_EPOCHS else None
    print(f'wa 族配置生成完成：写入 {n_written}，跳过(内容一致) {n_skipped}')
    print(f'  warmup   : wa{{1..10}}_gef_isomer_ep{WARMUP_EPOCHS}_nodnp')
    print(f'  finetune : wa{{1..10}}_ft_235UALL_ep{WARMUP_EPOCHS}_nodnp')
    print(f'  ensemble : {ename} (10 成员)')
    if n_reg is None:
        print(f'  输出分组 : 未注册（ep{WARMUP_EPOCHS} 属平铺历史代，产物在 output/wa{{N}}_...）')
    else:
        print(f'  输出分组 : output/{group}/{{warmup,ft}}/s01..s10/ + output/{group}/ens/')
        print(f'  注册表   : {n_reg} 条（本族新增/更新 {len(entries)} 条）')


if __name__ == '__main__':
    # --epochs N 覆盖 GEF warmup 预算（默认 50）。命名随之变化，两代可共存。
    for k, arg in enumerate(sys.argv[1:]):
        if arg == '--epochs' and k + 2 <= len(sys.argv) - 1:
            WARMUP_EPOCHS = int(sys.argv[k + 2])
        elif arg.startswith('--epochs='):
            WARMUP_EPOCHS = int(arg.split('=', 1)[1])
    main()
