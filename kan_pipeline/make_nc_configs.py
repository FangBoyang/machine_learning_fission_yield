#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 nc 族（raw 空间 + 固定 delta^2 高斯 NLL，仅在 235UALL 上从零训练）+ 分组注册表。

实验动机
--------
1) wb_ens（从零训练 + 无 delta_np + MSE，power p=0.35）是目前 val 上最好的线（R2 0.9868，
   高产 0.9809），且残差相关性分析证实：GEF 迁移让成员 rho≈0.84（有效成员数仅 1.13/6），
   从零训练 rho≈0.53 —— 多样性是集成收益的来源。
2) 之前在 235UALL 上测过12 个 NLL 变体（z1_ft 底座，raw 空间，delta^2 1e-6~1e-1），
   结论"未检测到增益"，但那批是 **finetune 场景**：best@epoch 1~30，模型几十轮内就冲到
   val 最优后过冲，损失函数的加权结构几乎没有发挥空间。**从零训练**（best@102~236）才是
   真正检验 sigma 加权能否改善优化路径的场景。
3) raw 空间的额外好处：sigma 与 delta^2 同为列单位，权重比 (sigma_j^2+d2)/(sigma_i^2+d2)
   天然自洽，无需 Jacobian 换算 —— 这就是"严格的高斯 NLL"。

设计
----
- 目标空间 raw（覆盖 power p=0.35，sigma 语义自洽）
- 特征：[Z, A, E]，use_delta_np=false（已确认无用，且 wb 同设定）
- 数据：仅 235UALL，held_out(val_from_first_n=3096, ratio=0.2, seed=42) —— 不用 GEF
- 损失：gaussian_nll，delta^2 固定，10 点十年步长 1e-10 ... 1e-1
  （大端 delta^2>=1e-1 权重已近均匀 => 自带 MSE 锚点）
- epochs=1000 / patience=200 / lr=0.05 / CosineHoldAtMin(T_max=400)
  （与 wb 从零训练同配方；lr 不能用 finetune 的 0.001，那是给已有起点设计的）
- 每点 10 个 seed -> 每点一组，产物收进 output/<group>/<member>/

分组输出
--------
通过 configs/variant_groups.json 注册表（见 common.output_path）：
    output/nc_d2_1e-9/s01/{data,models}/ ... output/nc_d2_1e-9/ens/{results}/
共 10 个组目录，避免 110 个平铺目录。

幂等：内容一致的配置跳过；注册表每次整体重写（由配置清单推导）。
"""
import json
import os

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')
REGISTRY = os.path.join(CFG, 'variant_groups.json')

N_SEEDS = 10
DELTA2_LIST = ['1e-10', '1e-9', '1e-8', '1e-7', '1e-6', '1e-5',
               '1e-4', '1e-3', '1e-2', '1e-1']

EPOCHS = 1000
PATIENCE = 200
LR = 0.05
BATCH = 512
T_MAX = 400
ETA_MIN = 1e-5

TMPL = """\
# {name} — nc 族{d2} 组，第 {i}/{n} 个 seed
#
# 目的：raw 空间 + 固定 delta^2 高斯 NLL，**仅在 235UALL 上从零训练**（不用 GEF）。
# 对照 wb（从零 + MSE + power p=0.35，当前 val 最优）—— 本族测"在raw 空间，
#       sigma 加权能否改善从零训练的优化路径与高产额区表现"。
#       delta^2 大端(>=1e-1)权重已近均匀 => 自带 MSE 锚点，无需另设对照组。
#
# 关键设置：
#   - raw 空间：sigma 与 delta^2 同为列单位，权重比自洽（power 空间需 Jacobian 换算）
#   - 无 finetune 段（父配置的 init_from 必须显式清空，否则会真的加载 GEF 权重，
#     那样就不是"从零训练"了，且不会报错）
#   - lr {lr} + {sched}(T_max={tmax})：从零训练配方，对齐 wb；不可用 finetune 的 0.001
inherit: wb1_uall_only_nodnp.yaml
experiment:
  name: {name}
  description: "nc {d2} seed{i}: raw空间+固定delta^2={d2}高斯NLL，仅235UALL从零训练(无GEF, 无delta_np)；lr={lr}, {sched}(T_max={tmax}), epochs={ep}, patience={pat}, seed={seed}。"
model:
  seed: {seed}
# 关键：显式把power 压回 1.0。父配置 wb1 是 power p=0.35；common.make_features_and_target
# 只按 target.space 分支，但 space != 'log' 时仍会读 target.power —— 若沿用 0.35，
# 实际会走 Yield_power 分支在幂空间训练（且 sigma/delta^2 的语义随之失效），
# 与本族"raw 空间 + 列单位 sigma"的设定矛盾。故必须显式覆盖。
target:
  space: raw
  power: 1.0
train:
  criterion:
    type: gaussian_nll
    delta2: {d2}
  epochs: {ep}
  early_stopping:
    patience: {pat}
finetune:
  init_from: null
  reuse_scalers_from: null
"""

ENS_TMPL = """\
# {name} — nc 族 {d2} 组的 10种子集成（由 05_ensemble.py + 04_energy_dep.py 消费）
#
# 性质：不参与训练。成员为同组 10 个 {d2}/s01..s10。
# 产物落 output/{group}/ens/：集成指标 + UQ 校准 + yield_vs_A/Z 曲线（肉眼判据）。
inherit: base.yaml
experiment:
  name: {name}
  description: "nc {d2}：10 个从零训练成员(raw空间, 固定delta^2={d2}高斯NLL)的集成：精度 + 高产额区 + UQ 校准。"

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
    groups = {}
    n_written = n_skipped = 0

    for d2 in DELTA2_LIST:
        group = f'nc_d2_{d2}'
        members = []
        for i in range(1, N_SEEDS + 1):
            member = f's{i:02d}'
            name = f'{group}_{member}'
            members.append(name)
            # 变体名 -> 组目录下的成员子目录
            groups[name] = f'{group}/{member}'
            r = write_if_changed(
                os.path.join(CFG, name + '.yaml'),
                TMPL.format(name=name, d2=d2, i=i, n=N_SEEDS, seed=i,
                            ep=EPOCHS, pat=PATIENCE, lr=LR,
                            sched='CosineHoldAtMin', tmax=T_MAX))
            n_written += r == 'write'
            n_skipped += r == 'skip'

        # 集成变体：产物放 output/<group>/ens/
        ename = f'{group}_ens'
        groups[ename] = f'{group}/ens'
        r = write_if_changed(
            os.path.join(CFG, ename + '.yaml'),
            ENS_TMPL.format(name=ename, d2=d2, group=group,
                            members='\n'.join(f'    - {m}' for m in members)))
        n_written += r == 'write'
        n_skipped += r == 'skip'

    # 注册表：并入已有条目（其他族如 wa_ep10 也在同一份表里，不能整体覆盖）
    existing = {}
    if os.path.exists(REGISTRY):
        try:
            with open(REGISTRY, 'r', encoding='utf-8') as f:
                existing = json.load(f)
        except ValueError:
            existing = {}
    existing.update(groups)
    with open(REGISTRY, 'w', encoding='utf-8') as f:
        json.dump(existing, f, indent=2, ensure_ascii=False, sort_keys=True)

    print(f'nc 族生成完成：写入 {n_written}，跳过 {n_skipped}')
    print(f'  变体 : {len(DELTA2_LIST)} 组 x {N_SEEDS} seed = '
          f'{len(DELTA2_LIST)*N_SEEDS} 个（raw空间, 固定delta^2 高斯NLL, 仅235UALL从零训练）')
    print(f'  集成 : {len(DELTA2_LIST)} 个（每组 10 成员）')
    print(f'  delta^2: {DELTA2_LIST[0]} ... {DELTA2_LIST[-1]}（十年步长）')
    print(f'  注册表: {os.path.relpath(REGISTRY, PIPE)}（{len(groups)} 条）')
    print(f'  目录结构: output/<nc_d2_XXX>/s01..s10/ + output/<nc_d2_XXX>/ens/')


if __name__ == '__main__':
    main()
