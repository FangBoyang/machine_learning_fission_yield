"""生成 xa 族配置：GEF 预训练阶段「按产额分档重复采样 + 高斯噪声」（advisor 第二条路）。

配方（已确认）
------------
  quantile_edges = [0.5, 0.9]        # 低 50% / 中 40% / 高 10%（按产额分位）
  n_copies       = [0, 5, 10]        # 追加副本数（原件始终保留）
  rel_sigma      = [0.0, 0.05, 0.10] # 相对高斯噪声，加在**原始产额空间**
  noise_mode     = multiplicative     # ỹ = y·(1+σz)，裁到 >=0

规模：9333 -> 4595 + 3804*6 + 934*11 = 37693 行（4.04x）。
三档在训练损失里的份额：49.2/40.8/10.0  ->  12.2/60.6/27.3（高:低 由 0.20 变 2.24）。

实现口径（重要，报告时按此表述）
----------------------------
噪声在 **01_preprocess 里一次性生成并写入 pkl**，训练时不再重抽（replica 式，固定实现）。
因同一 (Z,A,E) 的 11 行输入相同，模型只能输出一个值，故拟合的是副本标签均值：
    1 份干净 + 10 份 10% 噪声 -> 永久偏移 sd ≈ 0.10*√10/11 ≈ 2.9%
    1 份干净 +  5 份 5%  噪声 -> 永久偏移 sd ≈ 0.05*√5/6  ≈ 1.9%
因此本族的实质作用 = 「低/中/高三档 1:6:10 重加权 + batch 内梯度冲突 + 约 3% 固定标签偏移」，
不是"训练时持续注入噪声"。

与既有族的关系
------------
- x1 是本配方的小号版（[0,1,2]，5%/10%，单 seed）。x1 不修改，仅作对照。
- 与 w 族（无增广）的唯一差异是 data.augment + 预训练 patience 400->200。

关键陷阱（生成时已规避）
--------------------
1. augment 只写在**预训练**配置里。finetune 继承 w1_ft（链上无 augment），235UALL 保持
   干净——既符合实验设计，也避开 augment_yield_noise 对 split.mode=held_out 主动 raise。
2. w 族只有 seed 1..6，故 10 个 seed 统一继承 w1_*，用 model.seed 覆盖。
3. 输出按组归档：output/xa_noise10/{pretrain,ft}/sNN + ens（registry 注册）。

幂等：内容一致则跳过。
"""
import json
import os

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')
REGISTRY = os.path.join(CFG, 'variant_groups.json')

N_SEEDS = 10
GROUP = 'xa_noise10'
TAG = 'noise10'
AUG_SEED = 42


WARM_TMPL = '''# xa 族预训练：GEF_isomer_merged + 产额分档重复采样与高斯噪声（advisor 第二条路）
#
# 与 w{seed}_gef_isomer 的差异仅两处：
#   1) data.augment 开启（分档重复采样 + 加噪）
#   2) 预训练 patience 400 -> 200
# 分档（按产额分位）：低 50% 0 副本 0% | 50~90% 5 副本 5% | 高 10% 10 副本 10%
# 9333 -> 37693 行（4.04x）；三档损失份额 49/41/10 -> 12/61/27。
# 噪声在原始产额空间一次性生成（固定 replica），目标 t=Y^0.35 由此生成。
inherit: w1_gef_isomer.yaml

experiment:
  name: {name}
  description: "w1_gef + 产额分档重复采样与高斯噪声（低50% 0副本0% | 50-90% 5副本5% | 高10% 10副本10%，raw空间固定replica），patience 200，seed={seed}"

model:
  seed: {seed}

data:
  augment:
    enabled: true
    seed: {aug_seed}            # 10 个成员共用同一份增广数据
    quantile_edges: [0.5, 0.9]
    n_copies: [0, 5, 10]        # 追加副本数（不含原件）
    rel_sigma: [0.0, 0.05, 0.10]
    noise_mode: multiplicative  # ỹ = y·(1+σz)，裁到 >=0

train:
  epochs: 2000
  early_stopping:
    patience: 200
    min_delta: 5e-6
    monitor: train_loss
'''


FT_TMPL = '''# xa 族 finetune：235UALL，初始化自增广版预训练 xa{seed}_gef_isomer_{tag}
#
# 继承 w1_ft_235UALL_power（链上无 augment），因此 235UALL **不加噪/不复制**：
#   1) 本实验只改预训练数据；
#   2) augment_yield_noise 对 split.mode=held_out 会主动 raise（副本会同时落 train/val，
#      属数据泄漏），故增广必须留在 full_train 的 GEF 阶段。
inherit: w1_ft_235UALL_power.yaml

experiment:
  name: {name}
  description: "w1_ft 配方，warmup 换成增广版 {warm}（GEF 分档重复采样+加噪），seed={seed}"

model:
  seed: {seed}

finetune:
  init_from: {warm}
  reuse_scalers_from: {warm}
'''


ENS_TMPL = '''# xa 族集成：10 个 finetune 成员的等权平均（原始产额空间）
#
# 与 w_ens_seed_p3（6 成员，无增广）对照；成员数不同，集成指标不可逐位直接比，
# 干净对照是单成员配对与集成增益（vs 最优单成员）。
inherit: w_ens_seed_p3.yaml

experiment:
  name: {name}
  description: "10 个 xa{{1..10}}_ft_235UALL_{tag} 的集成：检验 GEF 阶段「按产额分档重复采样+加噪」对 235UALL 迁移精度与 UQ 的影响。与 w_ens 对照。"

data:
  features: [Z_norm, A_norm, E_norm]
  use_delta_np: false

ensemble:
  members:
{members}
'''


def write_if_changed(path, content):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            if f.read() == content:
                return 'skip'
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(content)
    return 'write'


def merge_registry(entries):
    groups = {}
    if os.path.exists(REGISTRY):
        try:
            with open(REGISTRY, encoding='utf-8') as f:
                groups = json.load(f)
        except (OSError, ValueError):
            groups = {}
    groups.update(entries)
    with open(REGISTRY, 'w', encoding='utf-8') as f:
        json.dump(groups, f, indent=2, ensure_ascii=False, sort_keys=True)
    return len(groups)


def main():
    n_written = n_skipped = 0
    entries = {}

    for i in range(1, N_SEEDS + 1):
        warm = f'xa{i}_gef_isomer_{TAG}'
        r = write_if_changed(
            os.path.join(CFG, warm + '.yaml'),
            WARM_TMPL.format(name=warm, seed=i, aug_seed=AUG_SEED))
        n_written += r == 'write'
        n_skipped += r == 'skip'
        entries[warm] = f'{GROUP}/pretrain/s{i:02d}'

        ft = f'xa{i}_ft_235UALL_{TAG}'
        r = write_if_changed(
            os.path.join(CFG, ft + '.yaml'),
            FT_TMPL.format(name=ft, seed=i, warm=warm, tag=TAG))
        n_written += r == 'write'
        n_skipped += r == 'skip'
        entries[ft] = f'{GROUP}/ft/s{i:02d}'

    ename = f'xa_ens_seed_{TAG}'
    members = '\n'.join(
        f'    - xa{i}_ft_235UALL_{TAG}' for i in range(1, N_SEEDS + 1))
    r = write_if_changed(os.path.join(CFG, ename + '.yaml'),
                         ENS_TMPL.format(name=ename, members=members, tag=TAG))
    n_written += r == 'write'
    n_skipped += r == 'skip'
    entries[ename] = f'{GROUP}/ens'

    n_reg = merge_registry(entries)
    print(f'xa 族配置生成完成：写入 {n_written}，跳过(内容一致) {n_skipped}')
    print(f'  pretrain : xa{{1..10}}_gef_isomer_{TAG}')
    print(f'  finetune : xa{{1..10}}_ft_235UALL_{TAG}')
    print(f'  ensemble : {ename} (10 成员)')
    print(f'  输出分组 : output/{GROUP}/{{pretrain,ft}}/s01..s10 + output/{GROUP}/ens')
    print(f'  注册表   : {n_reg} 条（本族新增/更新 {len(entries)} 条）')


if __name__ == '__main__':
    main()
