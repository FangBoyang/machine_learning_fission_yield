"""生成 xb_noise10_dnp：xb（独立 replica 的加噪+重复采样）的 delta_np 版本。

与 xb 的唯一差异
--------------
输入特征 3 维 -> 4 维（加 delta_np），因此父配置从 w1_* 换成 v1_*：
  预训练  w1_gef_isomer            -> v1_gef_isomer_delta_np
  finetune w1_ft_235UALL_power     -> v1_ft_235UALL_power_delta_np
  集成     w_ens_seed_p3           -> v_ens_seed_p3
增广配方与 xb 逐字一致（分档 [0.5,0.9] / 副本 [0,5,10] / 噪声 [0%,5%,10%] / 每成员独立 seed）。

超参（按要求）
------------
  预训练 epochs=2000  patience=200  （v1 原本 400，收紧）
  finetune epochs=2000  patience=20  （v1_ft 原本 100，收紧）

已知背景（不影响本次执行，仅备忘）
------------------------------
power 迁移线上 delta_np 已测过两次，均为略负：
  v vs w   单成员 −0.0017，集成 −0.0018（6 seed）
  vb vs wb 单成员 −0.0049（10 seed，从零训练）
本次用于补「增广 × delta_np」这一格。

关键陷阱（已规避）
--------------
1. augment 只写在预训练配置；finetune 继承 v1_ft（链上无 augment），235UALL 保持干净，
   同时避开 augment_yield_noise 对 split.mode=held_out 的主动 raise。
2. delta_np 版必须 4 维输入，warmup 与 ft 都走 v1_* 链，维度一致，否则加载权重会 shape 不匹配。
3. v 族只有 seed 1..6，10 个 seed 统一继承 v1_*，用 model.seed 覆盖。
4. 输出按组归档：output/xb_noise10_dnp/{pretrain,ft}/sNN + ens。

幂等：内容一致则跳过。
"""
import json
import os

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')
REGISTRY = os.path.join(CFG, 'variant_groups.json')

N_SEEDS = 10
GROUP = 'xb_noise10_dnp'
TAG = 'noise10_dnp'
WARM_EP, WARM_PAT = 2000, 200
FT_PAT = 20


WARM_TMPL = '''# xb_noise10_dnp 预训练：GEF_isomer_merged + 分档重复采样与高斯噪声 + delta_np（4 维）
#
# 基座 = v1_gef_isomer_delta_np（features 含 delta_np），与它相比的差异：
#   1) data.augment 开启：低50% 0副本0% | 50-90% 5副本5% | 高10% 10副本10%
#   2) train.epochs/patience = {ep}/{pat}（v1 原为 2000/400）
# 9333 -> 37693 行（4.04x）；噪声在原始产额空间一次性生成（固定 replica），
# 每个成员用独立 seed，故 10 个成员的噪声实现互不相同。
inherit: v1_gef_isomer_delta_np.yaml

experiment:
  name: {name}
  description: "v1_gef(delta_np,4维) + 分档重复采样与高斯噪声（0/5/10 副本，0%/5%/10% 噪声，独立 replica），epochs={ep}/patience={pat}，seed={seed}"

model:
  seed: {seed}

data:
  augment:
    enabled: true
    seed: {seed}
    quantile_edges: [0.5, 0.9]
    n_copies: [0, 5, 10]
    rel_sigma: [0.0, 0.05, 0.10]
    noise_mode: multiplicative

train:
  epochs: {ep}
  early_stopping:
    patience: {pat}
    min_delta: 5e-6
    monitor: train_loss
'''


FT_TMPL = '''# xb_noise10_dnp finetune：235UALL，初始化自 {warm}
#
# 继承 v1_ft_235UALL_power_delta_np（4 维含 delta_np，链上无 augment），
# 235UALL 不加噪/不复制。与 v1_ft 的差异仅 patience 100 -> {pat}。
inherit: v1_ft_235UALL_power_delta_np.yaml

experiment:
  name: {name}
  description: "v1_ft(delta_np) 配方，warmup 换成 {warm}（GEF 加噪+分档重复采样），ft patience={pat}，seed={seed}"

model:
  seed: {seed}

finetune:
  init_from: {warm}
  reuse_scalers_from: {warm}

train:
  early_stopping:
    patience: {pat}
    monitor: val_loss
'''


ENS_TMPL = '''# xb_noise10_dnp 集成：10 个 finetune 成员的等权平均（原始产额空间）
#
# 与 xb_ens_seed_noise10（3 维无 delta_np）对照，补「增广 × delta_np」这一格。
inherit: v_ens_seed_p3.yaml

experiment:
  name: {name}
  description: "10 个 xb{{1..10}}_ft_235UALL_{tag} 的集成（4 维含 delta_np + GEF 加噪重复采样）：与 xb_ens（无 delta_np）对照。"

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
        warm = f'xb{i}_gef_isomer_{TAG}'
        r = write_if_changed(
            os.path.join(CFG, warm + '.yaml'),
            WARM_TMPL.format(name=warm, seed=i, ep=WARM_EP, pat=WARM_PAT))
        n_written += r == 'write'
        n_skipped += r == 'skip'
        entries[warm] = f'{GROUP}/pretrain/s{i:02d}'

        ft = f'xb{i}_ft_235UALL_{TAG}'
        r = write_if_changed(
            os.path.join(CFG, ft + '.yaml'),
            FT_TMPL.format(name=ft, seed=i, warm=warm, pat=FT_PAT))
        n_written += r == 'write'
        n_skipped += r == 'skip'
        entries[ft] = f'{GROUP}/ft/s{i:02d}'

    ename = f'xb_ens_seed_{TAG}'
    members = '\n'.join(f'    - xb{i}_ft_235UALL_{TAG}' for i in range(1, N_SEEDS + 1))
    r = write_if_changed(os.path.join(CFG, ename + '.yaml'),
                         ENS_TMPL.format(name=ename, tag=TAG, members=members))
    n_written += r == 'write'
    n_skipped += r == 'skip'
    entries[ename] = f'{GROUP}/ens'

    n_reg = merge_registry(entries)
    print(f'xb_noise10_dnp 配置生成完成：写入 {n_written}，跳过(内容一致) {n_skipped}')
    print(f'  pretrain : xb{{1..10}}_gef_isomer_{TAG}  (epochs {WARM_EP}/patience {WARM_PAT})')
    print(f'  finetune : xb{{1..10}}_ft_235UALL_{TAG}   (patience {FT_PAT})')
    print(f'  ensemble : {ename} (10 成员)')
    print(f'  输出分组 : output/{GROUP}/{{pretrain,ft}}/s01..s10 + ens')
    print(f'  注册表   : {n_reg} 条（本族新增/更新 {len(entries)} 条）')


if __name__ == '__main__':
    main()
