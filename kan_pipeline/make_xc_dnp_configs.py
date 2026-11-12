"""生成 xc 的 delta_np 版：三臂（重复采样 / 加噪 / 原始）× 4 维特征。

与 xc 的唯一差异
--------------
输入 3 维 -> 4 维（加 delta_np），父配置换成 v1_* 链：
  预训练  w1_gef_isomer        -> v1_gef_isomer_delta_np
  finetune w1_ft_235UALL_power -> v1_ft_235UALL_power_delta_np
  集成     w_ens_seed_p3       -> v_ens_seed_p3
另按本轮要求把 finetune patience 从 30 收到 **20**。

三臂（与 xc 完全对应，用于 2x3 表）
-------------------------------
  dup_noise5        有复制 + 有噪声，5 轮
  dup_nonoise5      有复制 + 无噪声，5 轮
  nodup_nonoise20   无复制 + 无噪声，20 轮（原始 9333 行）

步数对齐：增广 74 step/epoch -> 5 轮 = 370；原始 19 step/epoch -> 20 轮 = 380。

配方：分档分位 [0.5, 0.9]、副本 [0,5,10]、噪声 [0%,5%,10%]（仅 dup_noise5 臂生效），
      每成员独立 augment.seed（与 xc 一致）。

关键陷阱（已规避）
--------------
1. augment 只写在预训练；ft 继承 v1_ft（链上无 augment），235UALL 干净，且避开
   augment_yield_noise 对 held_out 的 raise。
2. delta_np 版必须 4 维：warmup 与 ft 都走 v1_*，维度一致，否则加载权重 shape 不匹配。
3. v 族只有 seed 1..6，10 个 seed 统一继承 v1_*，用 model.seed 覆盖。
4. 5 轮也能正常产出 kan_best（改善即落盘，与 checkpoint_every 无关）。

幂等：内容一致则跳过。
"""
import json
import os

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')
REGISTRY = os.path.join(CFG, 'variant_groups.json')

N_SEEDS = 10
FT_PATIENCE = 20
SUFFIX = 'dnp'

ARMS = [
    dict(key='dup_noise5', group='xc_dup_noise5_dnp', augment=True,
         copies='[0, 5, 10]', sigmas='[0.0, 0.05, 0.10]', epochs=5,
         desc='有复制(n_copies=0/5/10)+有噪声(5%/10%)，5轮'),
    dict(key='dup_nonoise5', group='xc_dup_nonoise5_dnp', augment=True,
         copies='[0, 5, 10]', sigmas='[0.0, 0.0, 0.0]', epochs=5,
         desc='有复制(n_copies=0/5/10)+无噪声(rel_sigma全0)，5轮'),
    dict(key='nodup_nonoise20', group='xc_nodup_nonoise20_dnp', augment=False,
         copies=None, sigmas=None, epochs=20,
         desc='无复制+无噪声(原始9333行)，20轮'),
]


WARM_HEAD = '''# xc-dnp 预训练（{key}，4 维含 delta_np）：{desc}
#
# 基座 = v1_gef_isomer_delta_np（features 含 delta_np）。差异：
#   1) data.augment（本臂：{aug_state}）
#   2) train.epochs = {ep}（patience 200 > epochs，跑满预算、不早停）
# 步数对齐：增广 74 step/epoch、原始 19 step/epoch；5x74=370 ≈ 20x19=380。
inherit: v1_gef_isomer_delta_np.yaml

experiment:
  name: {name}
  description: "{desc}；基座 v1_gef(delta_np,4维, p=0.35)，epochs={ep}，seed={seed}"

model:
  seed: {seed}
'''

WARM_AUG = '''
data:
  augment:
    enabled: true
    seed: {seed}                # 每个成员一份独立噪声实现
    quantile_edges: [0.5, 0.9]
    n_copies: {copies}          # 追加副本数（不含原件）
    rel_sigma: {sigmas}
    noise_mode: multiplicative  # ỹ = y·(1+σz)，裁到 >=0；σ=0 时该参数不生效
'''

WARM_TAIL = '''
train:
  epochs: {ep}
  early_stopping:
    patience: 200
    min_delta: 5e-6
    monitor: train_loss
'''


FT_TMPL = '''# xc-dnp finetune（{key}）：235UALL，初始化自 {warm}
#
# 继承 v1_ft_235UALL_power_delta_np（4 维含 delta_np，链上无 augment），235UALL 不加噪/不复制。
# 与 v1_ft 的差异仅 patience 100 -> {pat}。
inherit: v1_ft_235UALL_power_delta_np.yaml

experiment:
  name: {name}
  description: "v1_ft(delta_np) 配方，warmup 换成 {warm}（{desc}），ft patience={pat}，seed={seed}"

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


ENS_TMPL = '''# xc-dnp 集成（{key}，4 维含 delta_np）：10 个 finetune 成员的等权平均（原始产额空间）
#
# 与 xc 的对应臂（3 维）配对，用于 2x3（dnp x 三臂）表。
inherit: v_ens_seed_p3.yaml

experiment:
  name: {name}
  description: "10 个 {key}_dnp 成员的集成（{desc}）：与 3 维对应臂配对，补 dnp x 三臂的 2x3 表。"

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

    for arm in ARMS:
        key, group = arm['key'], arm['group']
        for i in range(1, N_SEEDS + 1):
            warm = f'xc{i}_gef_isomer_{key}_{SUFFIX}'
            body = WARM_HEAD.format(name=warm, key=key, desc=arm['desc'], ep=arm['epochs'],
                                    seed=i, aug_state='启用' if arm['augment'] else '不启用（原始数据）')
            if arm['augment']:
                body += WARM_AUG.format(seed=i, copies=arm['copies'], sigmas=arm['sigmas'])
            body += WARM_TAIL.format(ep=arm['epochs'])
            r = write_if_changed(os.path.join(CFG, warm + '.yaml'), body)
            n_written += r == 'write'
            n_skipped += r == 'skip'
            entries[warm] = f'{group}/pretrain/s{i:02d}'

            ft = f'xc{i}_ft_235UALL_{key}_{SUFFIX}'
            r = write_if_changed(
                os.path.join(CFG, ft + '.yaml'),
                FT_TMPL.format(name=ft, seed=i, warm=warm, key=key,
                               desc=arm['desc'], pat=FT_PATIENCE))
            n_written += r == 'write'
            n_skipped += r == 'skip'
            entries[ft] = f'{group}/ft/s{i:02d}'

        ename = f'xc_ens_seed_{key}_{SUFFIX}'
        members = '\n'.join(f'    - xc{i}_ft_235UALL_{key}_{SUFFIX}' for i in range(1, N_SEEDS + 1))
        r = write_if_changed(
            os.path.join(CFG, ename + '.yaml'),
            ENS_TMPL.format(name=ename, key=key, desc=arm['desc'], members=members))
        n_written += r == 'write'
        n_skipped += r == 'skip'
        entries[ename] = f'{group}/ens'

    n_reg = merge_registry(entries)
    print(f'xc-dnp 配置生成完成：写入 {n_written}，跳过(内容一致) {n_skipped}')
    for arm in ARMS:
        print(f"  {arm['key']:16s} epochs={arm['epochs']:>2}  augment={'on ' if arm['augment'] else 'off'}"
              f"  copies={arm['copies']}  sigmas={arm['sigmas']}")
    print(f'  ft patience = {FT_PATIENCE}')
    print(f'  输出分组 : output/xc_{{dup_noise5,dup_nonoise5,nodup_nonoise20}}_dnp/{{pretrain,ft}}/s01..s10 + ens')
    print(f'  注册表   : {n_reg} 条（本族新增/更新 {len(entries)} 条）')


if __name__ == '__main__':
    main()
