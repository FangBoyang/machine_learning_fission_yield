"""生成 xc 族配置：三臂拆解「重复采样 vs 加噪」，并把预训练预算压到与原始数据同步数。

目的
----
xa/xb 把「重加权」和「噪声」绑在一起，只能整体判断（−0.006）。xc 用三个臂分开：

  臂A  dup_noise5        有复制 + 有噪声，5 轮   （= xb 的配方，但只训 5 轮）
  臂B  dup_nonoise5      有复制 + 无噪声，5 轮
  臂C  nodup_nonoise20   无复制 + 无噪声，20 轮  （原始 9333 行）

步数对齐（batch=512 不变，所以按更新步数对齐而不是轮数）：
  增广数据 37693 行 -> 74 step/epoch，5 轮  = 370 step，行访问 188,465
  原始数据  9333 行 -> 19 step/epoch，20 轮 = 380 step，行访问 186,660
  两者差 <3%（step）/ <1%（行访问）。

可分解的三个对照：
  B − C = 纯重加权（复制带来 1:6:10 权重，无噪声干扰）
  A − B = 纯噪声（同一份增广数据、同一步数，只有标签有没有噪）
  A − C = 整套增广的净效应

配方（与 xa/xb 逐字一致，除臂间差异）
------------------------------------
  quantile_edges = [0.5, 0.9]
  n_copies       = [0, 5, 10]
  rel_sigma      = [0, 0.05, 0.10]（A）/ [0,0,0]（B）
  噪声加在原始产额空间，固定 replica（预处理好写入 pkl，训练时不重抽）

ft 统一 patience=30（省时）：best 历来落在 19–36，且 kan_best 在改善时即时落盘，
故 patience 只影响何时停、不影响取到的权重。

关键陷阱（已规避）
--------------
1. augment 只写在预训练配置里；finetune 继承 w1_ft（链上无 augment），235UALL 保持干净，
   同时避开 augment_yield_noise 对 split.mode=held_out 的主动 raise。
2. 臂C 不写 augment 块（默认 enabled=False）——写 enabled:false 也可以，但省略更干净，
   且与 w1_gef 的既有写法一致。
3. w 族只有 seed 1..6，故 10 个 seed 统一继承 w1_*，用 model.seed 覆盖。
4. 5 轮也能正常产出 kan_best（02_train 在 monitor 改善时立即保存，与 checkpoint_every 无关）。

幂等：内容一致则跳过。
"""
import json
import os

PIPE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(PIPE, 'configs')
REGISTRY = os.path.join(CFG, 'variant_groups.json')

N_SEEDS = 10
FT_PATIENCE = 30

ARMS = [
    dict(key='dup_noise5', group='xc_dup_noise5', augment=True,
         copies='[0, 5, 10]', sigmas='[0.0, 0.05, 0.10]', epochs=5,
         desc='有复制(n_copies=0/5/10)+有噪声(5%/10%)，5轮'),
    dict(key='dup_nonoise5', group='xc_dup_nonoise5', augment=True,
         copies='[0, 5, 10]', sigmas='[0.0, 0.0, 0.0]', epochs=5,
         desc='有复制(n_copies=0/5/10)+无噪声(rel_sigma全0)，5轮'),
    dict(key='nodup_nonoise20', group='xc_nodup_nonoise20', augment=False,
         copies=None, sigmas=None, epochs=20,
         desc='无复制+无噪声(原始9333行)，20轮'),
]


WARM_HEAD = '''# xc 族预训练（{key}）：{desc}
#
# 基座 = w1_gef_isomer；与它的差异仅两处：
#   1) data.augment（本臂：{aug_state}）
#   2) train.epochs {ep}（配 patience 200 > epochs，跑满预算、不早停）
# 步数对齐：增广 74 step/epoch、原始 19 step/epoch；5x74=370 ≈ 20x19=380。
inherit: w1_gef_isomer.yaml

experiment:
  name: {name}
  description: "{desc}；基座 w1_gef（[16,16]/grid15/k3, p=0.35, 3特征无dnp），epochs={ep}，seed={seed}"

model:
  seed: {seed}
'''

WARM_AUG = '''
data:
  augment:
    enabled: true
    seed: {seed}                # 每个成员一份独立噪声实现（n_copies 累积确定性，仅噪声不同）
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


FT_TMPL = '''# xc 族 finetune（{key}）：235UALL，初始化自 {warm}
#
# 继承 w1_ft_235UALL_power（链上无 augment），235UALL 不加噪/不复制。
# 与 xb 的 ft 差异仅 patience 200 -> 30（省时；kan_best 改善即落盘，取权重不受影响）。
inherit: w1_ft_235UALL_power.yaml

experiment:
  name: {name}
  description: "w1_ft 配方，warmup 换成 {warm}（{desc}），ft patience=30，seed={seed}"

model:
  seed: {seed}

finetune:
  init_from: {warm}
  reuse_scalers_from: {warm}

train:
  early_stopping:
    patience: 30
    monitor: val_loss
'''


ENS_TMPL = '''# xc 族集成（{key}）：10 个 finetune 成员的等权平均（原始产额空间）
#
# 与另两臂对照，用于「重加权 / 噪声」的分解；注意三臂的预训练预算相同（~370 step）。
inherit: w_ens_seed_p3.yaml

experiment:
  name: {name}
  description: "10 个 {key} 成员的集成（{desc}）：用于重加权/噪声分解，非候选模型。"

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

    for arm in ARMS:
        key, group = arm['key'], arm['group']
        for i in range(1, N_SEEDS + 1):
            warm = f'xc{i}_gef_isomer_{key}'
            body = WARM_HEAD.format(name=warm, key=key, desc=arm['desc'], ep=arm['epochs'],
                                    seed=i, aug_state='启用' if arm['augment'] else '不启用（原始数据）')
            if arm['augment']:
                body += WARM_AUG.format(seed=i, copies=arm['copies'], sigmas=arm['sigmas'])
            body += WARM_TAIL.format(ep=arm['epochs'])
            r = write_if_changed(os.path.join(CFG, warm + '.yaml'), body)
            n_written += r == 'write'
            n_skipped += r == 'skip'
            entries[warm] = f'{group}/pretrain/s{i:02d}'

            ft = f'xc{i}_ft_235UALL_{key}'
            r = write_if_changed(
                os.path.join(CFG, ft + '.yaml'),
                FT_TMPL.format(name=ft, seed=i, warm=warm, key=key, desc=arm['desc']))
            n_written += r == 'write'
            n_skipped += r == 'skip'
            entries[ft] = f'{group}/ft/s{i:02d}'

        ename = f'xc_ens_seed_{key}'
        members = '\n'.join(f'    - xc{i}_ft_235UALL_{key}' for i in range(1, N_SEEDS + 1))
        r = write_if_changed(
            os.path.join(CFG, ename + '.yaml'),
            ENS_TMPL.format(name=ename, key=key, desc=arm['desc'], members=members))
        n_written += r == 'write'
        n_skipped += r == 'skip'
        entries[ename] = f'{group}/ens'

    n_reg = merge_registry(entries)
    print(f'xc 族配置生成完成：写入 {n_written}，跳过(内容一致) {n_skipped}')
    for arm in ARMS:
        print(f"  {arm['key']:16s} epochs={arm['epochs']:>2}  augment={'on ' if arm['augment'] else 'off'}"
              f"  copies={arm['copies']}  sigmas={arm['sigmas']}")
    print(f'  输出分组 : output/{{xc_dup_noise5,xc_dup_nonoise5,xc_nodup_nonoise20}}/{{pretrain,ft}}/s01..s10 + ens')
    print(f'  注册表   : {n_reg} 条（本族新增/更新 {len(entries)} 条）')


if __name__ == '__main__':
    main()
