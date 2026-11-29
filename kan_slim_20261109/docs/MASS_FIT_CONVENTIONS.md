# 质量产额拟合工程规范

版本：2026-11-29。适用于 \(Y(A,E)\) 与 \(Y(A,Z,E)\) 的全部变体。

## 1. 硬约束

- 输入只能是 `(Z,A,E)` 或 `(Z,A,E,delta_np)`。A/Z 的函数只能出现在输出侧模型，不得做成输入特征。
- 两阶段顺序固定：先用 GEF 冻结形状，再用 235UALL 只调幅度。源侧不得使用目标标签。
- 每个运行目录新建，不覆盖、不删除已有结果。失败结果也保留。
- 模型输出为 identity 的百分产额；不在模型内做事后裁剪、平方、归一化或 scaler。
- 所有数据、协议、源模型、目标表必须有 SHA256；独立 `formula_numpy.py` 复算误差 `<1e-8`。
- 运行环境：`fpy_kan`，`-u`，BLAS 线程数为 1，固定 seed 和 float64。

## 2. 数据

固定使用：

| 用途 | 文件 | 说明 |
|---|---|---|
| 源 | `data/GEF_isomer_merged.csv` | 9 个能量，每能量 1037 个核素，`Z,A,State,Yield,Error` |
| 目标 | `data/235UALL.csv` | 主能量 0、0.5、14 MeV；其余能量点数过少，只作诊断 |

### 2.1 规范化

```text
GEF:  E = 70*State - 14
      Z = 23 + (Z_norm+0.9)*48/1.8
      A = 64 + (A_norm+0.9)*108/1.8
      Yield_percent = Yield * 6.476333333333334

235UALL: E = 70*E_norm - 14
         Z、A 同上
         Yield_percent = Yield * 6.476333333333334
```

`235UALL` 同一 `(E,Z,A)` 有多行：按 `(E,Z,A)` 取 `Yield` 均值、`Error` 均值，记录重复行数；**不得直接求和**。只保留三个主能量；取三能量共同 support（1032 个核素）。GEF 与目标共同 support 也是这 1032 个核素，源形状只在交集上转移。

### 2.2 数据规则

- 不得把缺失当零补齐；不得跨不同 support 求边际。
- `Y(A,E)` 由 `Y(A,Z,E)` 对 observed Z 求和，记录 `n_Z(A)`；目标总量只作诊断，不默认强制为 200（235UALL 在 0.5/14 MeV 约 200，0 MeV 约 203.5）。
- 高产额 mask 在协议中冻结，例如 `Y >= 0.01*max_A Y`；同时报告 0.003 和 0.03 的敏感性，不得用结果反调阈值。
- 目标只有三个能量，全部用于训练；不得声称中间能量独立验证。验证用整能量留一。
- 每次运行记录 `source_support_sha256`、`target_support_sha256`、`target_nuclear_sha256`、重复行处理策略。

## 3. 目录结构

```text
kan_slim_20261109/
  docs/MASS_FIT_CONVENTIONS.md              # 本规范
  pipeline/src/mass/                        # 共用代码，所有变体共用
  pipeline/configs/mass/
    v001.yaml
    v002.yaml
  pipeline/output/interpretability/mass_20261129_01/
    data/
      source_nuclear.csv                    # GEF 规范化
      target_nuclear.csv                    # 235UALL 去重、共同 support
      source_ae.csv
      target_ae.csv
      coverage.json
    v001/
      README.md                             # 自然语言说明，必填
      config.yaml                           # 本次配置快照
      model.json
      fit_info.json
      FORMULA.txt
      formula_numpy.py
      report/                               # 图与诊断
    v002/
      ...
    comparison.csv
    registry.csv
    protocol.json
    completion.json
```

代码只放在 `pipeline/src/mass/`，变体只提供 YAML 和说明；不得为单个变体复制一份拟合脚本。

## 4. 变体命名与说明

- 文件夹按序号：`v001`、`v002`、`v003`……不使用缩写名。
- 每个变体目录必须有 `README.md`，用自然语言写清：
  1. 一句话目的；
  2. 坐标、数据、support、folds；
  3. 基函数（文字 + 公式）；
  4. 固定项、可训练项、约束、损失；
  5. 与父变体的唯一差异；
  6. 结果摘要与结论（可选）；
  7. 失败原因（若有）。
- `config.yaml` 必须能独立回答上述 1–5；`README.md` 是给人看的解释，不是配置的替代。
- 变体目录只追加，不改写历史；要改就新建下一个序号。

## 5. 配置驱动

统一 runner 读取 YAML，输出同一套产物。配置字段至少：

```yaml
id: v001
parent: null
coordinates: [E, A]          # 2D 时 [E, Z, A]
data:
  source: data/source_nuclear.csv
  target: data/target_nuclear.csv
  support: common
basis:
  background: {type: smooth_gef, sigma_A: 5}
  fine: {type: rank1_svd}
  regions: [L, V, H]
  energy_modes: [1, E/14, exp(-kE)]
train:
  source_folds: [full, holdout_e01, ...]
  target_weights: [aL, aV, aH, b]
constraints:
  positivity: false          # p0/p1
  anchor_totals: false       # 目标不完整时默认 false
  smooth: 1e-6
loss:
  type: mse
  mask: high_yield
seed: 20261129
```

所有变体共用 `DesignSpec` 接口：`coordinates`、`support`、`design()`、`predict()`、`components()`、`basis_spec`、`constraints`。求解器、约束、报告、导出不得按变体分叉。

## 6. 模型产物

| 文件 | 必含内容 |
|---|---|
| `model.json` | `format`, `output=identity`, `coordinates`, `domain`, `basis_spec`, `source_digest`, `target_sha256`, `support_sha256`, `weights`, `weight_layout`, `constraints` |
| `fit_info.json` | `success`, `rmse`, `per_energy_rmse`, `rmse_high`, `min_yield`, `min_yield_A`, `min_yield_E`, `negative_mass`, `total_min/max`, `anchor_total_error`, `kkt`/`duality_gap`, `rank`, `dense_rank`, `invisible`, `n_parameters`, `replay_error`, `constraint_trace` |
| `FORMULA.txt` | 人读公式；首次出现的符号给定义 |
| `formula_numpy.py` | 不依赖管线即可复算；2D 另给 `marginal_a`、`marginal_z`、`conditional_z_given_a` |

导出后必须在稠密网格上复算：`max|formula - model| < 1e-8`。

## 7. 两阶段与评估

- **Stage S（GEF）**：整能量留出折（`full + holdout_e01...`）；只用 GEF 选基函数、宽度、秩、能量模态；目标标签 0 次访问；选中后写 `selection.json` 和 `selection_sha256`，冻结。
- **Stage T（235UALL）**：只改 `weights`；形状、中心、宽度、秩全部冻结；三个锚点全部训练。
- 约束按变体声明：`p0` 不加非负；`p1` 整数 `A×E` 网格 `Y>=0`；`tot` 仅在目标完整时启用；`s` 为能量方向二阶差分平滑。
- 硬门槛：support/hash 一致、有限值、`replay<1e-8`、KKT 或对偶间隙达标、声明 `tot` 时总量误差 `<1e-6`、声明 `p1` 时最小值 `>=-2e-9`。
- 软选择：高产额 RMSE → 全 support RMSE → 负质量 → 参数个数/可识别秩 → 残差是否落在已知结构；不得只看训练 RMSE。
- 所有结果写入 `comparison.csv`；变体状态与路径追加到 `registry.csv`。

## 8. 2D 专项

- 坐标 `(E,Z,A)`，support 为三能量共同 1032 个核素。
- 2D 模型必须由同一个对象同时给出 `Y(A,Z,E)`、`Y(A,E)`、`Y(Z,E)`；不得把两个独立 1D 模型相乘拼成 2D。
- 奇偶项只允许作为输出侧 `basis_spec.z_parity`，在 GEF 上冻结；不得作为输入特征。
- 必须报告 `marginal_a_rmse`、`marginal_z_rmse`、`z_parity_amp`、`a_parity_amp`、`cond_z_slope`；边际不合格的 2D 模型不进入 Pareto。
- 目标验证：整能量留一 + A 连续块留出 + Z 连续块留出；禁止随机按行划分。

## 9. 变体波次

```text
W0  数据规范、support/总量/重复行检查                 0 个模型
W1  3 个基线：全局缩放 / 三区域缩放 / 加秩一细结构    3 个
W2  A 基函数 × 能量基 × 约束的小网格                 10–15 个
W3  2D 条件电荷模型（带/不带 Z 奇偶）                8–12 个
W4  折、种子、扰动、鲁棒性                            5–10 个
```

每个 wave 新建一个 run 根目录；一次只改一个因素，或预先登记因子网格；失败也写 registry，不删除。

## 10. 当前阻塞项

- `235UALL.csv` 的重复行与 support 规则必须先固定并写入 `coverage.json`。
- `target_nuclear.csv` 必须由 `235UALL.csv` 按第 2 节生成；生成脚本和 SHA256 必须可追溯。
- 在数据 hash、support、重复行策略确认前，不开始 W1 拟合。
