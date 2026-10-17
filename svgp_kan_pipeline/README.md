# svgp_kan_pipeline/ — BKAN（SVGP-KAN）pipeline

用 **SVGP-KAN**（Sparse Variational Gaussian Process KAN）替代 pykan，学习核裂变产额映射，
并给出**有原则的不确定性（μ, σ）**。

## 这是什么 / 不是什么

- **是**：`kan_pipeline/`（pykan）那条线的替代主线，配置驱动、输出独立在 `svgp_kan_pipeline/output/`。
- **不是**：`kan_pipeline/` 的补丁。两套互相独立，`kan_pipeline/` **冻结保留**作为肉眼对照的参考。
- **比较方式 = 肉眼看 `yield_vs_A.png` / `yield_vs_Z.png`**，不比 R²/RMSE。

## 库来源（vendored）

源码在 `svgp_kan_pipeline/vendor/`，取自 GitHub 镜像（`gh-proxy.com`），
`svgp-kan @ main`，zip 快照日期 2026-04-20。

- 该库**未发布到 PyPI**，所以 vendor 进来以保证离线可复现、可打补丁。
- 依赖极轻：`torch>=2.0.0, numpy, matplotlib, scikit-learn`，与 `fpy_kan` 兼容。
- `svgp_kan_pipeline/src/_vendor.py` 负责把它加入 `sys.path`，**不需要 `pip install`**。

## 快速开始

```bash
source /d/ProgramData/anaconda3/etc/profile.d/conda.sh && conda activate fpy_kan

# 阶段 0：验库（必做）
cd svgp_kan_pipeline/vendor && PYTHONPATH="$PWD" python -u examples/Basic_Sci_Discovery_Examples/simple_discovery.py

# 阶段 1：数据层等价性校验（移植是否与旧真源逐位一致）
python -u svgp_kan_pipeline/src/check_equivalence.py --config svgp_kan_pipeline/configs/gef_log.yaml

# 阶段 1-4：跑一个变体
python -u svgp_kan_pipeline/src/01_preprocess.py --config svgp_kan_pipeline/configs/<variant>.yaml
python -u svgp_kan_pipeline/src/02_train.py      --config svgp_kan_pipeline/configs/<variant>.yaml
python -u svgp_kan_pipeline/src/03_plots.py      --config svgp_kan_pipeline/configs/<variant>.yaml   # ★ MVP：两张图
python -u svgp_kan_pipeline/src/04_uq.py         --config svgp_kan_pipeline/configs/<variant>.yaml   # UQ 标定

# 断点续训 / 冒烟
python -u svgp_kan_pipeline/src/02_train.py --config <cfg> --resume
python -u svgp_kan_pipeline/src/02_train.py --config <cfg> --epochs 10 --warmup-epochs 5

# 串行跑批（离线无人值守）
python -u svgp_kan_pipeline/src/run_sweep.py                       # 读 configs/sweep_list.txt
python -u svgp_kan_pipeline/src/run_sweep.py --configs a.yaml b.yaml
```

`-u` 必须加（否则 stdout 缓冲，进程被杀会丢整段日志）。

### 无人值守跑批：必须脱离 CLI 会话

用 agent 的 `run_in_background` 启动的进程**会随 CLI 会话结束被杀**（2026-09-27 实测：一个
2000 轮训练在会话关闭时于第 50 轮被静默终止，日志干净截断、无 traceback，且因未到首次
`checkpoint_every` 而没有留下任何 checkpoint）。要长跑必须让进程挂在**系统服务**下：

```powershell
schtasks /create /tn bkan_sweep /tr "F:\...\bkan\run_sweep.bat" /sc once /st 23:59 /f
schtasks /run /tn bkan_sweep
# 确认脱离：python.exe 的父链应到 svchost.exe / services.exe，而非本会话
```

- `Invoke-CimMethod Win32_Process Create` 在本机被安全策略封，`schtasks` 是可用路径。
- **笔记本坑**：新任务默认 `DisallowStartIfOnBatteries=True`，**用电池时任务静默不启动**
  （任务显示"上次结果 0"但进程根本没起来）。先确认已插电：
  `(Get-CimInstance Win32_Battery).BatteryStatus`（2 = 交流电）。
- `run_sweep.py` 对 02 恒传 `--resume`，所以重触发同一个任务会**续跑**而非重头再来。

## 目录

```
svgp_kan_pipeline/
├── src/
│   ├── _vendor.py            # sys.path shim
│   ├── data.py               # 数据/目标/σ 层（移植自 kan_pipeline/src/common.py）
│   ├── model.py              # GPKAN + 可学噪声 AuxNoise 的**共享**构造（训练/评估同一套）
│   ├── check_equivalence.py  # 与旧真源的逐位等价性断言
│   ├── 01_preprocess.py      # → svgp_kan_pipeline/output/<variant>/data/preprocessed_<variant>.pkl
│   ├── 02_train.py           # GPKAN + 手写循环（两段式 warm-up / pruning；支持 --resume）
│   ├── 03_plots.py           # ★ yield_vs_A / yield_vs_Z（可比性关键）
│   ├── 04_uq.py              # 覆盖率 / ρ(σ,|err|) / 标准化残差
│   └── run_sweep.py          # 串行跑多个变体（无人值守；每阶段单独记日志）
├── run_sweep.bat             # 计划任务入口（脱离 CLI 会话运行）
├── configs/                  # base.yaml 为根；子配置用 inherit
├── output/                   # 产物（已 gitignore）
└── vendor/                   # svgp-kan 源码（进 git）
```

## 关键设计（已定）

1. **损失用库自带的 `gaussian_nll_loss`**（= 论文 Eq.(2)，含 log 项），总方差 = `f_var + σ_i²`。
   > **不要**裸写 χ²（论文 Eq.(4)）：若噪声可学，裸 χ² 会让它单调发散到 ∞。
   > 库的损失带 log 项，正好是 Eq.(2)。
2. **σ_i 逐点已知**，来自数据第 5 列（第 5 列 / 第 4 列换算到 log 空间），**不参与学习**。
3. **总方差 = `f_var + σ_i² + δ_i²`**，预测标准差 = √(总方差)。
   - `σ_i` **固定**、逐点、来自数据第 5 列（**已知**实验误差）。
   - `δ_i` **可学**、由 `noise.mode` 决定：`none`（基线，δ²≡0）/ `scalar`（一个全局标量，
     即"GEF 话语权"旋钮）/ `point`（由输入经小 MLP 预测逐点 δ²，异方差）。
   - `03_plots` / `04_uq` 会从 checkpoint 里重建同一个 δ（`src/model.py` 的 `restore_noise`），
     所以 σ 带与覆盖率都含 δ，与训练时的模型信念一致。
4. **目标空间用 `log`**（σ 与产额同量级 ⇒ raw 空间下 1/σ²∝1/y²，低产区权重可高出许多个数量级）。
5. **`Yield==0` 的行**（GEF 878 / 235UALL 472）σ 未定义，`sigma.zero_yield: one` 给 σ_ln = 1.0
   （= "相对不确定度 100%"），**保留行**以免改变样本数。
6. **raw 空间的 σ 是"乘"不是"除"**：`yield_scaler` 是 `MinMaxScaler`，其 `scale_ = 1/range`，
   语义与 `StandardScaler` 的 `scale_(=std)` 相反，所以 `σ_y = σ_Y × scale_`。
   （写成 `/scale` 会让 σ 偏大约 42 倍。2026-10-12 修正。）
   raw 空间下无信息行（`Yield<=0` 或 `Error<=0`）σ 置 1.0（= 整个取值范围）。

### 变体

| 变体 | 空间 | δ | 用途 |
|---|---|---|---|
| `bkan_gef_isomer` | log | none | 基线 / 对照 |
| `bkan_gef_isomer_dscalar` | log | scalar | δ 能否作为"GEF 话语权"旋钮 |
| `bkan_gef_isomer_dpoint` | log | point | 异方差 δ 是否优于标量 |
| `bkan_gef_isomer_raw` | **raw** | none | 不用 log 改用原始空间会怎样（**预期失败**）|

`configs/sweep_list.txt` 是串行跑批的清单；`configs/_smoke_*.yaml` 是冒烟专用（继承正式配置、
只换变体名，避免污染正式输出）。

## 可比性约定（照抄 `kan_pipeline/src/04_energy_dep.py`）

换掉这个，图就不能并排比：

- 参考核素 = `235UALL.csv` **前 1032 行**（`04:218-220`，与外部 04g/04i 逐点一致）
- 能量网格 `[0,14]` 步长 1，用 `data/standard_scalerE.pkl` 归一化
- 特征拼接顺序按 config 的 `features`
- 按 `(A,E)` / `(Z,E)` **求和**聚合
- 画图：每 E 一条线、每 3 条标 legend

## 已核实的事实

- **输入必须 ~N(0,1)**：库的诱导点固定在 `[-1.5,1.5]` 且 `forward()` 不做归一化。
  本项目的 Z/A/E/delta_np 已标准化，天然兼容。
- **观测噪声在库里是全局标量**（`likelihood_log_var`），所以逐点 σ 要自己加在似然里。
- **KL 量级**：初始化时约 5000（M=16）~ 29000（M=64），**训练中迅速降到 ~20-30**。
  因此库默认的 `kl_weight=0.01` 可用（官方 examples 也是这个值），不必按 1/N 缩放。
- **官方 example 实测**（CPU）：600 点、2000 轮约 2m25s，NLL 收敛到 −2.32。

## 参照文献

`references/` 里有导师（裴俊琛）组的 BNN 裂变产额论文，含本项目 χ² 形式的确切出处
（arXiv:2607.04148 Eq.2/Eq.4）。**注意其 Eq.(2) 含 log 项、Eq.(4) 不含，二者矛盾** ——
需向学长确认实际实现用哪个；我们这边必须用 Eq.(2)。

另注意：裴组的 `E` 是**激发能** `e_n + S_n`，本项目用的是**入射能 E**，
差一个中子分离能常数——并排比图时别直接对着 E 轴比。
