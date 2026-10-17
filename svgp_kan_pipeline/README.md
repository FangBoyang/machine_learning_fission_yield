# svgp_kan_pipeline/ — SVGP-KAN 路线（已废弃，FROZEN）

> ## ⛔ 此路线已判死，不再使用（2026-10-13）
>
> **结论：SVGP-KAN 被肉眼判据否决，全部 12 个变体训练完成并归档，勿再投入时间。**
>
> - **失败方式**：`yield_vs_A/Z.png` 上均值曲线满是高频锯齿和虚假尖峰（重峰区一排梳齿、
>   A~148 冲到 1.1 的假峰），不确定带盖住半个图。对比 pykan 同数据曲线（光滑双峰）差距决定性。
> - **根因在架构本身**：用 RBF-GP 边替换 pykan 的三次样条，诱导点摆放导致函数在点间震荡。
>   最强努力（双隐层 [4,16,16,1]、M=16、336 条 GP 边、训练 1775/2000 轮）也无改善——
>   深度和训练时长都排除了，是 RBF-GP 边表达光滑样条曲线这件事本身不行。
> - **唯一活下来的遗产**：UQ 机制（ρ(σ,|err|)=0.76、2σ 校准误差 1.38pp）证明
>   "GP/贝叶斯方差当不确定度"可行；以及 δ² 敏感区间实测（≤1e-5 灾难、≥1e-3 安全）。
> - **替代路线**：**MCMC-BAKAN**（路线一）——完整保留 pykan 已验证的样条架构
>   （R²=0.99、曲线光滑），只把推断换成 MCMC/贝叶斯线性回归，从 `kan_pipeline/` 的
>   MAP checkpoint 热启动。裴组 2021/2022/2026 论文原文确认其推断方法即 MCMC。
>
> 本目录**冻结保留**：代码、配置、12 个变体的产出（`output/`）和 vendor 库原样留档，
> 作为"为什么不走 VI-GP 路线"的完整证据链。下文所有内容均为历史记录，按当时语境阅读。

---

## 历史记录：当初的设计文档

用 **SVGP-KAN**（Sparse Variational Gaussian Process KAN）替代 pykan，学习核裂变产额映射，
并给出**有原则的不确定性（μ, σ）**。

## 这是什么 / 不是什么

- ~~**是**：`kan_pipeline/`（pykan）那条线的替代主线~~（已废弃，见顶部）
- **现在**：失败实验的归档。与 `kan_pipeline/` 互相独立，后者是活跃主线。
- **比较方式 = 肉眼看 `yield_vs_A.png` / `yield_vs_Z.png`**，不比 R²/RMSE
  （这条判据正是它被否决的方式）。

## 库来源（vendored）

源码在 `svgp_kan_pipeline/vendor/`，取自 GitHub 镜像（`gh-proxy.com`），
`svgp-kan @ main`，zip 快照日期 2026-04-20。

- 该库**未发布到 PyPI**，所以 vendor 进来以保证离线可复现、可打补丁。
- 依赖极轻：`torch>=2.0.0, numpy, matplotlib, scikit-learn`，与 `fpy_kan` 兼容。
- `svgp_kan_pipeline/src/_vendor.py` 负责把它加入 `sys.path`，**不需要 `pip install`**。

## 快速开始（仅复现历史实验时使用）

```bash
source /d/ProgramData/anaconda3/etc/profile.d/conda.sh && conda activate fpy_kan

# 阶段 1：数据层等价性校验
python -u svgp_kan_pipeline/src/check_equivalence.py --config svgp_kan_pipeline/configs/gef_log.yaml

# 阶段 1-4：跑一个变体
python -u svgp_kan_pipeline/src/01_preprocess.py --config svgp_kan_pipeline/configs/<variant>.yaml
python -u svgp_kan_pipeline/src/02_train.py      --config svgp_kan_pipeline/configs/<variant>.yaml
python -u svgp_kan_pipeline/src/03_plots.py      --config svgp_kan_pipeline/configs/<variant>.yaml   # ★ 两张图
python -u svgp_kan_pipeline/src/04_uq.py         --config svgp_kan_pipeline/configs/<variant>.yaml   # UQ 标定

# 断点续训 / 冒烟
python -u svgp_kan_pipeline/src/02_train.py --config <cfg> --resume
```

`-u` 必须加（否则 stdout 缓冲，进程被杀会丢整段日志）。

### 无人值守跑批的教训（对后续路线仍有效）

用 agent 的 `run_in_background` 启动的进程**会随 CLI 会话结束被杀**（2026-09-27 实测：一个
2000 轮训练在会话关闭时于第 50 轮被静默终止，日志干净截断、无 traceback，且因未到首次
`checkpoint_every` 而没有留下任何 checkpoint）。要长跑必须让进程挂在**系统服务**下：

```powershell
schtasks /create /tn svgp_sweep /tr "F:\...\svgp_kan_pipeline\run_sweep.bat" /sc once /st 23:59 /f
schtasks /run /tn svgp_sweep
```

- `Invoke-CimMethod Win32_Process Create` 在本机被安全策略封，`schtasks` 是可用路径。
- **笔记本坑**：新任务默认 `DisallowStartIfOnBatteries=True`，**用电池时任务静默不启动**。
  先确认已插电：`(Get-CimInstance Win32_Battery).BatteryStatus`（2 = 交流电）。
- **计划任务环境差异**：任务环境下 Python stdout 编码是 GBK，print 里的 `δ²`/`w̄` 等字符
  会 `UnicodeEncodeError` 秒杀——print 一律纯 ASCII 或给子进程强制 `PYTHONIOENCODING=utf-8`
  （2026-10-13 实测，12 个训练同时死于 Epoch 1 后）。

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
├── output/                   # 产物（已 gitignore；12 个变体完整产出在此）
└── vendor/                   # svgp-kan 源码（进 git）
```

## 关键设计（历史，含仍可复用的结论）

1. **损失用库自带的 `gaussian_nll_loss`**（= 论文 Eq.(2)，含 log 项），总方差 = `f_var + σ_i²`。
   > **不要**裸写 χ²（论文 Eq.(4)）：若噪声可学，裸 χ² 会让它单调发散到 ∞。
   > 库的损失带 log 项，正好是 Eq.(2)。
   > **（对 MCMC 路线仍有效：似然必须含 log 项。）**
2. **σ_i 逐点已知**，来自数据第 5 列，**不参与学习**。
3. **总方差 = `f_var + σ_i² + δ_i²`**，预测标准差 = √(总方差)。
   - `δ_i` 可学模式：`none` / `scalar`（全局标量）/ `point`（小 MLP 逐点预测）。
   - **实测结论（供 MCMC 参考）**：δ² 固定扫描在 GEF 上 δ²≤1e-5 灾难、≥1e-3 安全；
     可学 δ 需加下限（1e-8）防崩塌。
4. **目标空间**：设计时选 log，后来切到 raw（修正 σ 后）。
   **（MCMC 路线已定 raw 空间 + 幂变换待复照，见 kan_pipeline 的 y/z 族实验。）**
5. **`Yield==0` 的行**（GEF 878 / 235UALL 472）σ 未定义，置一个噪声底并**保留行**以免改变样本数。
6. **raw 空间的 σ 是"乘"不是"除"**：`yield_scaler` 是 `MinMaxScaler`，其 `scale_ = 1/range`，
   语义与 `StandardScaler` 的 `scale_(=std)` 相反，所以 `σ_y = σ_Y × scale_`。
   （写成 `/scale` 会让 σ 偏大约 42 倍。2026-10-12 修正。**（此坑对任何后续路线都有效。）**）

### 已训完的 12 个变体（全部完成，产出在 output/）

基线、δ²=1e-1~1e-6 六档、dpoint/dscalar（可学 δ）、nodnp（无 delta_np）、s2、
2h（双隐层 [4,16,16,1]，论文最优形状，训练至 1775/2000 轮人工早停）。
指标与曲线详见 `output/<variant>/`；尸检结论见顶部。

## 已核实的事实（仍是有效知识）

- **输入必须 ~N(0,1)**：库的诱导点固定在 `[-1.5,1.5]` 且 `forward()` 不做归一化。
  本项目的 Z/A/E/delta_np 已标准化，天然兼容。
- **观测噪声在库里是全局标量**（`likelihood_log_var`），所以逐点 σ 要自己加在似然里。
- **KL 量级**：初始化时约 5000（M=16）~ 29000（M=64），**训练中迅速降到 ~20-30**。
  因此库默认的 `kl_weight=0.01` 可用（官方 examples 也是这个值），不必按 1/N 缩放。
- **官方 example 实测**（CPU）：600 点、2000 轮约 2m25s，NLL 收敛到 −2.32。

## 参照文献

`references/` 里有导师（裴俊琛）组的 BNN 裂变产额论文。**2026-10-13 已用 pdftotext 逐篇核实：
三篇（2021 PRC 104,064608 / 2022 PRC 106,L021304 / 2026 arXiv:2607.04148）推断方法均为
Markov Chain Monte Carlo**——这正是 MCMC-BAKAN 替代路线的文献依据。其 Eq.(2) 含 log 项、
Eq.(4) 不含，二者矛盾；实测上 log 项必须保留（防可学 δ 发散）。

另注意：裴组的 `E` 是**激发能** `e_n + S_n`，本项目用的是**入射能 E**，
差一个中子分离能常数——并排比图时别直接对着 E 轴比。
