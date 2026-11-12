# Bayesian KAN（BKAN）调研 — 更新版 2026-09-18

调研目的：决定尝试 BKAN 后，找可用的论文 + 代码库，并判断哪条线最贴合本项目
（KAN 回归，输入 Z/A/E[/delta_np]，产额跨 23 个数量级，需要 UQ，CPU/暂无稳定 GPU）。

> 上一版为 2026-09-08。本次更新修正/补充了 4 处，见 §0。

---

## §0 本次更新要点（相比 09-08 版）

1. **新发现 `sungjuGit/svgp-kan`（★ 最佳候选）** —— 09-08 版**漏掉**了这条线。它是唯一
   「论文 + 可用库 + 持续维护 + 回归/UQ 原生」四者兼备的方案。见 §2、§3。
2. **DKL-KAN 代码确认未发布**：`github.com/shrenikvz/dkl-kan` → **404**（论文原文写
   "will be made available upon publication"，截至 2026-09-18 仍无）。
3. **核实 `VldMat/Bayesian-KAN`**：`bkan.py` 顶部是 `from kan import *`（依赖 pykan），
   但**基函数是自带的高斯 RBF**（`B=exp(-½((z-c)/w)²)`），**不是 pykan 的 B-spline**；
   且整体是**分类**框架（Brier/ECE/accuracy）。
4. **核实 `HuggingPhotonic/Bayesian_KAN`**：`requirements.txt` 只有
   `tqdm/numpy/matplotlib/torch` —— **完全不依赖 pykan**，自带 bspline/chebyshev/wavelet/rbf 四种基。

---

## §1 论文（四条技术线）

| # | 论文 | 方法 | 基函数 | 任务 | 对本项目 |
|---|---|---|---|---|---|
| 1 | **Hassan, Bayesian-KANs**<br>arXiv 2408.02706 (2024-08)<br>期刊版 *Physica A* 680:131041 (2025-12)<br>DOI 10.1016/j.physa.2025.131041 | SVGP 推断 + KAN | RBF 型控制点 | 分类（Pima 糖尿病、Cleveland 心脏病） | 可分离 aleatoric/epistemic；但**分类**、无代码 |
| 2 | **Giroux & Fanelli, Bayesian-(HR)-KAN**<br>arXiv 2410.01687<br>期刊版 *IOP MLST* (2025-03)<br>DOI 10.1088/2632-2153/adbeb7 | 变分推断 + 正态化流<br>（对 spline 起止点 `s,e` + 分层后验 `q(W)=∫q(W\|z)q(z)`，`r(z\|W)` 用 inverse flow） | ReLU-KAN | 回归（1D 拟合、随机 PDE） | 自称"KAN 领域首个 UQ 方法"；但作者自述**超参 finicky**，`[1,1]` 网络 10k 采样推理需 **~24 GB 显存** |
| 3 | **DKL-KAN**<br>arXiv 2407.21176 (Zinage et al.) | KAN 当特征提取器 + **GP 作最后一层**，联合优化边际似然；KISS-GP 加速 | Efficient-KAN(Blealtan) | 回归（UCI，n=1066~53.5k） | **少样本(n 小)时优于 DKL-MLP**；给协方差、逐点噪声、标定易。**但代码未发布** |
| 4 | **SVGP-KAN** ★<br>arXiv 2512.00260 (建库)<br>arXiv 2512.05306 / *IOP MLST* 7(2):025042 (UQ 研究)<br>+ 流场重建应用 (2026-06) | KAN 拓扑 + **稀疏变分 GP**（M 个诱导点 + 解析矩匹配），O(N³)→O(NM²)，**准线性** | 每条边一个单变量 SVGP（RBF 核） | **回归 + UQ**（SciML：流场重建、对流扩散多步预测、OOD） | **最贴合**。见 §3 |

### 论文层面的一句话结论
- 只有 **(2) 和 (4)** 是"真·回归 + UQ"的 BKAN。
- (2) 算力奢侈且调参难；(4) 有库、可跑、且专门面 SciML。
- (1) 是分类；(3) 无代码。

---

## §2 代码库实测（2026-09-18）

| 仓库 | 最近提交 | 依赖 | 基函数 | 任务 | 推断后端 | 评价 |
|---|---|---|---|---|---|---|
| **`sungjuGit/svgp-kan`** ★ | **2026-03-16**（活跃） | **纯 torch/numpy/matplotlib**（无 pykan） | 自带 SVGP 单变量核(RBF) | **回归+UQ**（`GPKANRegressor`, `gaussian_nll_loss`） | **SVGP/ELBO** | **首选**：`pip install .`，`mu,std=model.predict(X)`，含 ARD、诱导点、CLI 示例 |
| `HuggingPhotonic/Bayesian_KAN` | 2025-11-07 | tqdm/numpy/matplotlib/torch（**无 pykan**） | bspline/chebyshev/wavelet/rbf | 回归（1D/2D 函数拟合） | **VI/Laplace/Metropolis/HMC** | 后端最全、自带 CLI+benchmark；但属光子学副产品，作者在跟训练稳定性斗争（含 `debug_vi_loss.py`/`diagnose_kl.py`） |
| `VldMat/Bayesian-KAN` | 2026-06-29 ~ 07-07 | **`from kan import *`**(pykan) + 自带 RBF 基 | 自带**高斯 RBF**（非 B-spline）+ spike-and-slab | **分类**（医学 UCI / Forest Cover） | 均值场 VI | 亮点：`FeatureRouter` 自动把 **0/1 特征**路由到 spike-and-slab；但本项目的 Z/A/E 标准化后非 0/1，router 不会触发 |
| `wmdataphys/Bayesian-HR-KAN` | — | torch | ReLU-KAN | PDE | VI+flow | 论文官方码；非 B-spline；只带 PDE notebook |
| `shrenikvz/dkl-kan` | — | — | — | — | — | **404，未发布** |

GitHub 全站 "bayesian kolmogorov" / "bayesian KAN" / "bkan" 相关专用仓库：star 数普遍 0–8，
对比 pykan 本身 2 万+ ⇒ 该方向**没有成熟基础设施**，必须"拿库改"或"自己加变分层"。

---

## §3 为什么 SVGP-KAN 最贴合本项目

1. **回归 + UQ 是它的一等公民**：`gaussian_nll_loss(mean,var,target)`，输出 `(mu,std)`。
   我们的基线 UQ 是 6-seed 集成的 σ，在高产区**低估约 2.8 倍**（1σ 覆盖率 0.35 vs 目标 0.68），
   正好拿它当对照。
2. **⚠ 修正（2026-09-18 源码核实）**：该库的观测噪声是**全局标量**，**不是逐点 σ**。
   `regressor.py` 里 `self.likelihood_log_var = nn.Parameter(torch.tensor(-2.0))`（0 维），
   损失用 `y_var = f_var + exp(likelihood_log_var)`。所以「GEF 低噪 / 235UALL 高噪设不同 σ」
   **开箱做不到**，必须自己改（把 `likelihood_log_var` 改成 [N,1] 或 GEF/235UALL 两个标量，
   NLL 用逐样本 σ）——改动约 20 行。
   其 Study A「异方差噪声标定」指的是**模型能对异方差数据给出被标定的区间**（认知部分），
   **不是**似然带逐点噪声。这条恰好可作为本项目的**改造点/论文增量**，但不算"免费午餐"。
3. **ARD + permutation importance**：能直接回答 **delta_np 到底有没有用**
   —— 对应我们 v(有 delta_np) vs w(无 delta_np) 的分歧（w 的 R² 反而更高那件事）。
4. **可扩展**：诱导点使复杂度准线性；GEF 9333 行 / 235UALL 4127 行都在轻松范围内。
5. **纯 torch**，与现有 `fpy_kan` 环境（torch 已装）不冲突，可与 pykan 并行存在，
   不需要把 01/02/03/04 全推翻。
6. **区分 aleatoric / epistemic** —— 正是裴老师说的"学界看重不确定性"的点。

### 需要注意的差异 / 风险
- **不是 pykan 的 B-spline**：它是"每条边一个单变量 SVGP（RBF 核）"的 KAN 拓扑。
  因此**不能**直接复用现有 `models/kan_*.pth`，是**新模型**（但数据/评估/画图可复用）。
- 单作者、库还很年轻（v0.3/0.4，2025-11 起）；提交记录里有
  "mean field approximation bugs"、"further fixes for mean field approximation bugs"、
  "bug fixes and strict mean field option" ⇒ **上手前应先跑通它的 `examples/` 复现**，
  确认 ELBO 实现无误再上本项目数据。
- 项目当前以 CPU 为主；SVGP 的诱导点数量 M 与 batch 会决定显存/内存开销，需实测。

---

### §3.7 源码核实的关键 API 事实（2026-09-18 读 `regressor.py`/`model.py`/`layers.py`）

- **接口**：`GPKANRegressor(hidden_layers=[in,...,1], kernel='rbf', num_inducing=20, device='cpu')`；
  `fit(X, y, epochs, lr, sparsity_weight, kl_weight, use_kl, noise_lower_bound, verbose)`；
  `predict(X, return_std=True, include_likelihood=True)` → `(mu, std)` numpy。
- **诱导点固定在 `[z_min, z_max] = [-1.5, 1.5]` 均匀初始化，且 `forward()` 不做任何输入归一化**
  （RBF 直接吃原始 x_mean）。⇒ **输入必须已在 ~N(0,1)**。本项目 Z/A/E/delta_np 已标准化，**天然兼容**；
  若喂原始 Z=92/A=235 会直接失效。可按需调 `z_min/z_max`。
- **认知/偶然不确定性可拆**：`include_likelihood=True` → `std=sqrt(f_var+obs_noise)`（总）；
  `include_likelihood=False` → `std=sqrt(f_var)`（纯 epistemic）。这是本项目 UQ 叙事的直接抓手。
- **参数账**：每个 edge 有 `z(M) + q_mu(M) + q_log_var(M) + log_scale + log_variance ≈ 3M+2` 参数；
  KAN `[4,h,1]` 有 `5h` 条 edge。故 M 是"分辨率旋钮"，与 pykan 的 grid 类似但更贵：
  `h=12, M=64` → 60 edges × 194 ≈ 11.6k 参数（≈ GEF 9333 量级）。**建议 h 取小（8~16），M 取 32~128。**
- **无 save/load 封装**，但 `regressor.model` 是 `nn.Module` → `state_dict()` 可直接用于两阶段迁移；
  `likelihood_log_var` 需单独存取。
- `explain()` / `layer.get_relevance()` 给 ARD 重要性（按输入特征）→ 可直接回答 delta_np 之争。
- `strict_mean_field` 默认 False（用 clamping 启发式）；历史多次修 mean-field bug ⇒ **先跑 examples 再上项目数据**。

## §4 建议的落地顺序

1. **先验证库**：在 `fpy_kan` 环境里 `pip install .`，跑通 `examples/` 里的回归 + UQ study，
   确认 `predict()` 的 std 可信（覆盖率/标定曲线）。
2. **最小移植**：拿现有 01 的 `preprocessed_*.pkl`（3 输入或 4 输入），
   用 `GPKANRegressor(hidden_layers=[?,?,1])` 直接训 235UALL，
   和现有 6-seed 集成基线比 **1σ/2σ 覆盖率**与**高产区 R²**。
3. **再上两阶段**：GEF 预训练 → 235UALL finetune 时，
   给两个数据集设不同似然 σ（= 第一/第二条路），观察 GEF 话语权是否被自动削弱。
4. **横向对照**：若库的 ELBO 有问题，再退到 `HuggingPhotonic/Bayesian_KAN`（bspline+VI，
   更接近 pykan 的基，且不依赖 pykan）。
5. **λ_GEF 权重扫描仍应并行做**：它给出的"GEF 该占多大权重"，正是 §3.2 里 σ_GEF 的初值。

---

## §5 参考链接

- Hassan: https://arxiv.org/abs/2408.02706 ；期刊 https://doi.org/10.1016/j.physa.2025.131041
- Bayesan-HR-KAN: https://arxiv.org/abs/2410.01687 ；码 https://github.com/wmdataphys/Bayesian-HR-KAN
- DKL-KAN: https://arxiv.org/abs/2407.21176 （**码未发布**）
- SVGP-KAN: https://arxiv.org/abs/2512.00260 ；UQ: https://arxiv.org/abs/2512.05306 ；
  IOP: https://doi.org/10.1088/2632-2153/ae5502 ；码 https://github.com/sungjuGit/svgp-kan
- HuggingPhotonic: https://github.com/HuggingPhotonic/Bayesian_KAN
- VldMat: https://github.com/VldMat/Bayesian-KAN
- 总览: https://github.com/Xatta-Trone/awesome-kan
