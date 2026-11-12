# 精简协作包：从这里开始

打包日期：2026-11-09。科学结果仍截至2026-10-25，汇报材料整理于10-28；本次只整理可移植入口并复核复现，没有新增研究结论。

## 本包保留什么

- 完整源代码、配置、测试与小型工具脚本，原始CSV和缩放器。
- **6个目标模型**：当前48、紧凑42、旧36、非负42，以及完整66/限制尾部66。各附模型JSON、拟合信息及独立NumPy公式。
- **8个源模型**：当前选中的GEF全量模型，以及其7个整能量留出折，可复算源RMSE和CV。
- 当前441点源表、147点目标表、必要的协议与小型比较表；六张主要结果图及SVG。
- 基线与奇偶分解汇报PDF、完整公式、讲稿、下一步计划、环境和校验记录。

历史扫描模型、旧训练检查点、重复代码快照、大型密集预测CSV均未收入。运行画图命令会重新生成需要的预测表。原论文式报告里“477模型”等数字描述原研究范围，不代表本包包含477个模型。

## 先安装，再复现

在解压后的kan根目录运行。建议新建Python3.12环境，不使用未隔离的全局环境。

仅校验清单需要Python标准库；复算保存模型只需NumPy：

```console
python tools/verify_bundle.py
python -m pip install numpy==2.2.6
python tools/current_pipeline.py verify --out output/reproduced_metrics
```

期望当前48目标训练RMSE=0.290258115；源全量RMSE=0.233142868；源CV=0.324229988。verify同时复核六个目标模型的秩、分量求和及连续E极值，不重新训练。

画图及继续拟合使用完整研究依赖：

```console
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r pipeline/requirements-analysis-lock.txt
python -m pip check
python tools/current_pipeline.py plot --out output/reproduced_figures
python tools/current_pipeline.py refit --case working48 --out output/refit_working48
```

plot仅使用本包保留的六个目标模型和小型比较表，重新生成六张图（包括06_components_48基线/奇偶分解）、锚点与密集能量预测。当前绘图字体优先使用Microsoft YaHei/SimHei；其他系统需要可用的中文字体，已有PNG/SVG可直接查看。

refit重新求解现有Z/E函数空间内的目标权重。默认完全沿用所选候选的平滑、产额下界和总量设置；仅恢复当前拟合步骤，不重新搜索历史源字典或遍历全部候选。各命令要求**新的输出目录**，不会覆盖保留模型。

## 接着做实验

例如换用新的完整电荷产额数据，或比较平滑和非负约束：

```console
python tools/current_pipeline.py refit --case working48 --target data/new_target.csv --out output/new_target_fit
python tools/current_pipeline.py refit --case working48 --smooth 0 --out output/no_smoothing
python tools/current_pipeline.py refit --case working48 --minimum-yield 0 --out output/nonnegative_trial
```

以上是可选实验示例，**不保证新约束一定收敛或性能更好**。新数据CSV需含Z,E,Yield，E在0..14 MeV内，每个能量各含整数Z=23..71一行，设计矩阵须满秩；Yield使用已经恢复上游缩放的尺度。若需要不完整Z支持、修改源形状或其他损失，应修改核心模块并另写协议。

当前代码入口为 `pipeline/src/interpretability/direct_grouped_refinement.py`，源选式为同目录 `direct_grouped_selection.py`。本包保留其全部代码依赖。其他历史run/report工具保留供开发参考，可能依赖已省略的历史输出；请使用上述current_pipeline入口开展当前复现。

## 模型及汇报入口

目标模型目录：`pipeline/output/interpretability/jendl_z_capacity_20261025_01/`；模型位置由`report/recommendation.json`记录。当前主模型为`bounded/models/rest001_osc04/`。

源目录：`pipeline/output/interpretability/direct_grouped_selection_20261023_01/source/`，每个fold只保留`z12_linear_exp_a1`。

详细公式、配图讲稿、合作计划位于`docs/handoff_20261028/`。PDF位于`output/pdf/kan_progress_20261028.pdf`，是10-28的汇报版本；其中完整历史包说明由本文的精简清单取代。旧HANDOFF/NEXT_AGENT_PROMPT是历史研究日志，仅供追溯，指向的旧输出不一定在本包。

精简包支持复算当前结果、重画六张图和固定源函数继续拟合。全部147目标点曾用于训练和选择；奇偶候选分解及中间能区曲线仍需独立验证。
