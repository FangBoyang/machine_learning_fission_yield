# 复现、文件索引与环境

从 `kan/START_HERE.md` 开始；命令均在解压后的kan根目录执行。本机是Conda prefix：`.venv/python.exe`，不在Scripts下。ZIP不包含环境。

## 最小复算（不训练）

新Windows环境示例：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6
.\.venv\Scripts\python.exe tools/verify_bundle.py
.\.venv\Scripts\python.exe tools/verify_current_handoff.py
```

Linux/macOS用 `python3.12 -m venv .venv`，解释器改为 `.venv/bin/python`。清单校验仅需标准库；六个代表模型复算只需NumPy，无需PyTorch或训练。本次结果见 `verification_20261028.json`。

直接调用48版：

```python
from pathlib import Path
import importlib.util
import numpy as np
p = Path('pipeline/output/interpretability/jendl_z_capacity_20261025_01/bounded/models/rest001_osc04/formula_numpy.py')
spec = importlib.util.spec_from_file_location('current_formula', p)
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
print(f.yield_ze(np.array([52,52,52]), np.array([2.5300000659831888e-8, .5, 14.])))
# 约 [15.32047556, 15.52765616, 11.84387146]
rest, osc = f.components_ze(np.arange(23,72), .5)
```

公式脚本与相邻model.json须一起复制。输入可广播，不要额外裁剪/归一化。

## 完整研究环境

本机Python3.12.15、NumPy2.2.6、SciPy1.18.1、torch2.6.0+cpu、pykan0.2.8。完整快照见 `environment_20261028.json`。重建示例（python替换成新环境解释器）：

```console
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r pipeline/requirements-analysis-lock.txt
python -m pip check
python -m unittest discover -s pipeline/tests -p test_jendl_basis_release.py -v
python -m unittest discover -s pipeline/tests -p test_direct_grouped_refinement.py -v
```

本次没有在全新环境联网安装；平台兼容性以安装结果为准。PDF重建额外需reportlab及中文字体，与推理无关。当前模型不需重跑历史主训练入口。

## 当前代码与数据

|内容|路径（项目根目录下）|
|---|---|
|原始表与缩放器|`data/`|
|441点源聚合表，已恢复尺度|`pipeline/output/interpretability/direct_grouped_selection_20261023_01/source.csv`|
|147点目标表，已恢复尺度|`pipeline/output/interpretability/jendl_z_capacity_20261025_01/target.csv`|
|符号原子/表达式树|`pipeline/src/interpretability/product_symbolic.py`|
|源选式与迁移任务|`pipeline/src/interpretability/direct_grouped_selection.py`|
|当前分组、线性求解、约束、连续E极值|`pipeline/src/interpretability/direct_grouped_refinement.py`|
|36权重等Z方向释放|`tools/optimize_jendl_basis_release.py`|
|435个Z空间扫描|`tools/expand_jendl_z_capacity.py`|
|非负及旧负尾下界各21对照|`tools/constrain_jendl_z_capacity.py`、`tools/bounded_jendl_z_capacity.py`|
|报告、图、导出和核验|`tools/report_jendl_z_capacity.py`|
|本次只读复核|`tools/verify_current_handoff.py`|

令R=`pipeline/output/interpretability/jendl_z_capacity_20261025_01/`：

|模型|R下的model.json|
|---|---|
|48暂定拟合候选|`bounded/models/rest001_osc04/model.json`|
|42紧凑候选|`bounded/models/rest000_osc02/model.json`|
|42非负对照|`positive/models/rest000_osc02/model.json`|
|36旧版|`models/rest000_osc00/model.json`|
|66全展开|`models/rest068_osc04/model.json`|

相邻文件包含公式及拟合信息。R下protocol/completion记录协议与状态；report/recommendation.json是事后选择；report/validation.json是10-25历史核验；report下anchor_predictions与energy_predictions CSV可直接画图。

## 新实验与历史

研究工具有固定OUT目录，部分`mkdir(exist_ok=False)`防覆盖，部分报告工具会重写报告。不要直接重跑并删除旧目录；复制后改新run-id，或先增加输出目录参数，再按PLAN登记协议。保留失败与未收敛结果。

README、HANDOFF、NEXT_AGENT_PROMPT保留历次纠正，以本次START_HERE为当前入口。不要恢复已废止的显式奇偶输入、输出平方或历史拆分，除非明确作为新对照。

## 打包完整性

`tools/package_handoff.py`保留原始相对路径，包含代码、配置、数据、全部研究结果和此次文档；排除.venv、.cache、字节码及exports。ZIP内BUNDLE_MANIFEST.json逐文件记录SHA256，ZIP旁附.zip.sha256；打包后逐文件回读验证。历史约4.1GB未压缩，主要是模型和预测结果。
