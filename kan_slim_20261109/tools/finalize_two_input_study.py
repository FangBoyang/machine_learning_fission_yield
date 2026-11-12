"""Finish source diagnostics, independent exports and the Chinese run report."""
from pathlib import Path
import importlib.util
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'pipeline/src'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from run_two_input_study import OUT, ARMS
from run_modified_edge_study import write_json, sha
from analyze_two_input_study import LABELS, parity_proxy


def main():
    dest = OUT/'analysis'
    font = next((p for p in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/simhei.ttf']
                 if Path(p).exists()), None)
    if font:
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    audit = json.loads((dest/'audit.json').read_text())
    assert audit['status'] == 'complete'
    log = (ROOT/'.cache/two_input_tests_20261020.log').read_text()
    assert 'Ran 128 tests' in log and log.rstrip().endswith('OK')
    independent = []
    edge_rows = []
    for seed in [1,2,3]:
        for arm in ARMS:
            folder = OUT/f'seed{seed}'/arm
            spec = importlib.util.spec_from_file_location(f'clean_s{seed}_{arm}',folder/'formula_numpy.py')
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            q = pd.read_csv(folder/'dense_predictions.csv')
            p = module.yield_ze(q.Z,q.E)
            np.testing.assert_allclose(p,q.prediction,atol=1e-8,rtol=1e-9)
            independent.append(dict(seed=seed,arm=arm,points=len(q),
                                    max_error=float(abs(p-q.prediction).max())))
        edge_rows.append(pd.read_csv(OUT/f'seed{seed}/source/compact/edge_summary.csv').assign(seed=seed))
    edges = pd.concat(edge_rows,ignore_index=True)
    edges.to_csv(dest/'selected_edge_families.csv',index=False)
    gef = pd.read_csv(OUT/'source.csv')
    source = pd.read_csv(dest/'source_dense.csv')
    summaries = pd.read_csv(dest/'summary.csv').set_index('arm')
    fit = pd.read_csv(dest/'source_fits.csv')
    chosen = json.loads((OUT/'source_selection.json').read_text())
    checks = [json.loads((OUT/f'seed{s}/source/compact/fidelity.json').read_text()) for s in [1,2,3]]
    fig,axes = plt.subplots(1,3,figsize=(16,5))
    es = sorted(gef.E.unique())
    for ax,e in zip(axes,[es[0],es[4],es[-1]]):
        g = gef[gef.E == e]
        ax.plot(g.Z,g.Yield,'ko',ms=3,label='GEF 标签',zorder=8)
        for seed in [1,2,3]:
            q = source[(source.seed==seed)&np.isclose(source.E,e,atol=1e-6)]
            ax.plot(q.Z,q.prediction,lw=1.3,label=f'仅 Z/E 源网络，种子 {seed}')
        ax.set(xlim=(32,60),xlabel='电荷数 Z',ylabel='电荷产额',
               title='近似热中子' if e<.01 else f'{e:g} MeV')
        ax.grid(alpha=.15)
    fig.suptitle('无奇偶输入：源网络对 GEF 双峰与交替起伏的拟合',fontsize=17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.93));fig.savefig(dest/'source_structure.png',dpi=170);plt.close(fig)
    proxy_rows = []
    for seed in [1,2,3]:
        g = source[source.seed==seed].pivot(index='E',columns='Z',values='prediction')
        proxy_rows.append(pd.DataFrame(dict(seed=seed,E=g.index,proxy=parity_proxy(g.to_numpy()))))
    proxies = pd.concat(proxy_rows)
    gy = gef.pivot(index='E',columns='Z',values='Yield')
    gp = pd.DataFrame(dict(E=gy.index,proxy=parity_proxy(gy.to_numpy())))
    proxies.to_csv(dest/'source_parity_diagnostic.csv',index=False)
    gp.to_csv(dest/'gef_parity_diagnostic.csv',index=False)
    fig,ax = plt.subplots(figsize=(8,4.7))
    ax.plot(gp.E,gp.proxy,'ko',label='GEF 标签的局部交替幅度代理')
    for seed in [1,2,3]:
        q = proxies[proxies.seed==seed]
        ax.plot(q.E,q.proxy,label=f'仅 Z/E 源网络，种子 {seed}')
    ax.set(xlabel='能量 E / MeV',ylabel='局部交替幅度代理',
           title='奇偶量只作训练后诊断，不作为输入或损失')
    ax.legend(frameon=False);ax.grid(alpha=.15);fig.tight_layout()
    fig.savefig(dest/'source_parity_diagnostic.png',dpi=170);plt.close(fig)
    mul = int(edges.family.str.contains('times').sum())
    div = int(edges.family.str.contains('divided_by').sum())
    charge_edge_error = edges[edges.key.str.startswith('L0_I0_')].selection_nrmse
    energy_edge_error = edges[edges.key.str.startswith('L0_I1_')].selection_nrmse
    header = '| 模型 | 147 点拟合 RMSE：三种子均值±标准差 | 中间能区总产额范围 |\n|---|---:|---:|'
    rows = [f"| {LABELS[a]} | {summaries.loc[a,'rmse_mean']:.4f} ± {summaries.loc[a,'rmse_std']:.4f} | "
            f"{summaries.loc[a,'total_min']:.2f}—{summaries.loc[a,'total_max']:.2f} |" for a in ARMS]
    comp = '\n'.join(f"| {s} | {c['normalized_rmse']*100:.2f}% | "
        f"{c['max_energy_slice_nrmse']*100:.2f}% | {max(c['energy_curve_nrmse'])*100:.2f}% | "
        f"{c['d3_relative_error']*100:.2f}% | {'通过' if c['accepted'] else '未通过'} |"
        for s,c in zip([1,2,3],checks))
    report = f"""# 仅 Z/E 输入与乘除公式搜索：实际重跑结果

本轮已删除一、二阶段的奇偶输入，实际输入严格为 `[(Z-47)/24,(E-7)/7]`，不存在置零的第三特征。没有奇偶标签、奇偶损失或指定的周期。modified 仍是一阶段确定后冻结的边函数，二阶段只训练外部权重与节点偏置。

修改与实验已完成，但简式替换和合理中间演化尚未实现。两核 GEF 的已知点拟合较好，中间总产额却最高约 1000；所有简式整网保真检验均未通过。这些失败结果完整保留。

## 数据与模型

目标仍为 147 个标签，全量训练，不拆分；GEF 为 441 个标签。两个 `[2,4,2,1]` 核合计 50 个二阶段可训练参数；5 组 × 3 种子 = 15 个目标模型。源阶段训练 6 个选择候选及 3 个全量源模型。候选 E 网格 1/3，按 GEF 4、10 MeV 的三种子平均误差选择 {chosen['energy_grid']}。

Z 源样条用 48 个均匀区间提供局部分辨率，不设置周期二基函数。它与旧版 Z 网格不同，因此新旧结果不能作为纯粹删除奇偶输入的单因素消融。冻结的源函数包含额外信息与复杂度，50 个二阶段参数不等于相同的总模型复杂度。

## 实测结果

{header}
{chr(10).join(rows)}

表中 RMSE 是全部训练点的拟合误差，不是测试误差。总量范围覆盖 0—14 MeV、0.1 MeV 步长和全部三个种子；没有归一化。每 2 MeV 的四组主图及各组独立图已保存。三点逐电荷线性插值也作为参照：它拟合已知点且保持约 200 的总量，本身无需 GEF。

源模型全量 GEF 拟合 RMSE 分别为 {', '.join(f'{v:.5f}' for v in fit.fit_rmse)}；实际源可训练参数为 {', '.join(str(int(v)) for v in fit.trainable_parameters)}。
源选择集的候选平均 RMSE：{chosen['mean_selection_rmse']}；相同 GEF 训练能量的逐电荷线性插值为 {chosen['linear_source_selection_rmse']:.5f}。这些选择能量已被历史试验使用，不是独立最终测试。

源结构图和局部交替幅度诊断用于检查网络是否拟合出数据中的起伏。该诊断仅在训练后计算；它不是纯粹配对机制测量，也不能把对整数电荷的数值拟合称为已发现解析奇偶定律。

当前 GEF 标签在 14 MeV 仍有明显交替起伏，而三个目标能量中的 14 MeV 分布较平滑。源网络忠实拟合了这种差异；这不是高能物理正确性的证据，二阶段仍需能校正源与目标之间的差异。

## 乘除搜索实际做了什么

在加法候选外，增加多项式×振荡、多项式×高斯、多项式×tanh、高斯×振荡，以及多项式/振荡除以 `[1+q(x)^2]`。频率、中心、宽度、振幅及分母参数均由边查询拟合，不固定为 π 或周期 2。分母形式保证全域不为零，没有截断除法。

这是有限的表达式组合语法，尚不是任意深度的开放树搜索。乘除位于单变量边函数内部；Z/E 耦合仍由多层复合实现，没有预先规定产额等于光滑基线乘奇偶因子。

共 54 条边的最终局部候选中，{mul} 条选择了乘法组合，{div} 条选择了除法组合。选择表达式使用源网络查询，未增加目标标签。局部拟合之后的整网保真检验如下：

| 种子 | 全图 NRMSE | 最差能量切片 NRMSE | 最差固定 Z 能量曲线 NRMSE | 电荷三阶差分相对误差 | 替换门槛 |
|---|---:|---:|---:|---:|---|
{comp}

门槛依次为 5%、5%、5%、10%。只有通过门槛的简式才用于二阶段；未通过的种子使用原源网络的精确分段三次加 SiLU 表达式。不能用局部简式的好拟合掩盖整网替换失败。

第一层 Z 输入边的局部选择 NRMSE 为 {100*charge_edge_error.min():.2f}%—{100*charge_edge_error.max():.2f}%，而 E 输入边为 {100*energy_edge_error.min():.3f}%—{100*energy_edge_error.max():.3f}%。因此失败并非完全来自深层误差传播：当前有限语法对若干 Z 边本身的逼近已经不足。这不能证明不存在更合适的乘除表达式。

## 解释边界与复现

没有独立中间能量目标标签，因此不能将曲线更平滑或总量更稳定称为物理插值已验证。基线/能量消融仍采用人为的 14 MeV 锚定及 softplus 前坐标，结果不能解释为唯一物理贡献比例。GEF 函数形状与初始化同时迁移，当前比较没有分离两者。小 tanh/ReLU 对照的欠拟合也不能被解释为基本函数无法表达奇偶结构。

128 项测试通过，包括未知频率包络乘振荡、有理式恢复，NumPy/Torch/SymPy 数值及梯度一致性，冻结形状、锚定消去、保存重载、独立导出。全部 15 个导出文件各自复算 6909 个点通过，最大绝对差 {max(r['max_error'] for r in independent):.3g}。

- 协议：`docs/two_input_protocol_20261020.md`
- 运行：`tools/run_two_input_study.py`
- 模型：`pipeline/src/interpretability/two_input_edges.py`
- 搜索：`pipeline/src/interpretability/compositional_symbolic.py`
- 输出：`{OUT.relative_to(ROOT).as_posix()}`
- 主图：`analysis/four_main_energy.png`
- 已知点拟合：`analysis/target_fit.png`
- 源结构检查：`analysis/source_structure.png`
- 源奇偶诊断：`analysis/source_parity_diagnostic.png`
- 搜索候选及表达式：各 `seedN/source/compact/`

旧版含 cos(pi Z) 的输出保留为历史记录，不再代表当前输入定义。
"""
    path = ROOT/'docs/two_input_results_20261020.md'
    path.write_text(report,encoding='utf-8')
    write_json(OUT/'completion.json',dict(status='complete',target_models=15,numerical_source_fits=9,
        tests_passed=128,features=['(Z-47)/24','(E-7)/7'],trainable_target_parameters=50,
        symbolic_accepted=[c['accepted'] for c in checks],selected_product_edges=mul,selected_quotient_edges=div,
        independent_exports=independent,plots=len(list(dest.glob('*.png'))),
        report=str(path.relative_to(ROOT)),report_sha256=sha(path)))
    print(report,flush=True)


if __name__ == '__main__':
    main()
