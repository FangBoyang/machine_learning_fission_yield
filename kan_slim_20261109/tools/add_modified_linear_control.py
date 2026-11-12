"""Deterministic three-target-energy interpolation as a no-GEF sanity control."""
from pathlib import Path
import json
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    base=ROOT/'pipeline/output/interpretability'
    out=base/'modified_edge_transfer_final_20261019_01'
    target=pd.read_csv(base/'modified_edge_transfer_s1_20261019_01/target.csv')
    dense=pd.read_csv(out/'followup_dense.csv').query('variant == "grid3_fixed_energy"')
    rows=[]
    for z,g in target.groupby('Z'):
        g=g.sort_values('E');e=np.linspace(0,14,141)
        rows.append(pd.DataFrame(dict(Z=z,E=e,prediction=np.interp(e,g.E,g.Yield))))
        np.testing.assert_allclose(np.interp(g.E,g.E,g.Yield),g.Yield,rtol=0,atol=0)
    linear=pd.concat(rows,ignore_index=True);linear.to_csv(out/'target_linear_control.csv',index=False)
    totals=linear.groupby('E').prediction.sum()
    stats=dict(target_fitting_rmse=0.,total_min=float(totals.min()),total_max=float(totals.max()),
        training='None; interpolate the three observed yields independently for each integer Z',
        interpretation='Exact anchors and nearly constant total do not validate physical intermediate yields or uniquely identify GEF contribution.')
    (out/'linear_control_metrics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    font=Path('C:/Windows/Fonts/msyh.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,z in zip(axes.flat[:3],[38,46,54]):
        g=dense[dense.Z==z].groupby('E').prediction.agg(['mean','min','max'])
        lin=linear[linear.Z==z]
        ax.plot(g.index,g['mean'],c='#0072b2',lw=2,label='GEF 能量响应 + 三点适配')
        ax.fill_between(g.index,g['min'],g['max'],color='#0072b2',alpha=.12)
        ax.plot(lin.E,lin.prediction,'k--',lw=1.4,label='三点线性插值：不使用 GEF')
        truth=target[target.Z==z];ax.scatter(truth.E,truth.Yield,c='k',s=22,zorder=5,label='三个能量的训练标签')
        ax.set(title=f'Z={z}',ylabel='电荷产额',xlabel='E / MeV');ax.grid(alpha=.12)
    ax=axes.flat[3]
    g=dense.groupby(['seed','E']).prediction.sum().reset_index().groupby('E').prediction.agg(['mean','min','max'])
    ax.plot(g.index,g['mean'],c='#0072b2',lw=2)
    ax.fill_between(g.index,g['min'],g['max'],color='#0072b2',alpha=.12)
    ax.plot(totals.index,totals,'k--',lw=1.4)
    ax.set(title='总产额：稳定性本身不能识别 GEF 贡献',xlabel='E / MeV',ylabel='对 Z 求和的总产额')
    ax.grid(alpha=.12)
    fig.suptitle('GEF 提供的非线性演化与三点线性插值',fontsize=16)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.08,1,.95));fig.savefig(out/'linear_control_comparison.png',dpi=170);plt.close(fig)
    print(json.dumps(stats))


if __name__=='__main__':main()
