"""Show mean curves clearly while retaining the full between-seed range."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


def run(run_id):
    run=ROOT/'pipeline/output/interpretability'/run_id
    manifest=json.loads((run/'manifest.json').read_text())
    assert manifest['status']=='complete'
    out=run/'plots_detail';out.mkdir(exist_ok=False);shutil.copy2(__file__,out/Path(__file__).name)
    data=run/'energy_slices.csv';h=hashlib.sha256(data.read_bytes()).hexdigest()
    df=pd.read_csv(data);q=df.groupby(['activation','arm','E','Z']).prediction.agg(['mean','min','max']).reset_index()
    font=Path('C:/Windows/Fonts/msyh.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
        'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    mean_max=float(np.ceil(q['mean'].max()*1.08/5)*5)
    range_max=float(np.ceil(q['max'].max()*1.08/5)*5)
    labels={('relu','none'):'ReLU：仅目标产额点损失',('relu','guided'):'ReLU：加输出公式约束',
            ('tanh','none'):'tanh：仅目标产额点损失',('tanh','guided'):'tanh：加输出公式约束'}
    colors=plt.colormaps['turbo'](np.linspace(.06,.94,8))
    for group,title in labels.items():
        g=q[(q.activation==group[0])&(q.arm==group[1])]
        fig=plt.figure(figsize=(13.2,7.3));ax=fig.add_axes([.065,.16,.635,.58]);right=fig.add_axes([.775,.16,.20,.58])
        fig.suptitle(title,x=.065,y=.98,ha='left',fontsize=19,fontweight='bold')
        if manifest.get('all_target_rows_used'):
            subtitle=f"全量 147 点；{manifest['architecture']['width']}，{manifest['architecture']['parameters']} 参数；左均值，右完整种子范围"
        else:
            subtitle='左：三种子均值；右：完整种子范围（纵轴尺度不同，四组分别一致）'
        fig.text(.065,.92,subtitle,fontsize=11)
        for e,c in zip(np.arange(0,15,2),colors):
            r=g[g.E==e];style='--' if e in [0,14] else '-'
            ax.plot(r.Z,r['mean'],color=c,lw=2.,ls=style,label=f'{e} MeV')
            right.plot(r.Z,r['mean'],color=c,lw=1.2,ls=style)
            right.fill_between(r.Z,r['min'],r['max'],color=c,alpha=.12,lw=0)
        ax.set(xlabel='电荷数 Z',ylabel='电荷产额（恢复上游单位）',xlim=(23,71),ylim=(0,mean_max))
        right.set(xlabel='电荷数 Z',title='最小—最大种子范围',xlim=(23,71),ylim=(0,range_max))
        ax.set_xticks(np.arange(24,72,4));right.set_xticks([30,40,50,60,70]);right.tick_params(labelsize=9)
        ax.grid(alpha=.15);right.grid(alpha=.15);right.title.set_fontsize(10)
        fig.legend(*ax.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.057,.765),ncol=4,
                   frameon=False,columnspacing=3,handlelength=2.6)
        fig.text(.065,.065,'仅热中子、0.5、14 MeV 有目标标签；0 MeV 近似热中子；中间能量尚无独立目标验证。',fontsize=10)
        fig.text(.065,.03,'未重归一化；GEF 公式仅进入约束组损失，不进入网络前向结构。',fontsize=10)
        for ext in ['png','svg']:fig.savefig(out/f'charge_energy_{group[0]}_{group[1]}.{ext}',dpi=170,facecolor='white')
        plt.close(fig)
    assert hashlib.sha256(data.read_bytes()).hexdigest()==h
    (out/'audit.json').write_text(json.dumps(dict(status='complete',figure_count=4,source_sha256=h,
        mean_axis_max=mean_max,seed_range_axis_max=range_max,no_data_modification=True),indent=2),encoding='utf-8')
    print(str(out))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args();run(a.run_id)
