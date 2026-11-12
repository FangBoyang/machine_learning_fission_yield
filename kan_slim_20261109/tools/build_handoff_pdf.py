"""Build the six-page Chinese progress brief from audited local results."""
from pathlib import Path
import json
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf/kan_progress_20261028.pdf'
RUN=ROOT/'pipeline/output/interpretability/jendl_z_capacity_20261025_01'
FONT=Path('C:/Windows/Fonts/simhei.ttf')
pdfmetrics.registerFont(TTFont('CN',str(FONT)))
NAVY=colors.HexColor('#12334A'); TEAL=colors.HexColor('#087F8C')
GRAY=colors.HexColor('#51616D'); LIGHT=colors.HexColor('#EEF5F7')
PAGE_W,PAGE_H=A4
styles={
 'title':ParagraphStyle('title',fontName='CN',fontSize=24,leading=32,textColor=NAVY,spaceAfter=14),
 'head':ParagraphStyle('head',fontName='CN',fontSize=17,leading=24,textColor=NAVY,spaceAfter=12),
 'sub':ParagraphStyle('sub',fontName='CN',fontSize=12.5,leading=19,textColor=TEAL,spaceBefore=11,spaceAfter=7),
 'body':ParagraphStyle('body',fontName='CN',fontSize=10.5,leading=17,textColor=NAVY,spaceAfter=8,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CN',fontSize=8.3,leading=12,textColor=GRAY,spaceAfter=6,wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='CN',fontSize=9,leading=14,textColor=NAVY,wordWrap='CJK'),
 'formula':ParagraphStyle('formula',fontName='CN',fontSize=13,leading=23,textColor=NAVY,backColor=LIGHT,borderPadding=12,spaceBefore=10,spaceAfter=16),
}
story=[]
def p(text,kind='body'): story.append(Paragraph(text,styles[kind]))
def gap(h=6): story.append(Spacer(1,h))
def page(title):
 if story:story.append(PageBreak())
 p(title,'head')
def table(rows,widths):
 data=[[Paragraph(str(v),styles['cell']) for v in row] for row in rows]
 t=Table(data,colWidths=widths,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),
  ('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8),
  ('LINEBELOW',(0,0),(-1,0),1,TEAL),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#D9E4E8'))]))
 story.append(t);gap(10)
def figure(name,max_h=360):
 im=Image(str(RUN/'report'/name)); ratio=min(499/im.imageWidth,max_h/im.imageHeight)
 im.drawWidth=im.imageWidth*ratio;im.drawHeight=im.imageHeight*ratio;story.append(im);gap(7)
def footer(canvas,doc):
 canvas.setStrokeColor(colors.HexColor('#D9E4E8'));canvas.line(48,40,PAGE_W-48,40)
 canvas.setFont('CN',8);canvas.setFillColor(GRAY)
 canvas.drawString(48,27,'235U 电荷产额 | 研究截至2026-10-25；整理2026-10-28')
 canvas.drawRightString(PAGE_W-48,27,f'{doc.page} / 6')

def main():
 r=json.loads((RUN/'report/recommendation.json').read_text(encoding='utf-8'))['comparison']
 p('235U 电荷产额<br/>基线与奇偶效应分解','title')
 p('导师汇报：2026-10-29  |  代码与成果快照：2026-10-28','small')
 p('主图：总产额 = 基线（其他组）+ 奇偶候选分量','sub')
 figure('06_components_48.png',370)
 p('图1  当前48权重模型的逐点可加分解。0 MeV用于近热中子展示；精确热锚点约2.53e-8 MeV。2、6、10 MeV无独立目标真值。','small')
 p('<font color="#259788">绿色：基线（其他组）</font>主要呈现双峰轮廓及随能量变化的背景；这里的“基线”是模型分组名称，不保证严格平滑。<br/><font color="#DE741A">橙色：奇偶候选分量</font>在零线上下交替，低能区主要改变峰区相邻Z的高低。<br/><font color="#087FAD">蓝色：总产额</font>是两组逐点相加，保留同一模型的完整预测。')
 p('重点结论：可把整体形状与交替修正分开观察','sub')
 p('低能区的交替起伏明显；到14 MeV橙色分量大幅减弱，蓝绿曲线接近。整体分量RMS从0 MeV的1.586889降到14 MeV的0.115680，约剩7.29%；中间仍有回升，不能称全程单调消失。')
 p('当前模型训练RMSE=0.290258；147点全用于训练及选择。分组不是唯一物理机制分解，中间能区仍待独立验证。本次仅调整汇报重点，模型与结果不变。','small')

 page('01  数据与当前解析结构')
 table([['数据','范围与用途'],['GEF源数据','49个Z × 9能量 = 441点；热中子、0.6、2、4、6、8、10、12、14 MeV'],
 ['JENDL目标数据','49个Z × 3能量 = 147点；热中子、0.5、14 MeV；全量拟合和选择'],
 ['分析域与单位','整数Z=23..71；E=0..14 MeV；最新结果已恢复上游缩放']], [120,379])
 p('Y(Z,E) = f<sub>r</sub>(Z)<super>T</super> W<sub>r</sub> g(E) + f<sub>o</sub>(Z)<super>T</super> W<sub>o</sub> g(E)<br/>g(E) = [1, E/14, exp(-0.9967608128274376 E)]<super>T</super>','formula')
 p('22个Z标量函数、共享3个E函数。48权重版使用其他组8个Z方向和奇偶候选组8个Z方向，每方向3个E系数。继承源拟合常数111个另计；48不是方法的总复杂度。')
 p('首页绿色基线对应r组，橙色奇偶候选分量对应o组。两组共用同一E函数，但有独立的Z组合及目标权重。','small')
 p('等价的固定Z能量表达','sub')
 p('Y(Z,E) = A(Z) + B(Z) E/14 + C(Z) exp(-kE)','formula')
 p('每个整数Z的连续能量极值可由端点及解析驻点检查。三目标能量的E矩阵满秩，当前设计矩阵也满秩；这保证固定空间中的可识别性，不能证明能量函数形式正确。')
 p('约束和先验需要明确交代','sub')
 p('当前48/紧凑42：沿用1e-6曲率正则，增加旧36最小产额下界（约-0.1757）与三个观测能量总量匹配约束。没有输出平方、裁剪、后归一化或硬奇偶单调约束。')
 p('原始CSV有上游缩放，恢复系数6.476333333333334；当前target.csv已恢复，不要重复缩放。JENDL确切版本和产额类型仍需原始元数据确认。','small')

 page('02  已知能量点：精度改善可复算')
 rows=[['模型','整体RMSE','热中子','0.5 MeV','14 MeV']]
 for key,label in [('old36','旧36'),('compact42','紧凑42'),('working48','候选48'),('positive42','非负42')]:
  v=r[key];rows.append([label,f'{v["rmse"]:.6f}',*[f'{x:.6f}' for x in v['per_energy_rmse']]])
 table(rows,[87,103,103,103,103])
 figure('02_anchor_fit.png',370)
 p('图2  三个已观测能量的拟合对照（原研究图）。','small')
 p('48比36整体RMSE降低23.56%，三个能量的整体误差均下降。非负42牺牲部分拟合精度。这些均是训练/选择点误差，不能写成测试误差。')

 page('03  局部走势改善与总体容量取舍')
 figure('01_Z52_energy.png',275)
 p('图3  Z=52的固定电荷能量曲线；中间段没有独立目标真值。','small')
 table([['Z=52：热中子到0.5 MeV','产额变化'],['目标数据','+0.239959'],['旧36预测','-1.290833'],['当前48预测','+0.207181']], [320,179])
 p('这一区域的变化方向得到修正。训练时没有给Z52额外权重，也没有强制其上升；但不能由一个局部例子推断所有Z均改善。')
 p('为何不直接选择训练误差最低的66权重版','sub')
 p('完全展开66权重的训练RMSE为0.234378，但最低产额约-0.5805，整体奇偶候选RMS累计回升约0.13295。更低点误差伴随更大负尾和更强回升；48只是当前精度与容量的暂定折中。')

 page('04  中间能区：需要保留的失败与代价')
 figure('04_decay_and_tails.png',360)
 p('图4  总量、负尾与奇偶候选分量的能量演化。','small')
 table([['诊断','当前48的结果'],['最低产额','约-0.175700，仍有负值；非负42在2e-9容差内非负'],
 ['奇偶候选RMS','0 MeV:1.586889 → 14 MeV:0.115680，但中间有回升'],
 ['回升代价','整体累计回升约0.05961；右峰区域约0.20254'],
 ['源能量CV','约0.324230，没有因目标扩容而改善']], [130,369])
 p('总量接近200与常数方向及显式约束相关；分组是建模约定，不是唯一物理机制。当前结果不支持“各点奇偶效应单调消失”或“中间能区预测已验证”。')

 page('05  后续计划、导师决策与交接')
 table([['优先级','建议任务 / 交付物'],['P0','复现六个基准；补数据版本、产额类型、缩放链及不确定度'],
 ['P1','锁定独立验证协议；取得中间能量数据并与简单插值对照'],
 ['P1','固定36/42/48/非负42，评估噪声和事后选择稳定性'],
 ['P1','明确精度、非负性、区域回升和复杂度之间的取舍'],
 ['P2','说明分组非唯一性和整数Z别名；验证后再考虑回到Y(A,Z,E)']], [75,424])
 p('希望导师帮助确定','sub')
 p('1. 中间能量独立数据的可用来源，以及确切版本/误差资料。<br/>2. 非负性是否为下一阶段硬要求，接受多大的拟合代价。<br/>3. 是否先完成电荷聚合任务验证，再扩展到更高维产额。')
 p('合作者接手方式','sub')
 p('解压ZIP后先读START_HERE.md。包内包含原代码、配置、数据、全部历史结果、完整公式、计划、环境说明与逐文件SHA256清单；本地运行环境和缓存排除。六模型复算只需NumPy。')
 p('python tools/verify_bundle.py<br/>python tools/verify_current_handoff.py','formula')
 p('最新研究证据：jendl_z_capacity_20261025_01/report/下的REPORT.txt、recommendation.json、validation.json；运行根目录completion.json。原研究记录477模型、11项测试。本次另复算六个代表模型，每模型55125密集点，及相关测试。所有内容均为本地证据整理，未引入新的外部科学证据。','small')
 p('完整讲稿、公式和合作任务验收标准见 docs/handoff_20261028/；新实验应使用新run-id，保留失败候选，不覆盖现有模型。','small')
 OUT.parent.mkdir(parents=True,exist_ok=True)
 doc=SimpleDocTemplate(str(OUT),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=45,bottomMargin=53,
   title='235U电荷产额阶段进展与合作交接',author='研究项目进展整理')
 doc.build(story,onFirstPage=footer,onLaterPages=footer)
 print(OUT)

if __name__=='__main__':main()
