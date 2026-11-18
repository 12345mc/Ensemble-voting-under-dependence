"""Build the integrated research manuscript from verified Parts 1--5 and the independent query study.

Run using the workspace .venv Python. ReportLab is supplied by Codex's bundled
runtime; all numerical inputs are read from the existing experiment outputs.
"""
from pathlib import Path
import os, sys, json, csv, re, hashlib, html

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path('C:/Users/Administrator/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages')
sys.path.append(str(RUNTIME))
TMP = ROOT / 'tmp/pdfs/b2_manuscript'
TMP.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(TMP / 'mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib.mathtext import MathTextParser, math_to_image
from matplotlib.font_manager import FontProperties
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image, Flowable, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from PIL import Image as PILImage
from pypdf import PdfReader

# ReportLab's CJK splitter expects each inline object to have one character.
# The callback still draws the image; U+FFFC is only a line-breaking sentinel.
BaseParagraph = Paragraph
class Paragraph(BaseParagraph):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  for frag in self.frags:
   if hasattr(frag,'cbDefn') and not frag.text:
    frag.text='\ufffc'

OUT = ROOT / 'output/pdf'
OUT.mkdir(parents=True, exist_ok=True)
PDF = OUT / 'B2_Robust_Voting_and_Information_Acquisition.pdf'
pdfmetrics.registerFont(TTFont('Song', 'C:/Windows/Fonts/simsun.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('Hei', 'C:/Windows/Fonts/simhei.ttf'))
pdfmetrics.registerFont(TTFont('Times', 'C:/Windows/Fonts/times.ttf'))
pdfmetrics.registerFont(TTFont('TimesB', 'C:/Windows/Fonts/timesbd.ttf'))
pdfmetrics.registerFont(TTFont('TimesI', 'C:/Windows/Fonts/timesi.ttf'))
pdfmetrics.registerFontFamily('Song',normal='Song',bold='Hei',italic='Song',boldItalic='Hei')
pdfmetrics.registerFontFamily('Times',normal='Times',bold='TimesB',italic='TimesI',boldItalic='TimesB')
INK=colors.HexColor('#172331'); MUTED=colors.HexColor('#526071'); ACCENT=colors.HexColor('#194B65')
PAGE_W,PAGE_H=595.276,841.89
LEFT,RIGHT,TOP,BOTTOM=65,65,53,50
WIDTH=PAGE_W-LEFT-RIGHT
styles={
 'body': ParagraphStyle('body',fontName='Song',fontSize=10.2,leading=16.5,textColor=INK,spaceAfter=6,wordWrap='CJK',alignment=TA_JUSTIFY),
 'small': ParagraphStyle('small',fontName='Song',fontSize=9,leading=13.6,textColor=INK,spaceAfter=5,wordWrap='CJK'),
 'caption': ParagraphStyle('caption',fontName='Song',fontSize=8.7,leading=12.7,textColor=MUTED,spaceBefore=4,spaceAfter=9,wordWrap='CJK'),
 'title': ParagraphStyle('title',fontName='Hei',fontSize=22,leading=30,textColor=INK,alignment=TA_CENTER,spaceAfter=7),
 'entitle': ParagraphStyle('entitle',fontName='TimesB',fontSize=13,leading=17,alignment=TA_CENTER,textColor=INK,spaceAfter=10),
 'meta': ParagraphStyle('meta',fontName='Song',fontSize=9,leading=14,alignment=TA_CENTER,textColor=MUTED,spaceAfter=13),
 'h1': ParagraphStyle('h1',fontName='Hei',fontSize=13,leading=19,textColor=INK,spaceBefore=7,spaceAfter=8,keepWithNext=True),
 'h2': ParagraphStyle('h2',fontName='Hei',fontSize=10.8,leading=16,textColor=INK,spaceBefore=7,spaceAfter=5,keepWithNext=True),
 'abstract': ParagraphStyle('abstract',fontName='Song',fontSize=9.4,leading=15,textColor=INK,spaceAfter=7,wordWrap='CJK'),
 'english': ParagraphStyle('english',fontName='Times',fontSize=9.3,leading=12.4,textColor=INK,spaceAfter=8,alignment=TA_JUSTIFY),
 'cell': ParagraphStyle('cell',fontName='Song',fontSize=8.7,leading=12,wordWrap='CJK',textColor=INK),
 'ref': ParagraphStyle('ref',fontName='Times',fontSize=9.2,leading=12.6,spaceAfter=9,textColor=INK),
}
for name in ('body','small','caption','abstract','cell'):
 styles[name].autoLeading='max'
styles['number']=ParagraphStyle('number',parent=styles['cell'],fontName='Times',wordWrap=None,alignment=TA_LEFT)
parser=MathTextParser('path')
MATH_FONTS={}
def normalize_tex(tex):
 return re.sub(r'(\\(?:mathbf|mathbb|mathcal))\s*([A-Za-z0-9])',r'\1{\2}',tex)

def parsed(tex,size=11):
 tex=normalize_tex(tex)
 return parser.parse('$'+tex+'$',dpi=72,prop=FontProperties(size=size,math_fontfamily='stix'))

class Equation(Flowable):
 def __init__(self,tex,num=None,size=12):
  Flowable.__init__(self); self.tex=tex; self.num=num; self.size=size
  self.r=parsed(tex.replace(r'\frac',r'\dfrac'),size); self.width=WIDTH; self.height=float(self.r.height)+12
  if self.r.width>WIDTH-34: raise ValueError(('Equation too wide',tex,self.r.width))
 def draw(self):
  c=self.canv; x0=getattr(self,'x_offset',(WIDTH-float(self.r.width))/2); y0=float(self.r.depth)+6
  c.setFillColor(INK)
  for g in self.r.glyphs:
   ft,size,cp=g[:3]; x,y=g[-2:]; path=str(ft.fname)
   if path not in MATH_FONTS:
    name='Math'+str(len(MATH_FONTS));pdfmetrics.registerFont(TTFont(name,path));MATH_FONTS[path]=name
   c.setFont(MATH_FONTS[path],float(size));c.drawString(x0+float(x),y0+float(y),chr(cp))
  for x,y,w,h in self.r.rects:c.rect(x0+float(x),y0+float(y),float(w),float(h),stroke=0,fill=1)
  if self.num:c.setFont('Times',9);c.drawRightString(WIDTH,y0,'('+str(self.num)+')')

def inline(tex,size=10.2):
 tex=normalize_tex(html.unescape(tex))
 r=parsed(tex,size); key=hashlib.sha1((tex+str(size)).encode()).hexdigest()[:16]; p=TMP/(key+'.png')
 if not p.exists(): math_to_image('$'+tex+'$',str(p),prop=FontProperties(size=size,math_fontfamily='stix'),dpi=450,format='png',color='#172331')
 return f'<img src="{p.as_posix()}" width="{float(r.width):.3f}" height="{float(r.height):.3f}" valign="{-float(r.depth):.3f}"/>'

def rich(text,size=10.2):
 return re.sub(r'\$([^$]+)\$',lambda m:inline(m.group(1),size),text)

story=[]; page_sections={}; planned=1
def p(text,kind='body'):
 if kind in ('body','small','caption','abstract','title','h1','h2'):
  # Use a Latin text face for English terminology while preserving math/markup.
  parts=re.split(r'(<[^>]+>|\$[^$]+\$|&[A-Za-z]+;)',text)
  for i,part in enumerate(parts):
   if i%2==0:
    latin='TimesB' if kind in ('title','h1','h2') else 'Times'
    parts[i]=re.sub(r'[A-Za-z][A-Za-z0-9]*(?:[ -][A-Za-z0-9]+)*',lambda m:'<font name="'+latin+'">'+m.group(0)+'</font>',part)
  text=''.join(parts)
 story.append(Paragraph(rich(text,styles[kind].fontSize),styles[kind]))
def h(text,level=1):p(text,'h1' if level==1 else 'h2')
def eq(tex,num=None,size=12):story.append(Equation(tex,num,size))

def eqblock(lines,num=None,size=12):
 equations=[Equation(tex,num if i==len(lines)-1 else None,size) for i,tex in enumerate(lines)]
 offset=(WIDTH-max(float(e.r.width) for e in equations))/2
 for e in equations:
  e.x_offset=offset;story.append(e)
def newpage(label):
 global planned
 story.append(PageBreak());planned+=1;page_sections[planned]=label
def table(rows,widths=None):
 cells=[[Paragraph(rich(str(v),8.7),styles['number'] if str(v).isascii() and '$' not in str(v) else styles['cell']) for v in row] for row in rows]
 t=Table(cells,colWidths=widths or [WIDTH/len(rows[0])]*len(rows[0]),hAlign='CENTER',repeatRows=1)
 t.setStyle(TableStyle([('LINEABOVE',(0,0),(-1,0),.8,INK),('LINEBELOW',(0,0),(-1,0),.5,INK),('LINEBELOW',(0,-1),(-1,-1),.8,INK),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#F1F4F6')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7)]))
 story.append(t);story.append(Spacer(1,5))
def figure(path,caption,width=WIDTH):
 path=ROOT/path
 with PILImage.open(path) as im:w,ht=im.size
 story.append(Image(str(path),width=width,height=width*ht/w,hAlign='CENTER'))
 p(caption,'caption')


# Research manuscript, retaining the verified analytical foundation.
page_sections[1]='研究问题与贡献'
p(r'依赖不确定性下的集成投票','title')
p(r'Sharp Bounds、稳健加权与信息获取','title')
p(r'Ensemble Voting under Dependence Uncertainty:<br/>Sharp Bounds, Robust Weights, and Information Acquisition','entitle')
p(r'DSAA2011 · Task B, Project 2　|　综合研究稿<br/>2026 年 11 月 18 日','meta')
h('摘要')
p('考虑在同一样本上投票的一组固定二分类器。给定各模型的准确率和部分模型对同时预测正确的概率，等权投票的准确率能落在哪个区间？我们在所有与这些信息相容的联合分布上求上下界，并构造达到边界的分布。对共同边际和共同 pair moment 的三模型情形，可得到解析解。模型更多且满足对称条件时，可按正确模型数合并状态。进一步允许事先选择非负归一化权重，并将平票得分记为 0。仅知边际时，maximin 值等于最佳单模型准确率。三个和五个模型分别对应 4 条和 81 条无平票规则，可逐条求最坏得分。已知全部 pair moments 时，一个五模型构造例的最优保证为 37/38，超过最佳奇数等权子集的 18/19。对规则固定、查询预算有限的情形，two-copy LP 给出查询后的最坏区间宽度，查询收益可违反 submodularity。六个场景中，按此准则逐步查询并未稳定优于简单基线。','abstract')
p('<b>Abstract.</b> Consider fixed binary classifiers voting on the same observation. Given their marginal accuracies and the probabilities that selected pairs are jointly correct, we bound majority-vote accuracy over all compatible joint laws. We construct laws attaining the marginal bounds and obtain closed-form bounds for three classifiers with common first and second moments. For symmetric inputs and uniform voting, we group states by the number of correct classifiers. We then choose nonnegative normalized weights to maximize the worst-case strict-majority score, with ties scored as zero. With marginals alone, the optimal guarantee equals the best individual accuracy. Three and five classifiers admit 4 and 81 tie-free rules, respectively, allowing exhaustive comparison. With all pair moments specified, a five-classifier example has a certified optimum of 37/38, compared with 18/19 for the best unweighted odd subset. For a fixed rule and a limited query budget, a two-copy LP gives the worst-case residual interval width. The guaranteed reduction in width need not be submodular. Across six scenarios, the myopic policy has mixed results against simple baselines.','english')
p(r'<b>关键词：</b>majority vote；依赖不确定性；sharp bounds；robust optimization；信息获取','small')
h('1　引言与研究定位')
p('三个准确率均为 70% 的分类器在同一样本上投票。若三者的正确性指标相互独立，多数投票准确率为 78.4%。若只知道它们两两独立，73% 和 91% 都可能达到。两两信息确定了每对模型同时正确的概率，却留下了三个模型同时正确的概率这一自由度（第 5 节）。','body')
p('本文将已知的单模型准确率和 pair moments 视为总体量。固定等权规则时，与这些量相容的联合分布决定了准确率区间 [1-4]。允许加权时，权重须在预测前选定。我们按各状态的投票结果对规则分类 [5]，再逐条比较其最坏得分。第 9 节单独讨论查询预算有限时应优先获取哪些 pair moments [8,9]。','body')

newpage('模型与独立基准')
h('2　问题定义与信息层次')
p('设 $K=2n+1$，$m=(K+1)/2$。固定二分类器 $f_1,\\ldots,f_K$ 在同一随机样本 $(X,Y)$ 上预测。定义 correctness indicators 及等权多数投票准确率：','body')
eq(r'Z_i=\mathbf{1}\{f_i(X)=Y\},\quad p_i=\Pr(Z_i=1),\quad S=\sum_{i=1}^{K}Z_i,\quad A=\Pr(S\geq m).',1,11)
p('二分类且 $K$ 为奇数时，投票正确等价于 $S\\geq m$。记 $\\mathbf p=(p_1,\\ldots,p_K)$；$p_i$ 为 marginal accuracy，$q_{ij}=\\mathbb E[Z_iZ_j]$（$i&lt;j$）为 pair moment。除第 9 节的 deterministic error bounds 外，moments 均视为总体真值。任意二元联合分布都可由 $X=Z$、$Y=1$、$f_i(X)=X_i$ 实现。','body')
table([['Available information','What is identified?'],['Mutual independence + marginals','Joint law and a unique accuracy'],['Marginals only','Extrema over compatible joint laws'],['Marginals + pairwise moments','A refined feasible set and an accuracy interval'],['Full joint distribution','Accuracy by summing winning-state probabilities']],[165,WIDTH-165])
h('3　独立假设下的 baseline')
p('先取共同边际准确率并假设各模型在同一样本上的正确性相互独立。这个基准给出仅改变模型数时的准确率，用于与第 4 节允许任意依赖时的保证比较。','body')
p('<b>命题 1（独立 baseline）。</b> 若 $Z_1,\\ldots,Z_K$ mutually independent，且 $p_i=p$，则','body')
eq(r'A_K^{\mathrm{ind}}(p)=\sum_{j=n+1}^{2n+1}\binom{2n+1}{j}p^j(1-p)^{2n+1-j},',2)
eq(r'A_{K+2}^{\mathrm{ind}}(p)-A_K^{\mathrm{ind}}(p)=\binom{2n+1}{n}[p(1-p)]^{n+1}(2p-1).',3)
p('<b>证明。</b> $S$ 服从二项分布，故式 (2) 成立。加入两个与原指标及彼此均独立的 Bernoulli$(p)$ 指标，记其和为 $T$。投票由错转对仅发生于 $S=n,T=2$；由对转错仅发生于 $S=n+1,T=0$，故增量为','body')
eq(r'\Pr(S=n)p^2-\Pr(S=n+1)(1-p)^2,',None,11)
p('代入二项概率并利用中央二项系数相等，得式 (3)。因此 $1/2&lt;p&lt;1$ 时准确率严格递增，$0&lt;p&lt;1/2$ 时严格递减；$p=0,1/2,1$ 时分别恒为 $0,1/2,1$。','body')
p(r'<b>渐近行为。</b> 对固定 $p&gt;1/2$，由 $\operatorname{Var}(S/K)=p(1-p)/K$ 及 Chebyshev 不等式，')
eq(r'1-A_K^{\mathrm{ind}}(p)\leq\min\left\{1,\frac{p(1-p)}{K(p-1/2)^2}\right\}\longrightarrow0.',4)
p('交换正确与错误可得：固定 $p&lt;1/2$ 时极限为 0；$p=1/2$ 时恒为 $1/2$。例如 $p=0.7$ 时，$K=1,3,5$ 的准确率为 $0.7,0.784,0.83692$。Mutual independence 指同一样本上的 correctness indicators 独立，不能由模型独立训练推出。','body')

newpage('任意依赖下的 sharp bounds')
h('4　仅知边际准确率时的 sharp bounds')
p('给定边际 $\\mathbf p$，记所有相容联合分布下准确率的最小值、最大值为 $A_-(\\mathbf p)$、$A_+(\\mathbf p)$。可行集非空且紧，极值可达到。因此它们是 sharp bounds，即在所给信息下不能改进的界。','body')
h('4.1　同准确率：下界、构造与模型规模',2)
p('要说明一个下界已经最紧，需要同时说明所有相容分布都满足它，并找出一个恰好达到它的分布。下文的构造控制每个样本上有多少个模型正确，同时保持各模型的边际准确率。','body')
p(r'<b>定理 2。</b> 对所有正奇数 $K$ 和 $p\in[0,1]$，')
eq(r'L_K(p):=A_-(p,\ldots,p)=\max\left\{0,\frac{Kp-m+1}{K-m+1}\right\}.',5)
p('<b>证明。</b> 逐状态有 $S\\leq(m-1)+(K-m+1)\\mathbf1\\{S\\geq m\\}$；取期望并结合非负性，得下界。若 $Kp&gt;m-1$，令 $\\alpha=(Kp-m+1)/(K-m+1)$：以概率 $\\alpha$ 令全部模型正确，否则均匀选择 $m-1$ 个模型正确。每个边际为 $\\alpha+(1-\\alpha)(m-1)/K=p$，投票准确率为 $\\alpha$。若 $Kp\\leq m-1$，取均值为 $Kp$、仅取 $\\lfloor Kp\\rfloor,\\lceil Kp\\rceil$ 的 $S$，再均匀选择 $S$ 个模型正确。此时投票始终错误。整数及端点情形均包含在上述构造中。','body')
p(r'当 $1/2&lt;p&lt;1$ 时，式 (5) 化为')
eq(r'L_K(p)=2p-1+\frac{2(1-p)}{K+1},\quad L_{K+2}(p)-L_K(p)=\frac{-4(1-p)}{(K+1)(K+3)}<0.',6,11)
p('独立 baseline 趋于 1，而 marginal-only 最坏准确率下降至 $2p-1$。当 $p=0.7$ 时，$K=3,5$ 的下界分别为 $0.55,0.50$。这里对不同 $K$ 分别优化联合分布。附录 B.2 另给出固定五模型分布下，增加模型使实际准确率下降的例子。','body')
h('4.2　准确率不同时，平均值并不足够',2)
p(r'<b>定理 3（经典排序界的多数投票形式）。</b> 将边际降序排列为 $p_{(1)}\geq\cdots\geq p_{(K)}$，记 $P_j=\sum_{i=1}^j p_{(i)}$，则')
eq(r'A_-(p_1,\ldots,p_K)=\max\left\{0,\max_{m\leq j\leq K}\frac{P_j-m+1}{j-m+1}\right\}.',7)
p('<b>下界证明。</b> 对任意 $|J|=j\\geq m$，逐状态有 $\\sum_{i\\in J}Z_i\\leq(m-1)+(j-m+1)\\mathbf1\\{S\\geq m\\}$。取期望，令 $J$ 包含最大的 $j$ 个边际，再对 $j$ 最大化，得式 (7)。附录 A 给出达到构造。该式与经典边际概率界等价 [1,2]。','body')
p('只取 $j=K$ 时，下界仅依赖平均准确率；其余 $j$ 可给出更强的界。例如 $(0.75,0.75,0.75)$ 与 $(0.85,0.85,0.55)$ 均值相同，下界却为 $0.625$ 与 $0.700$。由正确与错误互换，得到上界','body')
eq(r'A_+(p_1,\ldots,p_K)=1-A_-(1-p_1,\ldots,1-p_K).',8,11)

newpage('三个模型：相关性与可行性')
h('5　三模型共同 moments 的解析解')
p('考虑三个模型，边际均为 $p\\in(0,1)$，任意两 correctness indicators 的相关系数均为 $\\rho$。记共同 pair moment 为 $q$，三阶矩为 $t$：','body')
eq(r'q=\Pr(Z_i=Z_j=1)=p^2+\rho p(1-p),\qquad t=\Pr(Z_1=Z_2=Z_3=1).',9,11)
p('一阶、二阶矩约束给出表 1。相同正确数的状态概率相同，由约束直接推出，无需额外假设 exchangeability。','body')
table([['State class','Count','Probability per state'],['000','1',r'$1-3p+3q-t$'],['100，010，001','3',r'$p-2q+t$'],['110，101，011','3',r'$q-t$'],['111','1',r'$t$']],[155,75,WIDTH-230])
p(r'Table 1. Joint probabilities under common first and second moments. The third column gives mass per state, not per layer.','caption')
p('<b>定理 4（可行性与 sharp bounds）。</b> 下列两个条件等价，且均等价于给定 $p,q$ 存在相容联合分布：','body')
eq(r't_-=\max(0,2q-p)\leq t_+=\min(q,1-3p+3q),',10)
eq(r'q_{\min}:=\max(0,p-1/3,2p-1)\leq q\leq p.',11)
p(r'在可行域内，多数投票准确率为 $A=3q-2t$，因此')
eq(r'A_{\min}=3q-2t_+=\max(q,6p-3q-2),',12)
eq(r'A_{\max}=3q-2t_-=\min(3q,2p-q).',13)
p('<b>证明。</b> 表 1 的非负性要求 $t\\in[t_-,t_+]$，区间非空等价于式 (11)。$A=3q-2t$ 严格递减，故两端分别在 $t_+,t_-$ 取得；中间每个 $t$ 也对应合法分布。','body')
p('当 $p=0.7,\\rho=0$ 时，$q=0.49$、$t\\in[0.28,0.37]$，准确率区间为 $[0.73,0.91]$；独立 baseline 为 $0.784$。对非退化 Bernoulli 指标，零相关等价于 pairwise independence，但不蕴含 mutual independence。','body')
p('相关矩阵 positive semidefinite（PSD）仍不足以保证联合可行性。例如 $p=0.5,\\rho=-0.4$ 时，每个二元边际合法，相关矩阵特征值为 $1.4,1.4,0.2$，但 $q=0.15&lt;1/6=q_{\\min}$，不存在三元联合分布。$p=0,1$ 时相关系数无定义，应直接使用 moments。','body')

p('模型增多或只知道部分 pair moments 时，逐项消去未知概率会很繁琐。边际、pair moments 和投票准确率都是状态概率之和，因此可直接用线性规划求两个端点 [2,3]。','body')

newpage('统一优化与精确降维')
h('6　统一 LP 与 symmetry reduction')
h('6.1　任意边际及部分二阶信息',2)
p('令 $\\mathcal E$ 为已知 pair moments 的索引集。按固定顺序排列 $z\\in\\{0,1\\}^K$，以 $x_z=\\Pr(Z=z)$ 为状态概率，得到 moment LP [2,3]：','body')
eq(r'\min/\max_{x}\quad\sum_{z:\,\sum_i z_i\geq m}x_z,',14)
eq(r'\sum_z x_z=1,\quad\sum_z z_ix_z=p_i\ (1\leq i\leq K),',None,11)
eq(r'\sum_z z_i z_j x_z=q_{ij}\ ((i,j)\in\mathcal{E}),\qquad x_z\geq0.',None,11)
p('可行时，每个 LP 解对应一个相容联合分布，最优值即为 sharp bound。未提供的 pair moments 保持未知；不相容输入对应 infeasible LP。若 $0&lt;p_i,p_j&lt;1$，相关系数 $\\rho_{ij}=\\operatorname{Corr}(Z_i,Z_j)$ 与 pair moment 的关系为','body')
eq(r'q_{ij}=p_i p_j+\rho_{ij}\sqrt{p_i(1-p_i)p_j(1-p_j)}.',15,11)
p('保留已有约束并加入相容的新约束时，可行集不扩大，故下界不降、上界不升。改变已知相关系数的取值不属于这种嵌套比较。','body')
h('6.2　Symmetry reduction',2)
p(r'<b>命题 5。</b> 设 $K\geq3$。当所有 $p_i=p$ 且所有模型对都满足 $q_{ij}=q$ 时，对等权多数投票目标，式 (14) 等价于以 $a_s=\Pr(S=s)$ 为变量的线性规划：')
eq(r'\min/\max_a\ \sum_{s=m}^{K}a_s,\quad\sum_{s=0}^{K}a_s=1,\quad a_s\geq0,',16,11)
eq(r'\sum_{s=0}^{K}s a_s=Kp,\qquad\sum_{s=0}^{K}s(s-1)a_s=K(K-1)q.',None,11)
p('<b>证明。</b> 对可行联合分布作全部模型置换并取平均，moments 和等权目标不变，所得分布 exchangeable。令 $a_s=\\Pr(S=s)$，即可得到式 (16)。反之，先按 $a$ 抽取 $S=s$，再均匀选择 $s$ 个模型正确，则','body')
eq(r'\Pr(Z_i=1)=\sum_s a_s\frac{s}{K}=p,\qquad\Pr(Z_i=Z_j=1)=\sum_s a_s\frac{s(s-1)}{K(K-1)}=q.',17,10.7)
p('目标值也不变，故两种 LP 等价。仅知相同边际时删去二阶约束；$K=1$ 时准确率为 $p$。Symmetry reduction 将 $2^K$ 个状态概率缩减为 $K+1$ 个计数概率。它依赖约束与目标的 permutation invariance；异质边际、部分二阶信息或一般非均匀权重目标通常不满足该条件。对称输入也不保证外层最优权重为等权。','body')
h('6.3　数值解的可核验性',2)
p('用 $B,b$ 汇集式 (14) 的归一化及 moment 约束；目标向量 $c$ 的分量为 $c_z=\\mathbf1\\{\\sum_i z_i\\geq m\\}$。SciPy/HiGHS 求解 $\\min\\{c^{\\top}x:Bx=b,x\\geq0\\}$。检查 primal feasibility、dual feasibility $B^{\\top}\\eta\\leq c$ 及 primal-dual gap $|c^{\\top}x-b^{\\top}\\eta|$；最大化通过最小化负目标实现。','body')

newpage('实验：模型规模与相关信息')
h('7　数值实验')
h('7.1　实验设计',2)
p('本节比较解析公式、对称设定下的模型规模及异质边际下的信息量。展示实验的相容 moments 由显式分布生成；验证另含不相容输入。准确率由有限概率计算得到，无模型训练或 Monte Carlo 估计。完整 LP 测试至 $K=13$，其中 18 组与降维 LP 对照；降维实验覆盖 $K=3,5,\\ldots,101$。','body')
h('7.2　零相关的渐近保证与正相关的限制',2)
figure(Path('task_b2/part4/results/larger_K_information_bounds.png'),'Figure 1. Accuracy intervals at common p = 0.7; ensemble size uses a log scale. Shading denotes feasible ranges. The mutually independent reference is shown only at rho = 0 because it violates the rho = 0.2 constraints.')
rows=list(csv.DictReader((ROOT/'task_b2/part4/results/larger_K_bounds.csv').open()))
lookup={(int(r['K']),float(r['rho'])):r for r in rows}
tab=[['K','Marginal min.','Range: rho = 0','Range: rho = 0.2','Mutual ind.']]
for k in [3,5,13,51,101]:
 a,b=lookup[k,0.0],lookup[k,0.2]
 tab.append([k,f"{float(a['marginal_min']):.6f}",f"[{float(a['pair_min']):.6f}, {float(a['pair_max']):.6f}]",f"[{float(b['pair_min']):.6f}, {float(b['pair_max']):.6f}]",f"{float(a['independent_reference']):.6f}"])
table(tab,[35,75,137,137,WIDTH-384])
p(r'Table 2. Representative sizes. Correlation columns describe different feasible sets; mutual independence is an additional assumption. Values are rounded to six decimals.','caption')
p('共同边际为 $p$、两两零相关时，$\\operatorname{Var}(S)=Kp(1-p)$。式 (4) 的 Chebyshev 推导给出适用于所有相容分布的统一误差上界。因此固定 $p&gt;1/2$ 时，最坏准确率也趋于 1。有限 $K$ 下未必单调：$K=3$ 增至 5 时，下界由 $0.73$ 降至 $0.70$。','body')
p('固定 $1/2&lt;p&lt;1$、$0&lt;\\rho\\leq1$ 时，以概率 $\\rho$ 令全部指标共享同一个 Bernoulli$(p)$ 变量，否则令其相互独立。该相容分布的准确率趋于 $1-\\rho(1-p)&lt;1$，因此正相关下不能普遍保证趋于 1。表 2 给出 $K=101,\\rho=0.2$ 时的最坏值约为 $0.490365$。','body')

newpage('实验：异质边际与信息价值')
h('7.3　异质边际下的 pair information',2)
p('取 $\\mathbf p=(0.55,0.60,0.65,0.70,0.75,0.80,0.85)$、$\\lambda\\in[0,1]$。以概率 $1-\\lambda$ 令指标相互独立；以概率 $\\lambda$ 共享 $U\\sim\\mathrm{Uniform}[0,1]$，并令 $Z_i=\\mathbf1\\{U&lt;p_i\\}$。则','body')
eq(r'q_{ij}=(1-\lambda)p_i p_j+\lambda\min(p_i,p_j).',18,11)
p('该 mixture model 仅生成相容 moments 与参考准确率；LP 仍对全部相容联合分布优化。$\\lambda$ 表示 mixture weight，各 pairwise correlations 在异质边际下一般不同。依次比较仅知边际、再知六个相邻 pair moments、已知全部 21 个 pair moments。','body')
figure(Path('task_b2/part4/results/unequal_information_bounds.png'),'Figure 2. Nested information for seven heterogeneous classifiers: feasible intervals and reference accuracies (left), interval widths (right). Information is nested within each fixed lambda, not across different lambda values.')
hetero=list(csv.DictReader((ROOT/'task_b2/part4/results/unequal_nested_information.csv').open()))
tab=[['Known information (lambda = 0.35)','Lower','Upper','Width']]
names={'marginals':'Marginals only','chain_pairs':'Marginals + 6 chain pairs','all_pairs':'Marginals + all 21 pairs'}
for r in hetero:
 if float(r['lambda'])==.35:tab.append([names[r['information']],*[f"{float(r[x]):.6f}" for x in ['minimum','maximum','width']]])
table(tab,[190,(WIDTH-190)/3,(WIDTH-190)/3,(WIDTH-190)/3])
p(r'Table 3. Bounds for a fixed marginal vector and compatible pair moments at lambda = 0.35. Only the amount of revealed information changes.','caption')
p('全部 pair moments 将区间从 $[0.475,1]$ 缩至约 $[0.549958,0.931]$，宽度由 $0.525$ 降至 $0.381042$。剩余约 38.10 个百分点的宽度来自未识别的高阶依赖。','body')
p('独立分支准确率为 $0.880275$；共享 $U$ 的分支中，投票正确等价于 $U&lt;0.7$。故参考准确率为 $0.65\\times0.880275+0.35\\times0.7=0.81717875$，位于各区间内。达到上下界的联合分布均已保存。','body')


newpage('稳健加权：目标与基本定理')
h('8　稳健加权投票')
h('8.1　Strict-majority score 与 maximin objective',2)
p('如果可以在预测前选定权重，就需要在相同信息下比较不同规则。每条规则的下界是它对所有相容分布都能保证的得分。选择下界最大的规则，得到 maximin 设计。','body')
p('令 $\\mathcal P=\\{x\\geq0:Bx=b\\}$ 为非空 moment polytope。状态概率用 $x_z$，投票权重用 $w_i$；权重空间为 $\\Delta_K=\\{w\\geq0:\\sum_iw_i=1\\}$。定义','body')
eq(r'g_w(z)=\mathbf{1}\{w^{\top}z>1/2\},\quad L(w)=\min_{x\in\mathcal{P}}\sum_zg_w(z)x_z,\quad V=\max_{w\in\Delta_K}L(w).',19,10.4)
p('采用 strict-majority score：平票得分为 0。对 tie-free 规则，该得分就是分类正确性指标。允许单权重大于 $1/2$，因而包含单模型决策。本文不额外施加权重上限，也不允许负权重或预测翻转。','body')
h('8.2　Marginal-only 最优值',2)
p(r'<b>定理 6。</b> 只知道 $p_i\in[0,1]$，允许任意依赖时，')
eq(r'V=\max_i p_i.',20)
p('<b>证明。</b> 令 $U\\sim\\mathrm{Uniform}[0,1]$、$Z_i=\\mathbf1\\{U&lt;p_i\\}$，可满足全部边际。$U\\geq\\max_i p_i$ 时全部模型错误，因此同一分布使所有规则的准确率不超过 $\\max_i p_i$。取 $p_j=\\max_i p_i$、$w_j&gt;1/2$，则 $g_w(z)=z_j$，在每个相容分布下均达到 $p_j$。','body')
p('该结论覆盖 $p_i=0,1$。全部权重严格为正时仍可实现单模型规则。由于上界由同一对抗分布给出，对允许规则作固定随机混合也不能改进 marginal-only 保证。','body')
h('8.3　Tie-free dominance',2)
p('<b>引理 7（tie-free dominance）。</b> 任意 $w\\in\\Delta_K$ 均存在严格正的 tie-free 权重 $w^{\\prime}$，使 $g_{w^{\\prime}}(z)\\geq g_w(z)$ 对所有状态成立。','body')
p('<b>证明。</b> 原获胜状态有限，其正 margin 的最小值严格为正。充分小的扰动可保留这些胜利，同时进入 simplex 的 relative interior 并避开超平面 $\\sum_{i\\in J}w_i=1/2$（$J\\subseteq\\{1,\\ldots,K\\}$）。其余状态原得分为 0，因此得到逐状态支配。','body')
p('这些超平面划分出有限个区域，每个区域对应一条 Boolean voting rule。引理 7 允许只搜索 tie-free rules，并保证最大值可达到。若平票得分改为 $1/2$，该支配论证不再适用。','body')

newpage('稳健加权：完整分类与精确求解')
h('8.4　三／五模型的完整规则分类',2)
p('<b>命题 8。</b> 三模型的 tie-free 规则恰为三个单模型规则和等权 majority。若某个 $w_i&gt;1/2$，则由该模型决定；否则每个 $w_i&lt;1/2$，任意两权重之和大于 $1/2$，故为等权 majority。因此','body')
eq(r'V=\max\{p_1,p_2,p_3,L((1/3,1/3,1/3))\}.',21,11)
p(r'共同 $p,q$ 时，代入式 (12) 得 $V=\max\{p,q,6p-3q-2\}$，前提是式 (11) 的可行性条件成立。')
p(r'<b>命题 9。</b> 五模型恰有 81 条带编号的 tie-free 规则，分属表 4 的七种置换类型；各类均可由严格正权重实现。整数代表均除以权重总和归一化。')
table([['Rule type','Integer-weight representative','Labeled rules'],['Single classifier','(5, 1, 1, 1, 1)','5'],['No winning pair','(1, 1, 1, 1, 1)','1'],['One winning pair','(3, 3, 1, 1, 1)','10'],['Two-edge star','(5, 3, 3, 1, 1)','30'],['Three-edge star','(4, 2, 2, 2, 1)','20'],['Four-edge star','(3, 1, 1, 1, 1)','5'],['Triangle','(3, 3, 3, 1, 1)','10']],[155,200,WIDTH-355])
p('Table 4. All tie-free rules for five labeled classifiers. Odd integer sums exclude ties.','caption')
p(r'<b>证明。</b> 若有 singleton 获胜，得到五个单模型规则之一。否则所有 singleton 失败。由 self-duality $g_w(1-z)=1-g_w(z)$，四元组全胜，三元组由互补二元组决定。因此规则由 winning-pair graph 确定。任意两条 winning edges 必相交，否则四个权重之和严格大于 1。')
p(r'两两相交的边族只可能是 star 子图或 triangle。取边 $ab,ac$，不经过 $a$ 的边若与二者都相交，只能是 $bc$；与这三边都相交的边必为其中之一。故非单模型图只有无边、单边、二／三／四边 star 和 triangle，共 $1+10+30+20+5+10=76$ 条。表 4 的代表逐一实现这些图，加五条单模型规则得到 81。单模型与 four-edge star 的二元组判断可能相同，但 singleton 不同，须先分开。')
h('8.5　有限外层优化与 rational certificates',2)
p('只要两组权重在每种状态上作出相同决策，它们在任一相容分布下就有相同得分。因此每条不同的规则只需求解一次最坏情形。','body')
p('将规则 $r$ 在全部状态的得分排成向量 $c_r$。其 worst-case accuracy $L_r$ 及外层最优值满足','body')
eq(r'L_r=\min_{x\geq0,\,Bx=b}c_r^{\top}x=\max_{B^{\top}\eta\leq c_r}b^{\top}\eta,\qquad V=\max_r L_r.',22,11)
p('用 HiGHS 求候选解，再用有理算术验证 $Bx=b$、$x\\geq0$、$B^{\\top}\\eta\\leq c_r$ 和 $c_r^{\\top}x=b^{\\top}\\eta$，从而认证固定 LP 的最优值。全部认证后，外层精确比较分数；失败则标记未认证。解析分类、margin LP 枚举和独立 Boolean 枚举均得到 4／81 条规则。','small')

newpage('稳健加权：实验与最优性实例')
h('8.6　相同信息约束下的实验比较',2)
p('主实验含 14 组有理输入，取 $K=3,5$、共同 $p_i=0.7$ 或异质 $p_i=0.6+0.05(i-1)$，并改变已知 pair moments 的数量。除一个构造例外，moments 由式 (18) 生成。各规则共享同一组信息。以全体等权和最佳单模型作参照，再与最佳奇数等权子集比较，可以判断非均匀权重是否带来子集选择之外的收益。','body')
figure(Path('task_b2/part5/results/robust_design_comparison.png'),'Figure 3. Certified worst-case guarantees for four five-classifier scenarios. Each group uses the same information for all methods; the constructed case is an existence example.',width=WIDTH)
design=list(csv.DictReader((ROOT/'task_b2/part5/results/design_comparison.csv').open()))
picked=['equal70_K5_marginals','equal70_K5_pairs_lambda0','heterogeneous_K5_pairs_lambda0','constructed_star_example']
labels=['Equal p, marginals only','Equal p, pairwise independence','Unequal p, pairwise independence','Constructed star example']
tab=[['Scenario','Best single','Best odd subset','Weighted optimum']]
for name,label in zip(picked,labels):
 r=next(x for x in design if x['scenario']==name)
 tab.append([label,f"{float(r['best_single']):.6f}",f"{float(r['best_odd_subset_lower']):.6f}",f"{float(r['optimal_lower']):.6f}"])
table(tab,[190,85,95,WIDTH-370])
p('Table 5. Representative guarantees. Pairwise independence constrains second moments and does not impose mutual independence.','caption')
p('表 5 两组 pairwise-independence 场景中的改进均可由等权三模型子集实现：共同边际时任选三个模型，异质边际时选准确率最高的三个。这两例的收益来自子集选择。','body')
h('8.7　非均匀权重的严格收益',2)
p('构造例子的边际为 $\\mathbf p=(55/76,13/19,18/19,65/76,16/19)$，全部 pair moments 由附录 C 的生成分布确定。一个最优权重为 $w^{\\star}=(1,1,3,1,1)/7$，结果为','body')
eq(r'L_{\mathrm{uniform}}=15/19,\quad L_{\mathrm{best\ odd\ subset}}=18/19,\quad V=37/38.',23,10.8)
p('最佳单模型保证也为 $18/19$，故加权规则提高 $1/38$，约 2.63 个百分点。附录 C 的 dual polynomial 给该规则提供下界；同一个相容对抗分布给全部 tie-free 规则提供共同上界，二者形成 saddle point。此例经搜索筛选，仅作存在性论证。','body')

newpage('独立扩展：目标导向的信息获取')
h('9　独立扩展：Pair-moment queries')
h('9.1　固定规则下的最坏残余区间',2)
p('现在假定每查询一个模型对都要付出相同成本，且投票规则已经选定。选择查询时还不知道答案，因此按各种可能回答中最大的剩余区间宽度评价查询。','body')
p('固定等权 majority，并沿用第 6 节的状态顺序和得分向量 $c$。对当前非空 moment polytope $\\mathcal P$，定义准确率区间宽度','body')
eq(r'W(\mathcal{P})=\max_{x\in\mathcal{P}}c^{\top}x-\min_{x\in\mathcal{P}}c^{\top}x.',None,11)
p('Query $e=(i,j)$ 返回 $q_{ij}$。定义测量向量 $h_e=(z_i z_j)_z$；$H_Q$ 以 $h_e^{\\top}$（$e\\in Q$）为行。查询使准确率区间不增大；预测规则与实际准确率不变。','body')
p('所有回答来自同一未知分布 $x^{\\mathrm{true}}\\in\\mathcal P$。对 batch $Q$，回答为 $y=H_Qx^{\\mathrm{true}}$，后验集合为 $\\mathcal P_Q(y)=\\{x\\in\\mathcal P:H_Qx=y\\}$。定义 worst-case residual width $D_Q=\\max_{y\\in H_Q\\mathcal P}W(\\mathcal P_Q(y))$，省略其对当前 $\\mathcal P$ 的依赖。外层最小化 $D_Q$ 才构成 minimax query design；固定真实分布下的 realized width 则为 $W(\\mathcal P_Q(H_Qx^{\\mathrm{true}}))$。','body')
p(r'<b>命题 10（two-copy LP）。</b> 若 $\mathcal{P}$ 非空且包含归一化约束，则')
eq(r'D_Q=\max_{x^+,x^-\in\mathcal{P}}\{c^{\top}(x^+-x^-):H_Qx^+=H_Qx^-\}.',24,11)
p('<b>证明。</b> 每个后验集合的上下界分布共享回答，构成右侧可行解；反之，右侧可行分布对产生共同回答，其目标值不超过对应后验宽度。两个方向给出相等。概率单纯形与闭线性约束保证紧致，最优值可达到。','body')
p('若 $|y_e-h_e^{\\top}x^{\\mathrm{true}}|\\leq\\epsilon_e$，且误差集合为 coordinatewise box，则共同回答存在当且仅当两份分布的允许回答区间逐坐标相交。记 $\\epsilon=(\\epsilon_e)_{e\\in Q}$，式 (24) 的等式相应替换为','body')
eq(r'|H_Q(x^+-x^-)|\leq2\epsilon.',25)
p('式 (25) 的绝对值及不等式均逐坐标解释。该式不包含跨 query 的误差耦合，也不提供 finite-sample coverage。','body')
h('9.2　查询收益一般不满足 submodularity',2)
p('初始仅知 $\\mathbf p=(11/20,13/20,7/10,4/5,9/10)$。令 $e=(1,2)$、$f=(2,3)$，精确证书给出','body')
eq(r'D_{\varnothing}=D_{\{(i,j)\}}=7/15\ (1\leq i<j\leq5),\qquad D_{\{e,f\}}=5/12.',26,10.8)
p('令 $F(Q)=D_{\\varnothing}-D_Q$。则 $F(\\{f\\})-F(\\varnothing)=0$，而 $F(\\{e,f\\})-F(\\{e\\})=1/20$，违反 submodularity 的 diminishing returns 条件。因此不能直接套用相应 greedy 近似保证；该反例不判断具体 realized path 的优劣。','body')

newpage('独立扩展：策略、对照与研究边界')
h('9.3　Vote-width Query 与完整对照',2)
p('Vote-width Query（VWQ）是 myopic minimax query policy：按当前 $D_{\\{e\\}}$ 的数值最小值选择 query，再读取回答并更新 $\\mathcal P$；容差与 tie-break 见附录 D。它不使用未观测 moments，也不保证整个 query horizon 的全局最优性。','body')
p('五模型使用上一节边际，七模型使用 $\\mathbf p=(0.55,0.60,0.65,0.70,0.75,0.80,0.85)$。式 (18) 的 $\\lambda=0,0.35,0.7$ 生成六个真实分布。预算为六个 queries；基线包括 widest-pair（选择当前 $q_{ij}$ 可行区间最宽的 pair）、固定字典序和 24 个随机顺序。各策略共享同一真实分布。','body')
query=list(csv.DictReader((ROOT/'task_b2/research_extension/results/query_summary.csv').open()))
tab=[['K / lambda','VWQ','Widest pair','Fixed order','Random mean','All pairs']]
for r in query:
 tab.append([f"{r['K']} / {float(r['lambda']):.2f}",*[f"{float(r[v]):.6f}" for v in ['vote_width_width','widest_pair_width','lexicographic_width','random_mean','full_pair_width']]])
table(tab,[67]+[(WIDTH-67)/5]*5)
p('Table 6. Realized accuracy-interval widths after six queries; lower is better. The all-pairs reference uses 10 or 21 queries. Random means use 24 fixed-seed orders, not statistical replications of data.','caption')
p('VWQ 的 realized width 相对 random mean 为四胜二负，相对 widest-pair 为二胜四负。它没有稳定优势；worst-case 目标、myopic 决策和评分平手可能影响实际表现。','body')
h('9.4　相关工作与适用条件',2)
p('C-bound 与 second-order PAC-Bayes 利用模型质量和二阶信息分析、学习 majority vote [6,7]；Delage-Ye 将 moment uncertainty 用于 data-driven robust optimization [10]。本节研究固定规则下的 moment acquisition，不把使用二阶信息本身作为创新点。','body')
p('Goal-oriented design 直接优化目标量的不确定性 [8]。更接近的 Ben Abdallah 等 [9] 已研究 set uncertainty 下的 minimax/Bayesian myopic queries，采用 yes/no local-bound 与 pairwise-comparison queries。本文查询返回实值 pair moments；协议差异不足以排除一般框架等价。','body')
p('若同一有标签数据集上的全部模型预测已知，所有 pair estimates 通常可一次计算。逐 pair budget 因而需要额外的联合调用、通信或测量成本；本文尚未验证这种成本场景。','body')

newpage('整体验证、局限与结论')
h('10　验证与局限')
p('解析证明覆盖所述参数范围；有理 primal-dual 证书认证指定 LP 的最优值。全局权重最优性另依赖完整规则分类及外层精确比较。表 7 汇总已执行的交叉验证。','body')
table([['Component','Executed coverage','Evidence'],['Independent baseline','55 enumerations; 336 identities; 5050 grid points','Exact + numerical'],['Marginal bounds','105 equal-p; 674 general-p construction / LP checks','Exact + numerical'],['Three-classifier moments','2935 inputs: 1077 feasible, 1858 infeasible','Analytic + numerical'],['Unified moment LP','299 problem calls; full K <= 13; symmetric K <= 101','Primal / dual checks'],['Robust design','14 scenarios; 700 inner LP certificates','Rational certificates'],['Independent design audit','46 scenarios; 1955 rule-lower certificates','Independent cross-check'],['Pair-query extension','3992 LP calls; 14 counterexample certificates','Numerical + rational']],[115,230,WIDTH-345])
p('Table 7. Verification coverage. Checks and scenarios overlap; counts are not independent statistical sample sizes. Infeasibility classifications from floating-point LPs are not exact Farkas certificates.','caption')
p('完整／降维 LP 与解析公式的最大偏差为 $5.92\\times10^{-13}$；稳健设计独立实现的最优值差不超过 $4.44\\times10^{-16}$；查询模块最大数值残差为 $1.33\\times10^{-13}$。这些诊断不替代有理最优性证书，认证范围见附录 D。','body')
h('10.1　适用边界',2)
p('研究对象为固定二分类器。等权理论覆盖奇数 $K$；完整加权设计仅实现 $K=3,5$，采用平票得分为 0 的 strict-majority rule。一般状态空间随 $K$ 指数增长；$K=101$ 的结果依赖完全对称输入和等权目标。','body')
p('实验使用构造分布与 population moments，未包含训练数据、moment 估计误差或样本外保证。搜索选例仅证明严格改进可能存在，查询实验也未确立普遍优势。权重与查询的联合设计、finite-sample uncertainty 和实际查询成本尚未处理。','body')
h('11　结论')
p('边际与 pair moments 通常只能识别准确率区间。仅知边际时，加权投票的 maximin value 等于最佳单模型准确率；额外 pair moments 可支持严格改进，并在三／五模型下获得全局最优性证书。固定规则的信息查询可能具有协同收益，其保证缩减量一般不满足 submodularity。','body')

newpage('附录 A：一般边际的可达到性')
h('附录 A　定理 3 的完整可达到性证明')
p('将给定边际分解为投票恒正确与恒错误两支，可构造达到式 (7) 下界的有限联合分布。','body')
h('A.1　控制总正确数的构造引理',2)
p('<b>引理。</b> 任取 $v\\in[0,1]^K$，存在二元随机向量 $Z$，满足 $\\mathbb EZ_i=v_i$ 且 $\\sum_iZ_i\\in\\{\\lfloor\\mu\\rfloor,\\lceil\\mu\\rceil\\}$，其中 $\\mu=\\sum_i v_i$。','body')
p('<b>证明。</b> 令 $\\beta_0=0$、$\\beta_i=\\sum_{j=1}^i v_j$、$I_i=[\\beta_{i-1},\\beta_i)$。取 $U\\sim\\mathrm{Uniform}[0,1)$，令 $Z_i$ 为格点 $U+\\ell$（$\\ell\\in\\mathbb Z$）落入 $I_i$ 的数量。区间长度不超过 1，故 $Z_i\\in\\{0,1\\}$；随机平移使期望等于区间长度 $v_i$。全部区间组成 $[0,\\mu)$，其中格点数仅取 $\\lfloor\\mu\\rfloor,\\lceil\\mu\\rceil$。按 $\\beta_i$ 的小数部分分割 $[0,1)$，每段对应一个固定状态，段长即其概率。','body')
h('A.2　拆分为投票恒正确与恒错误两个分支',2)
p('令式 (7) 右侧为 $\\alpha$，先取 $0&lt;\\alpha&lt;1$。记 $(a)_+=\\max(a,0)$，定义','body')
eq(r'v_i^+=\frac{\min(p_i,\alpha)}{\alpha},\qquad v_i^-=\frac{(p_i-\alpha)_+}{1-\alpha},\qquad p_i=\alpha v_i^++(1-\alpha)v_i^-.','A1',11)
p('<b>投票恒错误的分支。</b> 令 $J=\\{i:p_i&gt;\\alpha\\}$、$j=|J|$。若 $j\\leq m-1$，则 $\\sum_i v_i^-\\leq j\\leq m-1$。若 $j\\geq m$，$J$ 对应最大的 $j$ 个边际，由 $\\alpha$ 的定义得','body')
eq(r'\sum_{i\in J}p_i\leq m-1+(j-m+1)\alpha,','A2',11)
eq(r'\sum_i v_i^-=\frac{\sum_{i\in J}p_i-j\alpha}{1-\alpha}\leq m-1.','A3',11)
p('由引理，存在边际为 $v^-$、正确数始终不超过 $m-1$ 的分布，投票恒错误。','body')
p(r'<b>投票恒正确的分支。</b> 取一个使式 (7) 取得正最大值的 $j_*\geq m$。若 $j_*=m$，则 $\alpha=P_m-(m-1)\leq p_{(m)}$。若 $j_*&gt;m$，记 $r_j=(P_j-m+1)/(j-m+1)$，利用 $r_{j_*-1}\leq\alpha=r_{j_*}$ 得')
eq(r'r_{j_*-1}-\alpha=\frac{\alpha-p_{(j_*)}}{j_*-m}\leq0.','A4',11)
p('因此至少 $m$ 个边际不小于 $\\alpha$，相应 $v_i^+=1$。固定这些模型正确，其余按所需边际生成，投票恒正确。以概率 $\\alpha$、$1-\\alpha$ 混合两支，式 (A1) 保证边际为 $p_i$，投票准确率恰为 $\\alpha$。','body')
h('A.3　端点',2)
p('$\\alpha=0$ 时，由 $j=K$ 得 $\\sum_i p_i\\leq m-1$，用引理构造恒错误投票。$\\alpha=1$ 时存在 $j\\geq m$ 使 $P_j=j$，至少 $m$ 个边际为 1，投票恒正确。构造也覆盖 $K=1$。','body')

newpage('附录 B：显式构造与边界解释')
h('附录 B　可逐项核对的构造与边界')
h('B.1　同一组两两信息对应不同投票准确率',2)
p('表 B1 的三列分布均满足 $K=3,p=0.7,\\rho=0$，即各边际为 0.7、各 pair moment 为 0.49，但投票准确率不同。','body')
table([['Correctness pattern','Minimizing law','Independent law','Maximizing law'],['000','0.000','0.027','0.090'],['001','0.090','0.063','0.000'],['010','0.090','0.063','0.000'],['100','0.090','0.063','0.000'],['011','0.120','0.147','0.210'],['101','0.120','0.147','0.210'],['110','0.120','0.147','0.210'],['111','0.370','0.343','0.280'],['Vote accuracy','0.730','0.784','0.910']],[WIDTH/4]*4)
p(r'Table B1. Fixed first and second moments permit different accuracies through third-order dependence. All displayed probabilities are exact terminating decimals.','caption')
h('B.2　在一个固定联合分布中添加模型会变差',2)
p('取五模型分布：以概率 $1/2$ 全部正确，否则均匀选择两个模型正确。每个边际为 $1/2+(1/2)(2/5)=0.7$。五模型投票准确率为 $0.5$；前三模型在第二分支以概率 $\\binom{3}{2}/\\binom{5}{2}=3/10$ 获胜，故准确率为 $1/2+(1/2)(3/10)=0.65$。增加两个同样准确的模型使实际准确率由 0.65 降至 0.5。','body')
h('B.3　何时两两信息恰好足够，以及相关性的非单调性',2)
p('三模型具有相容的共同 $p,q$，且 $0&lt;p&lt;1$ 时，区间宽度为 $2(t_+-t_-)$。比较式 (10) 的分段线性端点可得：准确率唯一当且仅当 $q=q_{\\min}$ 或 $q=p$；内部 $q_{\\min}&lt;q&lt;p$ 的宽度严格为正。该判据限于此设定。','body')
p('固定 $p=0.7$ 时，$\\rho=-3/7,2/7,1$ 对应的最坏准确率分别为 $1,0.55,0.7$。因此最坏准确率并非相关系数的全局单调函数。','body')
h('B.4　计算规模的含义',2)
p('$K=13$ 时，完整模型有 8192 个变量，计数模型有 14 个；$K=101$ 时计数模型有 102 个。其解可还原为 $x_z=a_s/\\binom{K}{s}$（$\\sum_i z_i=s$），无需枚举全部 $2^K$ 个状态。','body')


newpage('附录 C：加权设计的精确 saddle point')
h('附录 C　Saddle-point certificate')
p('表 C1 的生成分布 $x^{(0)}$ 确定全部 $p_i,q_{ij}$；$x^{\\star}$ 是具有相同 moments 的对抗分布。未列状态概率均为零，模型 1 对应最高位。','body')
from fractions import Fraction as F
counts=json.loads((ROOT/'task_b2/part5/search_example.json').read_text())['counts']
saddle=json.loads((ROOT/'task_b2/part5/results/star_saddle_certificate.json').read_text())
tab=[['State','Generating law','Common adversarial law']]
for i,(count,mass) in enumerate(zip(counts,saddle['common_adversarial_distribution'])):
 if count or F(mass):tab.append([f'{i:05b}',str(F(count,sum(counts))),mass])
table(tab,[WIDTH/3]*3)
p('Table C1. Two rational distributions with identical first and second moments. Unlisted states have zero mass.','caption')
p('两列均归一化，边际为 $\\mathbf p=(55/76,13/19,18/19,65/76,16/19)$。记 $g_\\star=g_{w^\\star}$，其中 $w^\\star=(1,1,3,1,1)/7$。定义 dual polynomial','body')
eqblock([r'h(z)=-3+2z_1-2z_2+3z_3+2z_4+2z_5',
         r'\qquad+z_1z_2-z_1z_3-z_1z_4-z_1z_5+z_2z_4+z_2z_5',
         r'\qquad-z_3z_4-z_3z_5-z_4z_5.'],'C1',11)
p('全部 32 个状态均满足 $h(z)\\leq g_\\star(z)$，而指定 moments 给出 $\\mathbb Eh(Z)=37/38$，故 $L(w^\\star)\\geq37/38$。在 $x^\\star$ 下，全部 81 条 tie-free 规则的准确率均不超过 $37/38$；引理 7 将此上界推广到含平票规则。因此 $V=37/38$，构成 saddle point。该例中，规则的固定随机混合也不能改进此值。','body')
p('在 $x^{(0)}$ 下，$g_\\star$ 的准确率为 1；稳健保证为 $37/38$。该例由 seed 20261025 的至多 120 次整数计数搜索获得，在零基 trial 99 首次超过全部奇数等权子集，不能作为平均收益证据。','small')

newpage('参考文献')
h('参考文献')
refs=[
'[1] B. Rüger. Das maximale Signifikanzniveau des Tests: „Lehne H<sub>0</sub> ab, wenn k unter n gegebenen Tests zur Ablehnung führen“. <i>Metrika</i>, 25:171-178, 1978. <link href="https://doi.org/10.1007/BF02204362" color="#194B65">doi:10.1007/BF02204362</link>.',
'[2] Arjun Kodagehalli Ramachandra and Karthik Natarajan. <i>Tight Probability Bounds with Pairwise Independence</i>. arXiv:2006.00516v4, 2021. <link href="https://arxiv.org/html/2006.00516v4" color="#194B65">arXiv:2006.00516v4</link>.',
'[3] Theodore Hailperin. Best Possible Inequalities for the Probability of a Logical Function of Events. <i>The American Mathematical Monthly</i>, 72(4):343-359, 1965. <link href="https://doi.org/10.1080/00029890.1965.11970533" color="#194B65">doi:10.1080/00029890.1965.11970533</link>.',
'[4] D. Di Cecco. A geometric approach to a class of optimization problems concerning exchangeable binary variables. <i>Statistics &amp; Probability Letters</i>, 81(3):411-416, 2011. <link href="https://doi.org/10.1016/j.spl.2010.11.016" color="#194B65">doi:10.1016/j.spl.2010.11.016</link>.',
'[5] Josep Freixas, Marc Freixas, and Sascha Kurz. <i>Characterization of threshold functions: state of the art, some new contributions and open problems</i>. arXiv:1603.00329v2, 2017. <link href="https://arxiv.org/abs/1603.00329v2" color="#194B65">arXiv:1603.00329v2</link>.',
'[6] Pascal Germain, Alexandre Lacasse, François Laviolette, Mario Marchand, and Jean-Francis Roy. Risk Bounds for the Majority Vote: From a PAC-Bayesian Analysis to a Learning Algorithm. <i>JMLR</i>, 16:787-860, 2015. <link href="https://arxiv.org/abs/1503.08329" color="#194B65">arXiv:1503.08329</link>.',
'[7] Andrés R. Masegosa, Stephan S. Lorenzen, Christian Igel, and Yevgeny Seldin. Second Order PAC-Bayesian Bounds for the Weighted Majority Vote. <i>NeurIPS</i>, 33, 2020. <link href="https://proceedings.neurips.cc/paper/2020/hash/386854131f58a556343e056f03626e00-Abstract.html" color="#194B65">Conference proceedings</link>.',
'[8] Ahmed Attia, Alen Alexanderian, and Arvind K. Saibaba. Goal-Oriented Optimal Design of Experiments for Large-Scale Bayesian Linear Inverse Problems. <i>Inverse Problems</i>, 34(9):095009, 2018. <link href="https://arxiv.org/html/1802.06517v2" color="#194B65">arXiv:1802.06517v2</link>.',
'[9] N. Ben Abdallah, S. Destercke, and M. Sallak. Easy and optimal queries to reduce set uncertainty. <i>European Journal of Operational Research</i>, 256(2):592-604, 2017. <link href="https://doi.org/10.1016/j.ejor.2016.06.038" color="#194B65">doi:10.1016/j.ejor.2016.06.038</link>.',
'[10] Erick Delage and Yinyu Ye. Distributionally Robust Optimization under Moment Uncertainty with Application to Data-Driven Problems. <i>Operations Research</i>, 58(3):595-612, 2010. <link href="https://web.stanford.edu/~yyye/distRobOpt_OR_rev0.pdf" color="#194B65">Author-hosted preprint</link>.'
]
for r in refs:p(r,'ref')

newpage('附录 D：复现与证据范围')
h('附录 D　复现与认证范围')
h('D.1　计算环境与数据生成',2)
p('环境为 Python 3.12.14、NumPy 2.5.4、SciPy 1.18.1、Matplotlib 3.11.2、nbformat 5.11.1、nbclient 0.11.0。LP 的 primal/dual feasibility tolerance 为 $10^{-9}$，结果检查阈值为 $10^{-7}$。边际测试使用 seed 20261018；加权选例和 query orders 使用 seed 20261025。区间均由 LP 计算，不以 Monte Carlo 估计。','body')
p('配套代码保存依赖版本、实验入口、已执行 Notebook、输入 moments、极值分布及验证摘要。保持模块相对结构并运行实验入口即可复现；正文图表读取同一运行的输出。','body')
h('D.2　证书与浮点结果的区别',2)
p('加权主实验含 672 个固定规则最坏准确率的最优性证书及 28 个等权上下界证书。独立检查在 46 个场景验证 1,955 个规则下界证书，并检查 438 个含平票权重的逐状态支配。场景有交叠，不合并为独立样本量。有理重建必须通过原输入的 primal/dual 检查；否则标记未认证。全部认证后以 Fraction 比较外层目标。浮点 infeasible 判定未附 Farkas certificate。','body')
p('查询反例记录 14 个证书：$\\varnothing,\\{e\\},\\{f\\},\\{e,f\\}$ 及十个 singleton sets，其中 $\\{e\\},\\{f\\}$ 重复。核验从 32 个状态重建约束，并确认有理右端等于指定 moments。45 个 two-query batches 另作数值比较，未全部精确认证。','body')
p('Query policy 用 $10^{-9}$ 平手容差及字典序 tie-break，返回所选 query 的实际评分。Random mean 基于 24 条顺序；配套曲线的 10%-90% 区间为经验分位数，不是 confidence interval。固定 $\\{e,f\\}$ 的每-query 误差上界取 $0,0.02,0.08$ 时，worst-case residual width 约为 $0.416667,0.443333,0.466667$。','body')
h('D.3　文献与工具说明',2)
p('[2] 的公开全文用于核对排序界和 moment LP；其余文献按公开摘要、元数据或相关章节核对。[9] 仅取得摘要、引言和部分摘录，未取得完整正文，因此查询 formulation 的文献优先性仍未确立。','body')
p('使用 OpenAI Codex 辅助推导、检索、代码与写作，并由独立代理审查及交叉核验。','body')


class AuditDoc(SimpleDocTemplate):
 def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.locations=[]
 def afterFlowable(self,f):
  if isinstance(f,Paragraph):
   text=f.getPlainText();self.locations.append({'page':self.page,'text':text[:160]})
   if f.style.name=='h1':
    key=f'h{len(self.locations)}';self.canv.bookmarkPage(key);self.canv.addOutlineEntry(text,key,0,False)

def footer(c,doc):
 c.saveState()
 if doc.page>1:
  c.setFont('Song',8);c.setFillColor(MUTED);c.drawString(LEFT,PAGE_H-31,'依赖不确定性下的集成投票')
  c.setFont('Times',8);c.drawRightString(PAGE_W-RIGHT,PAGE_H-31,'DSAA2011 · B2')
  c.setStrokeColor(colors.HexColor('#B6BFC6'));c.setLineWidth(.35);c.line(LEFT,PAGE_H-38,PAGE_W-RIGHT,PAGE_H-38)
 c.setFont('Times',9);c.setFillColor(MUTED);c.drawCentredString(PAGE_W/2,29,str(doc.page))
 c.restoreState()

doc=AuditDoc(str(PDF),pagesize=(PAGE_W,PAGE_H),rightMargin=RIGHT,leftMargin=LEFT,topMargin=TOP,bottomMargin=BOTTOM,title='依赖不确定性下的集成投票：Sharp Bounds、稳健加权与信息获取',author='DSAA2011 B2 research manuscript',subject='Sharp probability bounds, certified robust voting, and goal-directed pair information acquisition')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
reader=PdfReader(str(PDF))
audit={'pages':len(reader.pages),'planned_pages':planned,'sections':page_sections,'paragraph_locations':doc.locations,'pdf':str(PDF),'source_results':'task_b2/part1..part5/results; task_b2/research_extension/results','main_text_pages':13}
(TMP/'layout_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'pdf':str(PDF),'pages':len(reader.pages),'planned_pages':planned,'bytes':PDF.stat().st_size},ensure_ascii=False))
for i,page in enumerate(reader.pages,1):
 text=page.extract_text();print(i,len(text),text.replace('\n',' ')[:100])
