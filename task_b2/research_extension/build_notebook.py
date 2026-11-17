"""Build the independent research notebook; execute_notebook.py adds outputs."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parent
cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r"""# Independent research extension: Goal-directed pair-moment queries

**固定 majority vote 的信息获取：two-copy LP、查询协同与可复现实验**  
2026-10-25 · 与 Part 5 的投票权重优化独立

**摘要。** 已知个体准确率时，少量 pair moments 应当优先测量哪几个？我们固定二分类中的等权 majority rule，将目标定义为查询后 accuracy interval 的最坏残余宽度，并给出一个 two-copy linear program。该表示也适用于逐坐标 bounded errors。一个有理数反例表明，单个 query 的最坏改善可以全部为零，但两个 query 联合使用可带来严格改善，因此查询收益通常不满足 submodularity。我们实现称为 **Vote-width Query (VWQ)** 的目标导向策略，在 6 组合成设置中与 widest-pair、固定顺序和 24 个随机顺序比较。结果有胜有负；当前成果是有理论解释的研究原型，尚不足以支持方法普遍优越或文献首创的结论。

**Abstract.** We study which pair moments to acquire when the voting rule is fixed. A two-copy linear program exactly characterizes the worst remaining accuracy width after a batch of moment queries, including coordinatewise bounded observation errors. A rationally certified counterexample disproves submodularity of the guaranteed width reduction. A small reproducible benchmark evaluates a myopic minimax query policy and reports both improvements and failures. The results establish a research prototype rather than state-of-the-art empirical performance or priority over existing work.
""")

md(r"""## 1. 候选方向与文献位置

| Candidate | 已有研究基础 | 本项目取舍 |
|---|---|---|
| Finite-sample moment uncertainty | Delage–Ye 将 moment uncertainty 与 data-driven DRO 联系起来 [1] | 重要，但需要同时覆盖 marginals、所有自适应选择的 pairs，并明确数据拆分；本模块仅实现 deterministic error bands，不把它当作统计保证。 |
| C-bound / second-order PAC-Bayes | C-bound 使用平均质量与 disagreement；后续工作利用 second-order risk 改善 weighted majority vote [2,3] | 很适合作为未来数据驱动基线；“使用二阶信息”本身没有新颖性。与 P5 的 population minimax 权重问题也不同。 |
| Goal-directed pair acquisition | Goal-oriented design 直接减少 quantity of interest 的不确定性 [4]；集合不确定性查询已有近邻工作 [5] | 本模块选择该方向：目标是固定 majority accuracy 的可行区间，约束是 moment polytope，query 是 pair joint correctness。 |

联合概率上的 moment LP 属于成熟框架，[6, §1.1] 明确给出了含一阶与二阶约束的 Bernoulli 概率 LP。我们将它与目标导向查询相结合；**two-copy 重写是直接的集合优化推导，不应包装成一个全新的一般优化原理**。与 [4] 的 Bayesian linear inverse problem、posterior covariance criteria 相比，此处使用集合不确定性和最坏区间宽度，不指定 joint law 的 prior。

[5] *Easy and optimal queries to reduce set uncertainty* 是需要优先精读的近邻。出版商可读的 abstract、introduction 和 section snippets 已显示：该文以 minimax/Bayesian criteria 自适应减少输出集合不确定性，采用 local-bound 与 pairwise-comparison 的 yes/no queries。我们的 oracle 返回 real-valued pair moments，且信息状态是 joint-probability polytope；这说明 query protocol 不同，但不能据此排除一般框架或推导的等价性。本次尚未获取该文完整正文。当前可声称的是本项目完成了具体 formulation、证明、非 submodular 反例和可复现 prototype；**尚未完成足以支持“首次提出”或 A 类会议创新性的系统 novelty audit**。
""")

md(r"""## 2. 问题与 oracle 假设

固定奇数 $K$、二分类器及等权严格多数规则。令 $Z_i=1$ 表示分类器 $i$ 预测正确，$z\in\{0,1\}^K$，联合分布的质量向量为 $x$。二分类保证 majority 正确等价于超过半数分类器正确；不能原样推广到 multiclass。

记 $c_z=\mathbf 1\{\sum_i z_i\ge(K+1)/2\}$。当前信息定义一个**非空** polytope
$$\mathcal P=\{x\ge0: Bx=b,\;Gx\le d\},\qquad \mathbf 1^\top x=1.$$
其中包含准确的 population marginals $p_i=E[Z_i]$，以及已获得的 exact pair moments 或 deterministic bands。未测量的 pairs 不加约束；尤其不补成独立。

其 accuracy interval 及宽度为
$$L(\mathcal P)=\min_{x\in\mathcal P}c^\top x,\quad U(\mathcal P)=\max_{x\in\mathcal P}c^\top x,\quad W(\mathcal P)=U-L.$$
每个 query $e=(i,j)$ 的向量为 $h_e(z)=z_i z_j$。**Exact oracle** 返回 $q_e=h_e^\top x_\star$，其中 $x_\star\in\mathcal P$ 是同一个固定、未知的真实 joint law。模型没有预先给选择算法看 $x_\star$ 或未查询的 moments。

本模块衡量的是**信息增益**，并不改变 classifier predictions 或提高真实 accuracy。若所有模型在同一批有标签数据上的预测均已保存，则所有 pair estimates 通常可以一起计算，逐 pair query budget 没有自然优势。本问题需要 joint evaluations、分布式访问或测量存在实际成本等额外动机。我们尚未在真实应用中验证这些成本。
""")

md(r"""## 3. Two-copy theorem

对一个预先选定的 batch $Q$，令 $H_Q$ 的每行为 $h_e^\top$。Exact response 为 $y$ 时，posterior feasible set 为
$$\mathcal P_Q(y)=\{x\in\mathcal P:H_Qx=y\}.$$
这里只对非空 posterior sets 取最大值。定义最坏残余宽度
$$D_Q(\mathcal P)=\max_{y\in H_Q\mathcal P} W(\mathcal P_Q(y)).$$

**命题 1（two-copy 表示）。** 当 $\mathcal P$ 非空、包含概率归一化约束时，
$$D_Q(\mathcal P)=\max_{x^+,x^-\in\mathcal P}\{c^\top(x^+-x^-):H_Qx^+=H_Qx^-\}.\tag{1}$$

**证明。** 对每个可行 response $y$，posterior 的两个端点 $x^+,x^-$ 均满足式 (1)，所以 posterior width 不超过右侧最优值。反过来，式 (1) 的每一对可行分布共享 response $y=H_Qx^+=H_Qx^-$，因此其目标值不超过对应 posterior width。两个方向给出相等。概率单纯形及闭线性约束保证可行集紧；右侧可行且达到最大值，最优分布对的共同 response 也达到左侧最大值。$\square$

因此，无需网格化 response 的连续取值空间，只需一个含 $2^{K+1}$ 个非负变量的 LP 即可评估一个 batch。该 reformulation 不解决 exponential state space；若未知 pairs 数为 $m$，穷举预算 $b$ 仍需 $\binom{m}{b}$ 个 LP。

**策略。** VWQ 在当前 $\mathcal P$ 上枚举 singleton queries，选择数值上最小的 $D_{\{e\}}$，观察 response 后更新 polytope。每一步是 one-step minimax design；重复执行不等于整个 query horizon 的最优 adaptive policy。实现用 $10^{-9}$ 的并列容差和 lexicographic tie-break。所有候选分数被保存，不使用未来 oracle responses。

**两种评价不可混淆。** $D_Q$ 是先选 query、再对所有可能响应取最坏值的量；实验曲线 $W(\mathcal P_Q(H_Qx_\star))$ 则取决于指定的真实 oracle law。后者总不超过前者，但 one-step minimax 最好不意味着在每个真实 law 上的 realized width 最好。
""")

md(r"""## 4. Bounded-error oracle

设每个 query 返回 $y_e$，并保证 $|y_e-h_e^\top x_\star|\le\epsilon_e$。误差模型是各坐标可独立变化的 box；不额外规定跨 query 的误差耦合。此时
$$\mathcal P_Q^\epsilon(y)=\{x\in\mathcal P: |H_Qx-y|\le\epsilon\}.$$

**命题 2。** 对所有非空后验集合的最坏宽度等于
$$D_Q^\epsilon(\mathcal P)=\max_{x^+,x^-\in\mathcal P}\{c^\top(x^+-x^-):|H_Q(x^+-x^-)|\le2\epsilon\}.\tag{2}$$

**证明。** 两个分布可产生同一响应，恰好要求每一坐标的区间 $[h_e^\top x^+-\epsilon_e,h_e^\top x^++\epsilon_e]$ 与对应 $x^-$ 区间相交，等价于式 (2) 的约束。充分性也可取 $y=H_Q(x^++x^-)/2$。随后套用命题 1 的双向比较。误差坐标若受额外联合限制，单独的逐坐标条件一般不再充分。$\square$

直接得到：增加 query 不增大最坏宽度；增大 $\epsilon$ 不减小最坏宽度。**这不是 finite-sample coverage theorem。** 若用 empirical moments，须另行构造同时有效的 marginal/pair confidence regions，并处理 adaptive selection；此处没有给出这一步，也不把 Hoeffding 类型的单次区间自动当作全过程保证。
""")

md(r"""## 5. 一个严格的 query synergy 反例

取
$$K=5,\qquad p=(11/20,13/20,7/10,4/5,9/10),$$
初始仅知 marginals。令 $e=(1,2)$、$f=(2,3)$（此处 indices 从 1 开始）。我们计算并以**有理 primal-dual certificates**核验：
$$D_\varnothing=\frac7{15},\qquad D_{\{g\}}=\frac7{15}\quad\text{对全部 10 个 pairs }g,$$
$$D_{\{e,f\}}=\frac5{12},\qquad \frac7{15}-\frac5{12}=\frac1{20}.$$
令 guaranteed reduction 为 $F(Q)=D_\varnothing-D_Q$。增加约束使 $F$ 单调非减，但
$$F(\{f\})-F(\varnothing)=0 < \frac1{20}=F(\{e,f\})-F(\{e\}).$$
这违反 submodularity 的 diminishing-returns inequality。该反例说明不能直接套用 monotone submodular greedy 的经典近似结论，也说明多个 queries 可以有协同作用；它**不说明 greedy 在本例中的每条 realized path 都失败**。

`exact_synergy_certificates.json` 保存 14 个证书（empty/e/f/ef 及全部 10 个 singleton，其中 e、f 重复用于清晰核对）。验证将 primal feasibility、dual feasibility 和目标值相等全部放在 `Fraction` arithmetic 下执行。证书 RHS 显式核对为上面的指定有理 marginals（两个 copies），附加 response matching RHS 均为 0。通用的 rational reconstruction 只证明它所重构的有理 LP，不能未经核对就用于任意浮点输入。

另穷举全部 45 个 two-query batches，数值最小值为 $5/12$；这里仅给指定 $\{e,f\}$ 的精确证书，**不把所有 45 个浮点求解自动升级成精确的 batch global optimality 证书**。
""")

code(r"""from pathlib import Path
import json, csv, sys
from IPython.display import display, Markdown, Image
ROOT=Path.cwd()
assert (ROOT/'pair_query.py').exists(), 'Run in research_extension/'
from pair_query import AUDIT
from run_pair_query_experiments import main
AUDIT.update(LP_calls=0, maximum_numerical_residual=0.0)
verification, summary = main()
""")

code(r"""synergy=json.loads((ROOT/'results/synergy_summary.json').read_text())
display(synergy)
""")

md(r"""## 6. 完整 synthetic benchmark

预先固定两组 marginals：$K=5$ 用上一节向量，$K=7$ 用 $(.55,.60,.65,.70,.75,.80,.85)$。每组取 $\lambda\in\{0,.35,.7\}$，共 6 个场景。Oracle law 是两个合法 joint laws 的 mixture：以概率 $1-\lambda$ 独立生成 $Z_i\sim\mathrm{Bernoulli}(p_i)$，以概率 $\lambda$ 生成共同 $U\sim\mathrm{Uniform}(0,1)$ 并令 $Z_i=1\{U\le p_i\}$。因此所有 moments 来自同一个可行分布；此处均为 population quantities，没有抽样误差。

预算为 6 个 queries；比较 VWQ、当前 pair 自身可行区间最宽的 widest-pair、lexicographic 固定顺序、24 个固定 seed 随机顺序。所有方法读取同一个 oracle，选择阶段看不到未观测 moments。Random shading 是这 24 条路径的 empirical 10%–90% 分位区间，**不是 confidence interval**；只适用于本次有限随机顺序样本。图中 all-pairs line 使用全部 moments，是信息基准，总共需要 10 或 21 个 queries。

代码对每一步检查 true accuracy 在 posterior interval 内、观测后宽度不增加，以及 realized width 不超过所选 query 的 two-copy 数值界。另用随机可行 joint laws 在 $K=3,5,7$ 检验与 Part 4 的独立 range solver 一致、最坏 response 的 attainment、抽取 responses 的 upper-bound 性质和 bounded-noise 版本。
""")

code(r"""columns=['scenario','vote_width_width','widest_pair_width','lexicographic_width','random_mean','full_pair_width']
labels=['Scenario','VWQ','Widest pair','Lexicographic','Random mean','All pairs']
lines=['|'+'|'.join(labels)+'|','|'+'|'.join(['---']*len(labels))+'|']
for row in summary:
    lines.append('|'+'|'.join(str(row[c]) if c=='scenario' else f'{row[c]:.6f}' for c in columns)+'|')
display(Markdown('\n'.join(lines)))
display(Image(filename=str(ROOT/'results/pair_query_paths.png')))
""")

md(r"""**结果解读。** 在预算 6 下，VWQ 在 6 个场景中有 4 个宽度小于随机顺序的平均值、2 个大于；它对 widest-pair 仅 2 胜 4 负。在 $K=7,\lambda=.35$ 时，VWQ 为 0.460813，widest-pair 为 0.488875，random mean 为 0.511708；而在 $K=7,\lambda=0$ 时，VWQ 为 0.474375，widest-pair 为 0.407500，random mean 为 0.457934。

因此不能宣称 VWQ 的 realized performance 普遍更好。保守最坏目标、one-step horizon 和大量完全相同的 minimax scores 都可能限制 query selection；lexicographic ties 使部分路径与固定顺序一致。已证明的最坏界和非 submodular 反例，比这组小实验的平均优劣更可靠。这里没有数据集上的 test accuracy 提升，也没有显著性结论。
""")

code(r"""with (ROOT/'results/bounded_noise_sensitivity.csv').open() as f:
    noise=list(csv.DictReader(f))
display(Markdown('| Error bound per query | Worst remaining width |\n|---|---|\n'+'\n'.join(
    f"| {float(r['epsilon_per_pair']):.4f} | {float(r['worst_remaining_width']):.6f} |" for r in noise)))
display(verification)
""")

md(r"""**噪声敏感性。** 对反例中的固定 batch $\{(1,2),(2,3)\}$，共同 error bound 从 0 增至 0.02 时，最坏宽度从 0.416667 增至 0.443333；增至 0.08 时回到未查询的 0.466667。查询精度不足会抹去有保证的信息收益；这强化了未来将 measurement cost 与统计精度一并建模的必要性，而非已经解决该问题。

## 7. 当前贡献与下一步取舍

完成内容是：针对固定 majority accuracy 的 query objective；exact 和 coordinatewise bounded-error 两种 two-copy formulations 及证明；可核验的 non-submodularity 反例；带全部候选分数、oracle 隔离和正反结果的 prototype。以上可以组成独立的 exploratory section。当前证据不支持将其直接作为已经确立 novelty 的论文主方法。

下一步最有价值的工作是先找到 pair-specific costs 的真实场景，再比较小预算 look-ahead/batch design 与 myopic VWQ，最后加入同时有效的 finite-sample regions。观察到 synergy 只提供做 batch/look-ahead 的动机，不证明任意 look-ahead 都更好。若真实成本模型不成立，优先采用已有完整 prediction matrix 的 PAC-Bayesian 或 DRO 基线可能更合适。

**复现。** Python 3.12；从 workspace 运行 `.venv/Scripts/python.exe task_b2/research_extension/run_pair_query_experiments.py` 重建数值结果；运行 `execute_notebook.py` 重新执行本 notebook。精确依赖见 `requirements.txt`。程序复用 Part 4 的 mixture generator 和独立 bounds solver 进行交叉验证，其余 query solver 在本目录内。CSV 保存路径和候选分数，JSON 保存验证摘要及有理证书，PNG/SVG 保存英文图表。
""")

md(r"""## References and access notes

以下均为原作者、出版社、期刊或机构提供的 primary sources。文献查阅日期：2026-10-25；各条注释表明本次可访问范围。

1. Delage, E., & Ye, Y. (2010). *Distributionally Robust Optimization under Moment Uncertainty with Application to Data-Driven Problems*. Operations Research, 58(3), 595–612. [Author-hosted preprint](https://web.stanford.edu/~yyye/distRobOpt_OR_rev0.pdf). 本次阅读 abstract 与 introduction。
2. Germain, P., Lacasse, A., Laviolette, F., Marchand, M., & Roy, J.-F. (2015). *Risk Bounds for the Majority Vote: From a PAC-Bayesian Analysis to a Learning Algorithm*. JMLR, 16, 787–860. [Primary author preprint](https://arxiv.org/abs/1503.08329). 本次核对作者、期刊和 abstract；不作其全部定理的重新证明。
3. Masegosa, A., Lorenzen, S., Igel, C., & Seldin, Y. (2020). *Second Order PAC-Bayesian Bounds for the Weighted Majority Vote*. NeurIPS 33. [Proceedings](https://proceedings.neurips.cc/paper/2020/hash/386854131f58a556343e056f03626e00-Abstract.html). 本次阅读 abstract 与论文 introduction。
4. Attia, A., Alexanderian, A., & Saibaba, A. K. (2018). *Goal-Oriented Optimal Design of Experiments for Large-Scale Bayesian Linear Inverse Problems*. Inverse Problems. [Author preprint, full text](https://arxiv.org/html/1802.06517v2). 本次阅读 introduction 与 goal-oriented criteria。
5. Ben Abdallah, N., Destercke, S., & Sallak, M. (2017). *Easy and optimal queries to reduce set uncertainty*. European Journal of Operational Research, 256(2), 592–604. [Publisher abstract, introduction and section snippets](https://www.sciencedirect.com/science/article/pii/S0377221716304593), [Author publication list](https://www.hds.utc.fr/~sdesterc/dokuwiki/_media/publi_en.pdf). **已读公开页面摘录，未取得完整正文；尚不能排除与本模块的一般形式等价。**
6. Ramachandra, A. K., & Natarajan, K. (2021 version). *Tight Probability Bounds with Pairwise Independence*. [Author preprint, §1.1](https://arxiv.org/html/2006.00516v4). 本次阅读 probability LP 和相关界部分。
""")

# Source strings use doubled slashes above so that the formulas are legible in
# the builder source; Markdown requires one TeX slash.
for cell in cells:
    if cell.cell_type=='markdown': cell.source=cell.source.replace('\\\\','\\')
notebook=nbf.v4.new_notebook(cells=cells,metadata={
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.12.14'}})
nbf.validate(notebook)
nbf.write(notebook,ROOT/'independent_pair_query_research.ipynb')
print('Notebook source built.')
