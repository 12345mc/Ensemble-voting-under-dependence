# 外部 Benchmark Suite 设计说明

版本 1.0.0；适用 n=5/7；项目目录拼写沿用 `task_extention`。本文件记录从题面和既有结果到数据、评测接口的完整映射。

## 1. 目标、工作流与资料调查

A0：只知 p，严格多数 S>1/2，非负归一化 W 下最大化最坏准确率 V(∅)=pmax。A(Q)：已知查询集合 Q 及 q_ij，同时正确的概率，在相容联合分布中求最坏准确率并优化 W。R：策略逐边查询，以最小期望总成本取得对于全部可行二阶补全的 epsilon 最优性认证。U(Q) 是所有补全下的 V(E) 的最高值；真实任务的 V(E) 不等价于 U(Q)，先验用于选择边而非缩小认证域。

实施流程：①离线调查报告、V1、工程架构与源码；②冻结 B0–B8 检测协议及样例；③统一精确 law 生成、静态/动态 bank、manifest、adapter；④验证结构认证和原 solver 数值/证书回归；⑤打包代码、文档、测试。联网工具不可用，用户指定 Web search 阶段未实际联网执行。以下依据是已有报告/工程材料和经典方法线索，不是新在线检索结果。

| 来源 | 可直接转化为实现的结果 |
|---|---|
| 报告(1) §4–5 | A0、单边不足性、81 条规则、star saddle、triangle 163/200、Two-copy width、λ 临界 |
| 报告(2) §4.3–4.4、附录 A/B | Hidden Triple 的精确 law、替代 law、必须实测三边、最优成本 |
| V1 §5.3–5.4 | 120 原子、F1–F4、保边际扰动、六分割 |
| ARCHITECTURE §5、7、8、11、12 | 0-based edge、MSB-first law、Fraction、TaskSpec/Bank、registry、公开信息隔离 |
| 原代码 part4、part5、research_extension | 回归测试：Moment LP、精确规则优化、固定规则区间及最坏剩余宽度 |

方法文献线索：报告参考 Hailperin (1965) 事件概率界、Ramachandra & Natarajan (2021) pairwise independence bounds、Delage & Ye (2010) moment DRO、Masegosa et al. (2020) 二阶多数投票风险。V1 另列 Janisch et al. (2019) costly features、Golovin & Krause (2011) adaptive submodularity、van Hasselt et al. (2016) Double DQN。相关方法分别支持从合法分布取矩、决策导向查询及序贯策略比较；本包未实现学习算法，也未根据这些文献宣称新颖性。已知文献入口（未联网访问）：https://arxiv.org/abs/2006.00516v4 ; https://doi.org/10.1287/opre.1080.0741 ; https://arxiv.org/abs/1509.06461 。

## 2. 工程选择与契约

选择“外部 package + 显式 composition root 注册”而非复制旧 Solver/环境或写另一套训练循环。这样可在宿主尚未完成时验证任务数据，在宿主完成时使用相同环境、认证及评价逻辑。生成器不依赖 NumPy/SciPy/PyTorch；使用 `random.Random` 和 `Fraction`，而非 V1 的 NumPy RNG，以降低独立运行依赖。随机生成分布语义一致，种子序列与未来宿主的 NumPy 生成器不保证相同。

| 模块 | 实际接口 | 边界 |
|---|---|---|
| core | TaskSpec, TaskBank, QueryOracle, canonical_key | law 唯一真值；禁止 policy 导入私有数据 |
| laws | independent, nested, hidden, star, atoms, transform | 全部精确合法 law，不独立采样 rho 或 q |
| benchmarks | Benchmark.spec/build_bank/validate, Registry, ids | 明确 38 个配置、协议/检测与可选参考 |
| storage | save_bank/load_bank/audit_splits | immutable manifest、hash、先验与等价类 |
| adapter | HostTypes, register_external, StructuralCertifierBridge | 宿主类型转换、显式 n guard；不修改宿主核心 |
| proofs | check/verify | 公开数学证明，三值判定，不读真值 |
| evaluation | TracePoint, episode_metrics, aggregate | 离线结果；不能用于 policy 特征 |
| tools/tests | fixtures, DP, legacy regression, unittest | 可复算与诊断，不冒充训练结果 |

编码：`law[z]` 的 z 为 MSB-first 二进制正确性向量，模型代码编号 0…n−1，边严格按 `(0,1),(0,2),...` 字典序。精确概率 JSON 用最简 Fraction 字符串；未知边不出现在 observed 中。所有置换同步变换 law 及私有目标边/权重/组标签。TaskSpec 的 p/q 从 law 派生，加载时核对冗余字段。ID 由规范 JSON 哈希派生，完整 bank 带显式正先验；manifest 额外记录代码哈希、种子、配置、profile、task 文件哈希。内容哈希用于检测损坏，不是对抗恶意重写者的签名。Python 私有接口也不是安全沙箱。

38 个配置来自九类 B0–B8 和 B3+B4：5/7 受控与非退化版本分开，B2-width7 和 B6-duplicate 只定义七模型。静态样例按报告公式或固定 seed 构造；动态生成器使用同一个构造 API，并可生成可复现的新编号/参数/隐藏结构。冻结样例不是泛化集。确定性有限支持（例如同边际冗余）不强行制造虚假任务多样性。

## 3. 各 Benchmark 的构造、检测与验收

### B0 — Basic Validity（regression）

`b0_validity_5/7`，四类样例：A0、完美模型 p_i=1、合法随机边际 product、完全嵌套。动态随机 p、变体及编号；非法状态独立文件，包括前三个 p=.5 且 q=.15 的三对（每对可行、整体不可行）和违反 Fréchet 的 q=.25/p=.75 例。后三模型外节点扩展不会修复前三者矛盾。不要生成非法 TaskSpec。

检测：A0=pmax，单边不增益，p_i=1 reset 即 PASS，合法查询 V 单调，精确 U(E)=V(E)，置换值一致、非法输入拒绝、Oracle/mask 不泄漏。回归任务不是 RL 平均成本比较。已执行 law/Oracle、置换矩等价与若干旧 Solver 回归；完整宿主 reset/step、通用 U 单调和不可行历史测试须由宿主运行。

### B1 — Information Synergy（budget）

`b1_synergy_5` 采用 p=(.60,.65,.70,.75,.80)、独立 law；在所有最多三边集合中唯一严格增益为最高三模型的三角，V=163/200，其余为4/5。n7 controlled 添加两个恒错节点：其边际已知为零，因此不会提供新约束；删除其权重并归一化其余权重只会保留或扩张胜集，原五模型规则也可嵌入，所以 V 对每个 Q 等价于原五模型的有效查询。动态随机置换节点，避免固定编号标签。`b1_general` n7 使用 .55,.60,…,.85 product law；五模型 general 与主例同分布，不独立声称新任务。

检测：预算 1/2/3/4 下 V、首次严格增益、目标边集合命中率、三角完成次数。对照 Myopic Reweight/Strong-3/Lookahead。强三元组已经最优，无需声称 RL 超过它。只有 controlled 的 product 主例具有唯一三边增益精确结论；n7 general 需重算。固定 product 规律可预测，不作为真正隐藏信息学习的充分证据。

### B2 — Decision-focused Query（budget）

`b2_decision` 与 B1 共享 law。原五模型的 `Qwidth={(0,1),(0,2),(0,3)}` 的最坏剩余区间宽度为 7/15、决策保证为 .8；`Qtriangle={(2,3),(2,4),(3,4)}` 的宽度为 .5、保证 .815。注意 D_Q 是最坏回答的 Two-copy LP 宽度，不是当前 product 回答下的区间宽度。n7 controlled 的这个 D_Q 参考只定义在原五个有效分类器的固定多数票上，不适用于七模型全等权多数票。`b2_width7_7` 用报告七模型异质 p 与 λ=.35 混合 law；实际观测区间宽度分别 .525、.502333、.381042（空、6 相邻、全查）。动态置换及可选 λ；λ≠.35 无上述数值参考。

检测：不同目标策略的 D_Q、实际 width、V(Q) 和预算 regret 分开报告；真正 R 的认证成本另测。不能把 D_Q reduction 当作 V gain。n7 一般宽度与权重决策的严格排序反转尚待宿主计算。

### B3 — Hidden Triple（certification）

`b3_hidden`：报告(2)附录构造。以 1/4 概率 U=0、3/4 概率 U=1/3；给定 U，隐藏组 T 的三种单错状态各 U、全对 1−3U；外部模型独立以 U 出错。得到 p=.75、内部 d=0、其他 d=1/12，即 q=.5/.58333… 。静态与动态均枚举全部带编号 T，均匀先验精确。带编号位置属于有限状态搜索实验，不按置换等价去掉 T，否则破坏任务。`b3_biased` 先验权重 1+4×|T∩{0,1}|；`b3_shift` train/validation 同偏置，其他分割改为末两节点；这些权重是本次工程选择，归一化显式保存。`b3_near_miss` 用附录替代 law：U=.5 概率 .25、U=1/6 概率 .75；内部错误集为 {a}、{b,c} 各 U、空集 1−2U。仅 d_bc 从 0 变为 1/4，其余矩相同。静态 exact/near miss 配对同位置；动态可独立抽位置与被改变边。

停止证明：0≤epsilon<1/8，所有内部零边实际观测后，三者等权保证 1。若漏查一条内部边，替代 law 仍与公开历史相容，且有概率1/4 的条件互补对称分支，任何规则至少失败1/8；存在完整补全使 V(E)=1，故不得认证。仅从公开 p/q 枚举相容位置，不使用私有 T。Near-miss 超出标准先验证明域时退 general，不能根据猜测宣布零三角。结构 certifier 依据当前实际返回权重的已验证 lower 做阈值判断；缺少可靠权重求解不得 PASS。

| n | 自适应最优平均 | 固定最优平均 | 自适应最优最坏 | 固定最坏 |
|---|---:|---:|---:|---:|
|5|51/10|38/5|7|10|
|7|8|73/5|13|21|

均匀位置 DP：设 H 为未查图，k 为未查三角数。查 e 后非零分支为 H-e，零分支有 c=k−k(H-e) 个候选第三点；其最小额外成本总和为 c(c+3)/2（每个候选按受检位置 r 需要 r+1 次）。DP 对每个 mask 最小化 `k + A(H-e) + c(c+3)/2`，k=0 时为0。固定顺序 DP 按已完成三角数累计尚未完成的任务数，全部 mask 有向无环。工具已实际编译计算，两种规模与表一致。最坏公式 floor(n²/4)+1 来自报告；平均与最坏分别最优化。非均匀先验没有沿用均匀最优值。

检测：平均/最坏认证成本、精确 regret（均匀）、首零边成本、命中后完成成本、错误 PASS。基线：均分组内边首零搜索、固定顺序、DP、Random。标准 n7 的精确认证成本能不依赖一般七模型 Solver 验证；逐状态 V(Q) 和一般精确 R 主协议仍需宿主求解器。

### B4 — Redundancy Elimination（certification）

`b4_redundancy` 所有 p=.75，q=.75（嵌套 law），所有实际任务矩完全相同；动态生成器重复构造唯一合法支持，不伪装多样性。`b4_heterogeneous` 随机 p，使用共同 U 嵌套正确事件，q=min(p_i,p_j)。最强模型与其余 n−1 对若都确认包含关系，任何模型的正确事件包含于最强模型正确事件，所有 W 的保证至多 pmax；因此最多 n−1 次这样的星形查询足够。最少成本需进一步计算。

同边际精确结论：每条观测 q=.75 强制 f_i=f_j a.s.，形成查询图连通分量。所有相容补全中，当前 V(Q)=.75（全部节点完全相同是相容反例；单模型给下界）。若有≥3 分量，可把三分量错误事件各放在互不重叠的 1/4 区间，其他分量任选同边际事件，完整二阶补全可保证三者多数为1，于是 U=1。若≤2 分量，严格多数权重归并到≤2 个同边际分类器，最优保证=.75，故 U=.75。对 epsilon<.25，至少 n−2 次跨分量查询且任何生成恰两个分量的森林达到停止。n5=3，n7=5。实现从公开图计算分量，证明不依赖家族标签。未查边已可推断仍不计为查询成本。检测消除增益、冗余边、相对 n−2 regret；V 增量恒0。结构基线为连通分量合并。

### B3+B4 — Mixed structural（certification）

`b34_mixed` 组合两类同 p=.75 的隐藏任务，冗余总质量1/2，均匀隐藏位置总质量1/2。统一 `structural_proof` 先检测已查零三角，再检验与报告隐藏组构造相容的历史，再检验全 .75 的等价图历史；未知则退通用。空历史在两族可兼容但证明 U=1、不能停止；查询回答逐步区分两种结构。不得用私有 variant 切换认证器。检测真正根据观察改变探索/排除策略，不能将两族的单独最优平均值简单相加当混合最优值（混合先验需要单独 DP）。

### B5 — Dependence Threshold（budget / local certification）

`b5_threshold` 独立与共同 U law 按 λ 混合；原五模型三角的 V=max(.8,(163−93λ)/200)，严格增益当且仅当 λ<1/31。静态包含 0,.01,.02,.03,1/31,.05,.35,1；动态可设 λ 或抽网格、同步置换；n7 controlled 嵌入恒错节点后结论保留。`b5_general` 全非退化版本不套用该阈值；`b5_local` 采用同一 p 下的路径 law，再以 1/3/5% 权重混入同边际 120 原子 F3 扰动 law，使不同边的矩不再由单一 λ 决定。局部混合无解析临界标签，必须预检。检测临界增益判断、对已观测依赖强度的调整，以及对排除证据的利用。λ 阈值是指定三角形的增益阈值，不是全局认证停止条件；纯路径一条精确边可能识别 λ，不能因此推断所有未查边已经被认证。

### B6 — Nonuniform Weight（certification）

`b6_nonuniform` 取报告(1)表2的生成分布（76 整数质量），已知 W*=(1,1,3,1,1)/7，完整 V(E)=37/38、最佳奇数等权子集18/19、全五等权15/19。`laws.star(True)` 是共同对抗分布，表2二次证书期望37/38，互补状态质量2/76与4/76给全局上界。n7 controlled 添加两个恒错节点，完整 V 与原五相同；加入恒错的奇数等权子集若使用偶数个有效节点，可用任意删除一有效节点后的奇数等权规则逐状态支配，故最佳奇数等权子集上界仍成立。`b6_duplicate_7` 复制模型 0、1；查全后相应矩强制完全相同，合并权重归约原五模型，因此完整 V 不变。重复模型可能改变等权子集能表示的加权规则，未继承原最佳等权上界。`b6_perturbed` 以 1/2/5/10% 权重混合同 p 独立 law（随后嵌入/置换），保边际；无预设最优值，只保留候选 W*。动态编号增强是对结构识别的回归而非未见信息结构泛化。

检测：是否突破最佳等权子集、首次非均匀优势、完整增益恢复率、认证成本。所有任务使用同一允许规则空间比较策略；限制规则集属于另一个目标协议。B6 exact full value 不能作为停止 oracle；真实完整值由 evaluator 离线使用。n7 复制版本只有完整信息归约，部分信息不能未经实际查询推断复制关系。

### B7 — Heterogeneous Hidden Structure（certification）

`b7_heterogeneous`：五模型默认 p=(.85,.85,.80,.75,.75)，七模型加 .70,.725。通过 120 等概率原子构造，四变体共享边际多重集：strong 让最强三模型互斥错误，weak 让最弱三模型互斥错误，redundant 由嵌套错误事件及随机列交换构成，competing 构造两组潜在互补三元组（五模型最多共享一成员，七模型可不相交），可按 k 扰动。默认 strong/weak/competing 的 k=0，保证对应组内无共同错误。redundant 的随机 k 可能产生新结构，不能假定完整增益为0；若要完全冗余设 k=0。所有行列交换均保边际；不同结构合法。对一般自定义 p 的互补要求总错误质量不超120。

检测：对相同 p 能否依据实际 q 选择不同潜在规则；Strong-3 vs RL；弱模型三角命中、竞争组完成、认证成本。组标签为离线诊断，不表示一般最优规则唯一。未对全部动态任务运行 Solver 预检，因此不保证 weak/competing 一定是独特最优查询路径；按完整 V、候选规则价值和实际难度做正式分层。

### B8 — Mixed General（certification）

`b8_mixed` 按 V1 120 等概率原子实现：F1 嵌套错误、F2 独立选择列错误位置、F3 三元组互斥、F4 两群组各自共同随机排列；F1/F3/F4 每列 k∈{0,3,12,30} 次交换。p 从 .70 到 .85 步长 .025 的网格选；每个 profile 的家族样本数相同。F2 是近 product，不宣称精确独立。为得到固定 profile 划分，枚举边际多重集并以 `base_seed` 打乱，使用不交叠池（train48, validation12, test-id12, pilot32 候选, OOD32 候选，conditional 用 train 前12）；按池固定选 profile，实际个数由配置决定。OOD 默认仅改变扰动强度至30，未实现额外真实数据 OOD、边际范围改变等扩展；正式 OOD 可以再注册新版本。默认小型 CLI 每 split 2×8；`--full` 对应 V1 样本量（pilot/ood 8×32）。跨分割对 `(p,q_E)` 同时置换取规范代表，避免仅重编号泄漏；7 模型只枚举等 p 组内排列，数学上等价于全排列。跨 split 查重由 mixed-suite 逐个构造时传入 exclusion 并在末尾 audit；独立生成命令必须显式执行 audit。

检测：同分布未见 profile、同 profile 不同矩、OOD 扰动、n5→n7 transfer。离线完整 V 及最佳等权子集用于 Zero/Small/Medium/Large Gain 和 Nonuniform 分层：0、(0,.025]、(.025,.10]、>.10；Nonuniform 可重叠。此分层需宿主计算，生成阶段不拒绝未达到某一训练结果的样本。V1 256 pilot 需确认至少15% 低增益、至少15% 超容差增益；非均匀优势不足5% 追加独立 B6 stress。完整 pilot 尚未运行，数据分布质量尚未通过这一验收门槛。

## 4. 接入和评测边界

固定预算和认证协议分别报告；固定宽度的 worst response 目标和当前响应实际宽度不混淆。核心字段与原架构一致，额外 protocol 是外部目录属性（`parse(id)[2].protocol`），宿主应冻结该配置；BenchmarkSpec 不新增未规定字段。`register_external` 明确 n guard；宿主需要增补新认证 profile 映射（redundancy_proof, structural_proof）以及 budget/regression runner 的入口。`StructuralCertifierBridge` 为依赖注入的可运行适配器，仍依赖宿主 RobustSolver、可行性验证与持久化 proof store；不能通过 private metadata 或 ReferenceSpec 实现停止。`verify` 复算公开证明判定；宿主需同时验证原始 lower 的证明。三值判定：PASS 可停止；CONTINUE 有反证/可靠 U_lower；UNRESOLVED 未判定，不作为证明。n7 完整全局权重枚举与一般证书未实现，不能将候选集结果冒充全局值。

离线 metric 以每次实际查询为成本 1；初始点计0；提供精确 V 时才计算首次增益、Robust Gain；真实完整 V 的 gap 是实际实例指标，不是所有补全的 Γ。认证指标使用可靠 U_upper−lower；若缺失，保留空。均值使用显式先验，任何失败不得被成功均值掩盖。计划与真实计算耗时、LP/B&B 次数、各策略多 seed 和置信区间由宿主 Runner 记录。参考值严格限于给定先验/容差/证书语义，均匀 DP 不可套用偏置任务。

## 5. 验证成果与后续工程

实际运行：38 个静态/动态配置、252 条 fixture；8 组 unittest（含每配置子测试），两种规模隐藏/near miss 全部位置与缺边，公开证书、星形对偶、阈值、分割、篡改、置换、结构搜索、host type adapter 和指标；C++ DP 两规模；旧源码 5 模型证书及宽度回归；n7 六分割小型 CLI。原有代码只读加载临时目录。见 WORKLOG 及测试输出。

尚未执行宿主真实 reset/step/train/evaluate（旧 ZIP 不含宿主新实现）、全量混合 bank + general certificate pilot、一般 n7 Solver 和认证、非均匀/一般任务最优策略计算。以上是明确的依赖，不属于本次外部生成器的实现范围。静态 fixture、可生成的动态实例、manifest、结构证明、注册桥接和使用文档均为本次已交付产物。
