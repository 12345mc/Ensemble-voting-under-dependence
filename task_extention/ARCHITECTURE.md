# task_extention：自适应查询 RL V1 工程架构与接口规范

版本：1.0（架构设计稿）  
适用对象：`Ensemble-voting-under-dependence` 仓库的新增研究模块  
目标路径：仓库根目录 `task_extention/`（沿用指定拼写）  
设计依据：`RL_query_research_progress.md`、`RL_query_design_v1.md`、两份中文报告和原仓库源码。

本文规定代码组织、模块职责、接口、数据格式、Benchmark 接入、实验记录以及验证边界。它是独立的工程设计文档，不是给本地 Agent 的实施任务书，也不表示新增代码已完成。算法选择和数学推导沿用 RL V1；本文对工程歧义作出具体约定。

## 0. 架构简表

| 层 | 模块 | 对外核心接口 | V1 定位 |
|---|---|---|---|
| 公共契约 | `core/` | `InformationState`, `Observation`, `EdgeIndex`, `Transition` | 精确值、编号、数据校验 |
| 兼容层 | `legacy/` | `LegacyBackend` | 原项目唯一调用入口 |
| 数学服务 | `solver/` | `RobustSolver.solve`, `Certifier.check`, `verify` | A(Q) 与停止认证 |
| 任务数据 | `tasks/` | `TaskGenerator`, `TaskBank`, `QueryOracle` | 合法联合分布、隐藏值、数据划分 |
| 环境 | `env/` | `PairQueryEnv.reset/step`, `PublicPlanningService` | 真实及假想状态转移 |
| 策略 | `policies/` | `Policy.reset/act`, `fit`（独立训练侧） | 随机、结构、LP、前瞻、DP、DQN |
| 学习 | `learning/` | `QNetwork.forward`, `ReplayBuffer`, `DoubleDQNTrainer` | 策略学习与 checkpoint |
| 基准 | `benchmarks/` | `BenchmarkSpec`, `BenchmarkRegistry` | R3、Hidden Triple、一般五模型等 |
| 实验 | `experiments/` | `EpisodeRunner`, `Evaluator`, `MetricAggregator` | 统一运行及评价 |
| 验证 | `tests/` | pytest、精确证书回归、接口测试 | 正确性、安全性、性能 |
| 入口与产物 | `cli.py`, `configs/`, `artifacts/` | CLI 子命令、manifest、run directory | 可复现且不污染原仓库 |

**设计原则：** 所有新增内容归属于 `task_extention/`；原 `task_b2/`、`submission/` 及已有结果保持只读。策略只能提出查询，Oracle 只能揭示当前选中的边，数学服务决定权重与停止，Benchmark 仅提供任务和评测契约。

## 1. 题面、数学目标与工程范围

给定 $n$ 个固定二分类器，$f_i\in\{0,1\}$ 为同一样本上的预测正确性，$p_i=P(f_i=1)$。选择非负归一化权重 $W$，令 $S=\sum_i w_i f_i$，严格多数准确率 $A=P(S>1/2)$，平票计错。

全部无序模型对为 $E$，已查边集合为 $Q\subseteq E$，查询回答为 $q_{ij}=P(f_i=1,f_j=1)$。定义共同错误概率 $d_{ij}=1-p_i-p_j+q_{ij}$。令 $\mathcal P_Q$ 为与 $p,q_Q$ 相容的所有联合分布集合：

$$A_m(W;Q)=\min_{\mathcal D\in\mathcal P_Q}P_{\mathcal D}(S>1/2),\qquad V(Q)=\max_W A_m(W;Q).$$

A0 对应 $Q=\varnothing$，已有 $V(\varnothing)=\max_i p_i$；A(Q) 给出当前最优权重及保证。R 从 A0 开始逐边查询，以最小期望代价获得可认证的近似最优权重。记 $U(Q)$ 为在全部相容完整二阶矩补全上 $V(E)$ 的最大值，$\Gamma(Q)=U(Q)-V(Q)$。精确权重下停止当且仅当 $\Gamma(Q)\le\epsilon$。一般返回权重 $W$ 的安全条件是 $U(Q)-A_m(W;Q)\le\epsilon$。

$$\min_\pi\mathbb E\left[\sum_{t=0}^{T-1}G(Q_t,i_t,j_t)\right],\qquad T=\inf\{t:\Gamma(Q_t)\le\epsilon\}.$$

V1 主任务：$n=5$、$G=1$、$\epsilon=.01$、精确总体矩、81 条规则。三模型和隐藏三元组是独立精确基准。RL 使用 masked Double DQN、两层共享边消息传递、每步 -1 奖励、折扣 1、自动停止，无 STOP 动作。有限先验 DP、随机、固定顺序、Strong-3、Triangle、VWQ、Product-myopic、一步与两步规划为对照。

V1 不覆盖任意规模精确权重优化、带噪查询、实时 API 测量成本、联合训练分类器。认证先验与任务采样先验严格分离。精确 R 与保守认证 R 是两个独立的实验协议，禁止将其混合统计。现有设计文档 §4、§5、§8、§9 分别为算法细节、生成规则、训练参数、评价指标的来源；本文规定其可替换实现方式。

## 2. 工作流与设计决策

| 阶段 | 设计内容 | 本次产出与状态 |
|---|---|---|
| P1 | 阅读 V1、进展文档、原报告和仓库目录 | 已复核研究范围及已有基准 |
| P2 | 核对可复用源代码签名、输入输出与导入方式 | 已核对核心接口，执行小型 smoke test；见 §3 |
| P3 | 比较目录、耦合及运行模式 | 已选独立 package + Adapter + 依赖注入 |
| P4 | 冻结数据、数学服务、环境、策略及训练契约 | 见 §5–§10 |
| P5 | 统一 Benchmark、CLI、评价、缓存和持久化 | 见 §11–§13 |
| P6 | 确定测试与模块依赖、核对完整性 | 见 §14–§16；设计完成，待代码实现验证 |

### 2.1 工程组织方案比较

| 方案 | 优点 | 问题 | 选择 |
|---|---|---|---|
| 在 `task_b2/part6_joint_design/` 增加 RL 脚本 | 最短路径 | 原代码固定 product Oracle/horizon，污染已有实验与提交复现 | 不选 |
| 将原代码整套复制到新目录 | 自包含 | 两份数学实现分叉，证书修复无法同步 | 不选 |
| 独立 `task_extention/` + 只读 Adapter | 保留原结果，统一契约，可独立测试、训练和接入新 Benchmark | 需要一次兼容层建设 | 选定 |

内部采用纯 Python Protocol/dataclass、NumPy/SciPy 和 PyTorch。环境提供 Gymnasium 风格五元组接口，V1 不强制依赖 Gymnasium/SB3；图网络用 PyTorch 张量实现。基准、策略和认证器均通过构造注入或显式 registry 选择，不在核心训练循环硬编码任务名称。避免自动扫描、动态执行配置中的任意 Python 路径。

## 3. 已有代码审计及复用边界

以实际 ZIP 中的路径为准；仓库根目录已有 `task_b2/`、`references/`、`submission/`、`output/`。未发现 `task_extention/`。无需修改原项目文件。

| 原文件与真实接口 | 新模块 | 复用约束 |
|---|---|---|
| `task_b2/part4/ensemble_lp.py`: `state_table(k)`, `majority_bounds(ps, pair_moments=None)`, `reference_mixture(ps, mixing_weight)` | `legacy/backend.py`, `solver/moments.py` | `state_table` 为只读 uint8，二进制高位对应模型 0；仅奇数 k≤15。新主任务支持 3/5，不声称任意 n |
| `task_b2/part5/robust_weighted.py`: `enumerate_rules(k)`, `weighted_payoff(weights)` | `solver/rules.py` | 3/5 模型完整枚举；`VotingRule` 含 `rule_id,weights,payoff,margin`；权重为 Fraction，ID 是 payoff 位编码 |
| 同上 `optimize_weights(ps, pair_moments=None, rules=None, certify=False)` | `solver/robust.py` | 返回 dict：`feasible, guarantee, best_rule, worst_law, scores, optimal_rule_ids, optimum_comparison, exact_guarantee, all_lower_bounds_exactly_certified`；精确证书须逐项检查 |
| 同上 `fixed_rule_bounds(ps,payoff,pair_moments=None,certify=False)` | `solver/robust.py`、认证上界 | 返回 `minimum/maximum/lower/upper`；upper 是对负 payoff 的最小化证书，转回最大化须反号 |
| 同上 `shared_uniform_law(ps)`, `rational`, `reconstruct` | `tasks/generators.py`, `solver/proofs.py` | exact common-U；重建 Fraction 不是证书，必须对原始有理数 RHS 验证 |
| `task_b2/research_extension/pair_query.py`: `moment_polytope(ps, known=None)`, `worst_remaining_width(P, query_pairs=(), epsilon=0.)`, `choose_query(P,budget=1,epsilon=0.)` | `policies/vwq.py` | float LP、固定多数票宽度；其 epsilon 是测量误差，精确查询必须传 0，不是认证容差；不能用于直接停止 |
| `task_b2/part6_joint_design/adaptive_policies.py`: `score_myopic_vwq(ps,known,edge,rules=None)`, `score_myopic_reweight_product(ps,known,edge,rules)`, `score_myopic_adv_reweight(ps,known,edge,rules)` | `policies/legacy_scores.py` | 只复用评分逻辑；product 预测可能与已查矩不相容，必须修正/跳过；adv 是粗网格，非精确 |
| 同上 `run_policy(ps,horizon,policy,seed=0)`, `compare_policies(...)` | 历史回归，不接入新 runner | 固定 horizon、`product_oracle` 返回 float、无认证，不能作为新环境 |
| `task_b2/part5_validation/independent_verification.py`: `enumerate_monotone_selfdual(k)`, `direct_bounds(ps,payoff,pairs=None)` | `tests/regression/` | 独立验证参考，避免运行写入原 results 的 main；验证函数通过 Adapter/隔离进程调用 |
| `task_b2/part6_joint_design/results/`、`task_b2/part5/results/star_saddle_certificate.json` | `benchmarks/fixtures/` | 只读取必要回归资料，原始文件校验和、报告来源写入 fixture metadata |

实际发现：旧 `robust_weighted.py` 临时插入 part4 路径；`joint_design.py` 会向 `sys.path` 插入三个目录，旧代码使用裸模块名导入。新模块不能各自重复修改路径。`legacy/loader.py` 集中按绝对路径加载，校验模块 `__file__` 来自指定仓库；必要的临时路径添加在初始化时进行并恢复，导入冲突立即报错。并行 worker 使用独立进程完成初始化；不建议在多线程中修改 `sys.path`。旧模块可能维护全局 audit 计数，Adapter 应按调用收集或隔离，避免并发串计。

**本次实际运行**（ZIP 解压至临时目录，未改原文件）：成功导入 part4、part5、pair_query、adaptive_policies；`enumerate_rules(3/5)` 分别得到 4/81 条；状态矩阵 (8,3)/(32,5)；对 p=(.60,.65,.70,.75,.80)、最高三模型的三条 product 边，`optimize_weights(...,certify=True)` 返回 `exact_guarantee='163/200'`、全部规则证书通过。`score_myopic_vwq` 对空历史边 (0,1) 得 -0.5；`product_oracle` 返回 float。未运行完整原项目回归及新认证算法。

## 4. 最终目录树与依赖方向

下列全部为**规划路径**。现有报告、ZIP 及两个前置 MD 不需要迁移；可将前置 MD 的原样副本放入 `docs/` 以便本地离线阅读，并记录哈希。

```text
task_extention/
├── ARCHITECTURE.md                 # 本文：工程规范（接口唯一入口）
├── README.md                       # 安装、CLI 快速使用、运行示例
├── pyproject.toml                  # 独立包元数据与可选依赖组
├── requirements.lock               # 本地验证后冻结的版本，不猜测现有安装
├── .gitignore                      # 排除缓存、checkpoint、大型结果
├── docs/
│   ├── RL_query_research_progress.md
│   ├── RL_query_design_v1.md
│   └── decisions.md                 # 与 V1 的变更、理由及版本
├── configs/
│   ├── base.json                    # n、epsilon、cert mode、backend、seed
│   ├── r3.json
│   ├── hidden_triple.json
│   ├── general5_pilot.json
│   ├── general5_main.json
│   └── ablations/                   # MLP、证书特征、reward、预训练
├── rl_query/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py                    # JSON 校验、显式默认值和 effective config
│   ├── core/
│   │   ├── types.py                 # 公共数据契约
│   │   ├── indexing.py              # EdgeIndex、状态顺序、置换映射
│   │   ├── rational.py              # Fraction 编解码、稳定哈希
│   │   └── errors.py
│   ├── legacy/
│   │   ├── loader.py
│   │   └── backend.py
│   ├── solver/
│   │   ├── moments.py               # B_Q、b_Q、矩可行性、未知边区间
│   │   ├── rules.py                 # 规则、payoff、权重
│   │   ├── robust.py                # A0/A(Q)
│   │   ├── lp.py                    # 统一 LP 状态、精确后备接口
│   │   ├── proofs.py                # 原始/对偶/Farkas/见证验证
│   │   ├── cache.py                 # 公开历史缓存、只读快照
│   │   └── certification/
│   │       ├── api.py               # Certifier、CertificationResult
│   │       ├── analytic.py           # R3 公式、公开可证明的零三角证书
│   │       ├── bounds.py             # 上界、单未知边端点
│   │       ├── witnesses.py         # 仍不可停止的可验证补全
│   │       ├── branch_bound.py       # 精确互补析取
│   │       └── hybrid.py             # 组合调度、三值结果
│   ├── tasks/
│   │   ├── schema.py                # 私有 TaskSpec 与 TaskBank
│   │   ├── generators.py            # F1–F4、同边际、扰动
│   │   ├── manifests.py             # 分割、序列化、去重
│   │   └── oracle.py                # 唯一真实回答来源
│   ├── env/
│   │   ├── features.py              # 可见状态 → 模型输入
│   │   ├── planning.py              # 纯假想 transition，不访问 Oracle
│   │   ├── rewards.py
│   │   └── pair_query.py             # reset/step
│   ├── policies/
│   │   ├── api.py                   # Policy、PolicyInput、registry
│   │   ├── random_fixed.py
│   │   ├── structural.py            # Strong-3、Triangle
│   │   ├── vwq.py
│   │   ├── legacy_scores.py
│   │   ├── response_model.py        # 候选回答条件模型
│   │   ├── lookahead.py             # 一/两步
│   │   ├── exact_dp.py              # 有限先验专家及固定顺序最优
│   │   └── dqn_policy.py             # 网络推理包装
│   ├── learning/
│   │   ├── networks.py              # MPNN / MLP
│   │   ├── replay.py
│   │   ├── double_dqn.py
│   │   ├── expert.py                # 可选监督预训练
│   │   └── checkpoint.py
│   ├── benchmarks/
│   │   ├── api.py                   # BenchmarkSpec、Registry
│   │   ├── r3.py
│   │   ├── hidden_triple.py
│   │   ├── general5.py
│   │   ├── finite_prior.py
│   │   ├── regressions.py           # solver fixtures 与历史目标对照
│   │   └── fixtures/                # 小型有理数实例和理论基准
│   └── experiments/
│       ├── runner.py                # 唯一 episode 驱动器
│       ├── pilot.py
│       ├── evaluator.py             # 私有诊断（与 policy 隔离）
│       ├── metrics.py
│       ├── reporting.py
│       └── run_store.py
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── regression/
│   └── performance/
└── artifacts/                        # 所有新增生成物均在本目录下
    ├── datasets/<dataset_id>/
    ├── caches/<cache_id>/
    └── runs/<run_id>/
```

依赖箭头表示“调用者依赖被调用者”，不是执行顺序：

```mermaid
flowchart TD
    CLI[CLI / Config] --> RUN[Experiments / Runner]
    RUN --> BENCH[Benchmark registry]
    RUN --> ENV[Environment]
    RUN --> POL[Policy API]
    RUN --> EVAL[Offline evaluator]
    BENCH --> TASK[TaskBank / Generators]
    ENV --> ORA[Private Oracle]
    ORA --> TASK
    ENV --> PLAN[Public planning service]
    POL --> PLAN
    POL --> NET[Learning / Network inference]
    PLAN --> SOL[RobustSolver / Certifier]
    EVAL --> SOL
    SOL --> LEG[Legacy adapter]
    LEG --> OLD[Existing task_b2 read-only]
    SOL --> CORE[Core types / indexing]
    TASK --> CORE
    PLAN --> CORE
    NET --> CORE
```

`learning` 的 trainer 由实验层组装 runner、policy 和 replay，不让 `networks.py` 反向 import environment/benchmark。`solver` 不得 import `tasks` 的私有任务类、`policies`、`learning` 或 `experiments`。`policies` 只依赖公开契约、只读推理/假想规划服务和经授权的训练先验，不能导入真实 Oracle/私有 evaluator。该限制是研究数据隔离契约，不是 Python 安全沙箱。

## 5. 公共数据契约与数值约定

以下 Python 片段为接口规格，非现有实现。数学编号 1-based；代码统一 0-based。公共类型采用冻结 dataclass，序列以 tuple 为主；NumPy 返回副本或只读数组。概率精确路径为 `Fraction`，模型输入为 float32，LP 数值内部为 float64。不得用 float32 特征反建认证输入。

```python
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Protocol

Edge = tuple[int, int]
Rational = Fraction

@dataclass(frozen=True)
class EdgeIndex:
    n: int
    edges: tuple[Edge, ...]         # lexicographic, 0 <= i < j < n
    def to_action(self, edge: Edge) -> int: ...
    def to_edge(self, action: int) -> Edge: ...

@dataclass(frozen=True)
class InformationState:
    p: tuple[Rational, ...]
    observed: tuple[tuple[Edge, Rational], ...]  # sorted, unique
    def reveal(self, edge: Edge, q: Rational) -> 'InformationState': ...
    def key(self) -> str: ...

@dataclass(frozen=True)
class Observation:
    node: 'np.ndarray'              # [n,1] float32
    edge: 'np.ndarray'              # [m,4] float32
    global_features: 'np.ndarray'   # [4] float32
    action_mask: 'np.ndarray'       # [m] bool

@dataclass(frozen=True)
class PolicyInput:
    state: InformationState        # exact visible information, for heuristics
    observation: Observation        # model feature tensors
    epsilon: Rational
    robust_lower: Rational
    certificate_status: Literal['PASS','CONTINUE','UNRESOLVED']
```

`InformationState` 不含 task_id、家族、完整矩、真实 V(E)、当前真实最优动作、后验 bank 位置、证书运行时间。`Observation` 由 state 和已验证当前求解结果派生，不暴露当前规则并列选择、证书见证中的未来补全或缓存 ID。`PolicyInput` 的额外公开字段仅供规划与启发式，DQN 主输入限定为 Observation 四个张量（证书增强单列）。`n=len(p)`；$m=\binom n2$。固定 `EdgeIndex(5)` 为 01,02,03,04,12,13,14,23,24,34。状态编号 z 采用 `state_table` 的 MSB-first。边顺序不能从 dict 插入顺序推断。

验证规则：p 和 q 必须为有限 [0,1] 有理数；键合法、无重复；每条 q 满足 Fréchet 区间；逐对合法不足以确认整体可行，构造私有任务时由联合分布见证，外部可见状态及假想补全通过 moment feasibility 检查。未知边用缺失键表示；模型张量中未知 d=0 与 mask=0 配对，真实 d=0 则 mask=1。禁止用 0、NaN 或浮点近似作缓存的未知标记。

精确 JSON：Fraction 用规范最简字符串，例如 `"3/4"`、`"0"`，边用 `[0,1]` 或按固定边表排列，state key 以排序后的 p、observed 及 schema version 规范 JSON 的 SHA-256 得出（p 保留实际节点顺序，不对 p 单独排序）。不含任务隐藏字段。任务去重使用**不同的**完整矩共同置换等价 key（见 §7）。置换增强必须同时置换 p、q、W、规则 payoff、action 和 mask；原状态缓存不默认跨置换复用。

## 6. 数学服务接口

### 6.1 Moment LP 与原项目 Adapter

```python
class LegacyBackend:
    def state_table(self, n: int) -> 'np.ndarray': ...
    def enumerate_rules(self, n: int) -> tuple['Rule', ...]: ...
    def optimize_weights(self, state: InformationState, *, certify: bool) -> dict: ...
    def fixed_rule_bounds(self, state: InformationState, rule: 'Rule', *, certify: bool) -> dict: ...
    def vwq_score(self, state: InformationState, edge: Edge) -> float: ...

class MomentService:
    def build(self, state: InformationState) -> 'MomentSystem': ...
    def feasible(self, state: InformationState) -> 'FeasibilityResult': ...
    def interval(self, state: InformationState, edge: Edge) -> 'BoundResult': ...
```

`MomentSystem` 提供整数矩阵 `B_Q`、Fraction RHS `b_Q`、`B_E`、状态表、边行映射。完整矩 LP 需要原始状态顺序一致。新 LP 服务统一 min/max、变量边界、free dual、附加等式与 LP 返回状态。公共 `BoundResult` 含 `lower/upper`（可缺失）、`exact`、`proof_refs`、`status`（`OPTIMAL_VERIFIED / BOUNDED / INFEASIBLE_VERIFIED / UNRESOLVED`）和统计。所有返回的可靠界都附可重放的证书或解析证明引用。数值 solver 成功/infeasible/timeout 只是诊断。旧 `optimize_weights(...,certify=True)` 返回 `all_lower_bounds_exactly_certified=False` 时不能当作全局精确解；其 `exact_guarantee=None` 即无精确外层比较。

### 6.2 鲁棒优化

```python
@dataclass(frozen=True)
class RobustResult:
    weights: tuple[Rational, ...]
    rule_id: int
    lower: Rational                 # 返回 W 的经过验证的 A_m 下界
    upper: Rational                 # V(Q) 的经过验证的上界
    exact_value: Rational | None    # 仅 lower == upper 时为精确 V(Q)
    optimal_rule_ids: tuple[int, ...] | None
    proof_refs: tuple[str, ...]
    stats: 'SolverStats'

class RobustSolver(Protocol):
    def solve(self, state: InformationState) -> RobustResult: ...
    def fixed_rule(self, state: InformationState, rule_id: int) -> 'BoundResult': ...
```

A0 解析处理；一般枚举 4 或 81 条 tie-free 规则。精确比较使用 Fraction。一个规则可行对偶给该规则 lower、可行原始给 upper；取所有规则 upper 最大值作为全局 upper；选择可靠 lower 最高的规则。若不能恢复证书，可保守使用最佳单模型 lower 和 1 作为 upper，或者走精确 LP 后备，不能通过浮点猜测收窄区间。精确 R 主模式要求鲁棒求解精确；保守模式使用实际返回权重的 `lower`。出现全查但仍不能认证时标记求解失败。固定 payoff 顺序解决并列；策略输入不使用这种任意权重选择。

### 6.3 认证器

```python
@dataclass(frozen=True)
class CertificationResult:
    status: Literal['PASS','CONTINUE','UNRESOLVED']
    method: str
    u_lower: Rational | None       # 已验证补全对应的鲁棒值下界
    u_upper: Rational | None       # 所有可行补全的可靠上界
    threshold: Rational            # robust.lower + epsilon
    proof_refs: tuple[str, ...]
    stats: 'SolverStats'

class Certifier(Protocol):
    def check(self, state: InformationState, robust: RobustResult,
              epsilon: Rational) -> CertificationResult: ...

class ProofVerifier(Protocol):
    def verify(self, proof_ref: str, state: InformationState,
               robust: RobustResult, epsilon: Rational) -> bool: ...
```

`PASS` 要求安全证明 $U(Q)\le L+\epsilon$；`CONTINUE` 要求存在可行补全且其完整保证的已验证下界严格大于阈值（若 L 不是精确 V，只说明当前返回权重不足，不证明所有权重不足）；`UNRESOLVED` 表示未判定、不可视为数学上的继续必要性。阈值等号归 PASS，比较全用 Fraction。精确 R 只接受 exact_value 与确定的 PASS/CONTINUE；保守模式允许 UNRESOLVED 安全继续并明确统计。

组合认证算法沿 V1 §4.4：

| 顺序 | 方法 | 适用范围与证据 |
|---|---|---|
| 1 | 解析 shortcut | n=3 用报告（2）公式；所有 n=5 可见零三角已给保证 1 时可 PASS；全查且精确 V 或有可靠 gap 证书直接处理；1-L≤epsilon 可 PASS |
| 2 | 单未知边端点 | 用 LP 求精确可行区间两端，再求两个 A(E)；凸性保证 U 精确，逻辑推出的矩不计查询 |
| 3 | 乐观 LP 上界 | 每条规则在当前 P_Q 的最大准确率，全部低于阈值即可安全 PASS；不能作为精确 U 或普遍停止规则 |
| 4 | 补全见证 | 从公开约束求极值/可行补全；完整规则的可靠下界超过阈值即 CONTINUE；不能读取真实未查值 |
| 5 | 互补析取 B&B | 分支固定 x_z=0 或对偶紧约束；节点 LP 上界、Farkas 证书、互补见证；树穷尽或找到见证方可判定 |

B&B 具体数学见 V1 §4.3–4.4。`branch_bound.py` 只负责单规则阈值判定；`hybrid.py` 聚合所有规则，维护未处理规则和未关闭节点。证书 verifier 必须验证搜索覆盖（两个分支均被关闭/证明，或合法 CONTINUE 见证）、每条剪枝的可靠界以及与当前公开约束的一致性。根节点的放松上界不是闭树证书。对偶不可行剪枝需要 Farkas/等价精确证据。无可靠证据时不剪枝，可返回 UNRESOLVED。

Hidden Triple 专用解析器用于独立基准：只依据公开 p 和已查 d，验证至少一个与历史相容的报告构造位置；无三条实测零边且 $0\le\epsilon<1/8$ 时利用报告的替代联合分布给出不停止证明。相容位置可从公开历史枚举，不能使用私有 T。若历史不属于该证明适用域，退回通用认证器；不能以先验只剩一个 T 就认为已经测完。一般五模型主任务使用同一通用认证器，不因私有家族 F3 改用专门停止条件。

`exact` / `conservative` 模式在 experiment config 固定。精确模式未判定时应报告阻塞，先完成独立精确计算再冻结结果并重放；不允许用后续真实查询修正前一步认证。保守模式继续查询，但所有策略使用相同确定性预算和固定证书快照。若 L 近似，只能比较返回权重的认证成本，不能宣称精确 R regret。预算初值每状态 2,000 B&B 节点；壁钟超时属于工程故障，不作为可变数学结果。每个实际路径记录确定判定/未判定数量、证据与 solver 统计。

## 7. 任务、Oracle 与数据集接口

### 7.1 私有任务与公开先验

```python
@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    n: int
    law: tuple[Fraction, ...]    # length 2**n, MSB-first, sum == 1
    family: str                 # private diagnostic label
    profile_id: str
    metadata: dict              # private; generation parameters

    def public_marginals(self) -> tuple[Fraction, ...]: ...
    def full_moments(self) -> tuple[Fraction, ...]: ...  # private, EdgeIndex order

@dataclass(frozen=True)
class TaskBank:
    dataset_id: str
    split: str
    tasks: tuple[TaskSpec, ...]
    probabilities: tuple[Fraction, ...]  # normalized, explicit prior

class TaskGenerator(Protocol):
    def generate(self, p: tuple[Fraction, ...], *, family: str,
                 rng: 'np.random.Generator') -> TaskSpec: ...

class QueryOracle:
    def __init__(self, task: TaskSpec): ...
    def marginals(self) -> tuple[Fraction, ...]: ...
    def query(self, edge: Edge) -> Fraction: ...
```

TaskSpec 的 p、q 均从 law 派生，不允许同时维护可能互相矛盾的独立真值。读取外部完整矩 benchmark 时，须附合法 law 或求解并验证其相容分布；合成 benchmark 优先直接构造精确 law。每个 episode 内 task 固定，Oracle 对同一边的值确定；重复查询由 env 拒绝。只有 runner/env 能构造实际 Oracle；规划模拟只能使用独立候选生成器或明确授权的有限先验，不能获得当前真值对象。

### 7.2 主任务生成与分割

沿用 V1 §5 的 120 等概率原子、固定边际计数及 F1–F4 各 25% 的生成机制。先构造合法联合分布，再提取全部矩。允许 family 专用构造，统一输出 TaskSpec；F1/F3/F4 每列随机交换次数取 {0,3,12,30}，保持列边际；F3 的互补组三列错误初始互斥。边际取 0.70 到 0.85，步长 0.025。V1 的种子、生成器版本和所有采样参数显式保存在 manifest。

| split | V1 初始规模 | 使用权限 |
|---|---:|---|
| pilot | 256 | 开发、生成器和认证吞吐诊断 |
| train | 48×32 = 1536 | DQN 采样、训练先验、专家预训练 |
| validation | 12×32 = 384 | 选型与 checkpoint，不做梯度更新 |
| test-id | 12×32 = 384 | 最终同分布评估，profile 未见 |
| test-conditional | 12×32 = 384 | 共享训练 profile，完整矩不同 |
| test-ood | 256 | 分层压力测试，不参与调参 |

同一 profile 指排序 p 多重集。普通 ID 分割 profile 不重叠，conditional 特意共享 profile。对 n=5 可枚举 120 个节点排列，选择 `(p, q_E)` 的规范序列最小值作为等价类键；同一完整二阶矩的不同高阶 law 不算新的信息获取实例。跨分割去重，且在分割之后才做编号增强；生成失败或重复超预算时停止并报告，不能静默减少样本数。生成器可在 pilot 后调节，但必须在正式数据冻结之前记录版本变化。

### 7.3 Manifest 格式

`artifacts/datasets/<dataset_id>/manifest.json` 保存 schema、generator 版本、source hashes、base seed、split、profile 列表、task 文件哈希、family counts 及先验概率。每个 split 的 `tasks.jsonl` 为受限私有数据，含 task_id、law（Fraction 字符串数组）、family、profile_id、metadata、probability。可保存派生 p/q 用于核查，加载时必须与 law 精确比较。数据集 ID 是冻结 manifest 与 task 文件内容的哈希，不依赖绝对路径和生成日期。任何测试集派生完整 V(E) 由独立 evaluator 记录，不进入公开模型输入。测试集真实矩文件不传给普通策略或训练器。

## 8. Environment：真实与假想转移统一

### 8.1 数学服务与状态推进

```python
@dataclass(frozen=True)
class AssessedState:
    state: InformationState
    robust: RobustResult
    certification: CertificationResult
    observation: Observation

class PublicPlanningService(Protocol):
    def assess(self, state: InformationState) -> AssessedState: ...
    def query_interval(self, state: InformationState, edge: Edge) -> 'BoundResult': ...
    def hypothetical(self, state: InformationState, edge: Edge,
                     q: Fraction) -> AssessedState: ...
```

`assess` 统一执行 A(Q)、认证、公开特征生成；`hypothetical` 只接受调用者提出的已验证可行回答，生成新 InformationState 并调用 assess，绝不访问 Oracle、真实 episode 计数、replay 或真实环境状态。服务可共享公开状态缓存，另外记录假想 LP 次数。预测不可行回答时返回明确异常，由规划策略过滤/调整。策略拿到的 planning view 只暴露所需公开方法；不得返回真实任务或利用缓存枚举其他历史。假想补全存在认证未判定时，精确规划不能称最优；保守规划须按固定保守模式处理。

### 8.2 reset / step

```python
class PairQueryEnv:
    def __init__(self, oracle: QueryOracle, planning: PublicPlanningService,
                 *, epsilon: Fraction, mode: str, reward: 'RewardFunction'): ...
    def reset(self, *, seed: int | None = None) -> tuple[Observation, dict]: ...
    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict]: ...
    def public_input(self) -> PolicyInput: ...
```

环境实例与任务绑定；runner 每 episode 从 TaskBank 取任务并创建 Oracle/env，避免不同 episode 泄漏。reset 建立 Q 空集并评估；若 PASS，返回 `info['terminated_at_reset']=True`、全 False mask，runner 记录 T=0 且不调用 act、不生成 replay。step 验证 action 是有效整数、mask=True、未终止；调用 Oracle 一次，揭示 q 并更新信息；重新评估；单位成本和奖励；仅 PASS 表示 terminated。重复/越界动作抛 `InvalidActionError`，不能通过惩罚反复查询。

正常返回公开 info 可含 `edge,q,robust_lower,robust_upper,cert_status,cost,query_count,terminated_at_reset`；证书引用、耗时、私有 task_id 仅由 runner/evaluator 日志侧接收。精确模式认证 UNRESOLVED 或数学求解失败，按阻塞/工程截断报告；保守模式可继续。`truncated=True` 只表示预算/工程中断，不能作成功或 terminal bootstrap=0。正常时域 ≤ m，全部已查却未成功必须记录失败。调用 step 在终止之后拒绝。

### 8.3 公开特征

| 字段 | shape | 内容 |
|---|---|---|
| node | [n,1] | p |
| edge | [m,4] | observed mask、已查 d（未知填 0）、共同错误 Fréchet lower/upper |
| global_features | [4] | max(p)、可靠 V lower、|Q|/m、epsilon |
| action_mask | [m] | 未查且未终止 |

主实验 n=5，m=10；R3 n=3，m=3，独立训练，batch 内固定 n。GNN 支持按 n 动态构造边索引，不要求混合 n padding。新增 solver 增强特征使用独立 schema/version 和配置，不暗中修改主输入。

### 8.4 奖励接口

`RewardFunction.compute(before, action, after, cost, terminated) -> float`，主奖励 -1、gamma=1。可选 shaping 按 V1 §7.2：固定可见状态势函数，成功终点势归零；不使用实际 V(E) 或 B&B 访问进度，且不裁剪 reward。raw query cost 和 shaped reward 分开日志。截断轨迹不宣称势函数终点等价；主训练中的失败 episode 必须排查/单列，不能静默把错误状态当成功。

## 9. Policy 与基线接口

```python
class Policy(Protocol):
    def reset(self, initial: PolicyInput, *, seed: int) -> None: ...
    def act(self, observation: PolicyInput) -> int: ...

class PolicyFactory(Protocol):
    def build(self, config: dict, *, planning: PublicPlanningService | None,
              training_prior: 'AuthorizedPrior | None') -> Policy: ...
```

`act` 不负责停止，runner 只在非终止状态调用。`reset` 仅提供公开初始状态和随机种子。策略内部可以记忆查询顺序，但核心状态信息不依赖顺序。随机并列在合法最优动作集合均匀抽取，报告原始固定顺序策略时保持其规定顺序。`fit`、训练数据授权、checkpoint 加载在 factory/learning 层完成，不让测试期间的 act 隐式更新模型。每个策略注册唯一 `policy_id`，配置含参数、是否需 planning、先验权限、是否需 checkpoint 及适用 n。

| policy_id | 输入与实现 | 对照含义 |
|---|---|---|
| `random` | mask 上均匀抽取 | 随机基线 |
| `fixed` | reset 时由 p/训练先验预定边序，act 取首个未查 | 非自适应基线 |
| `strong3` | 优先最高 p 的三元组，完成后按预定规则扩展 | 强结构基线 |
| `triangle` | 按 V1 的潜在增益/剩余边数评分，无正分回退 random | 结构自适应 |
| `vwq` | legacy two-copy LP，选择最小 worst remaining width | 原研究目标对照 |
| `product_myopic` | product 预测后调用公开假想 A(Q)，不可行预测跳过；全不可用回退 random，记录次数 | 原 Part 6 基线 |
| `adv_grid` | 可行网格的最坏下一步保证，记录网格精度 | 可选历史基线 |
| `expected1` | 条件回答预测 + 一步通过概率/代理 gap | 强规划基线 |
| `lookahead2` | 同条件模型 + 两步递推和叶估计 | 长程规划对照 |
| `finite_dp` | 显式有限先验、精确条件分组及 Bellman DP | 理论/专家基准 |
| `graph_dqn` | 共享消息传递 + masked Double DQN | 主 RL |
| `mlp_dqn` | 扁平特征 + masked Double DQN | 网络消融 |

`full_query` 只作为全部信息性能/查询上限参考，自动终止下不是强制查全的正常策略；`no_query` 是 A0 性能参考，未认证时不得算成功。固定预算曲线记录正常轨迹达到各预算的 V，提前终止后用最后 V 延展，不产生虚假查询。

条件回答模型接口 `predict(state, edge) -> tuple[(q, probability), ...]`，只用训练先验或已知生成规律独立重生成候选，默认 128 候选、带宽 2/120、最多 8 个回答代表点；每个假想回答验证可行，概率归一化。规划的候选生成种子可由公开历史键和实验种子派生；相同输入及配置重现相同结果。二步预测应以追加后的公开历史重新条件化；不能在候选分支偷偷读真实 episode 另一条边。

有限 DP 接口 `solve(prior, planning, epsilon) -> DPResult`；递归从公开历史查表，对同 p 的先验候选按观察值精确筛选、按下一边值分组。DP 表以公开状态和 prior hash 为键，输出最优动作集合、期望成本、证书引用、访问状态计数。候选集唯一仍不代表认证成功。精确 DP 必须对其递推访问的所有状态使用精确认证；有限先验 DP 只在该先验上构成最优基准。对于主未知先验，它不是普遍理论下界。若 DP 知道测试 benchmark 的公开有限先验而 DQN 不知道，标注 `oracle_prior_reference`；不能将测试 DP 数据用于训练。精确固定顺序可枚举顺序或用子集 DP，并允许自动提前停止。

## 10. Learning：DQN、Replay 与训练器

```python
class QNetwork(nn.Module):  # nn = torch.nn
    def forward(self, node, edge, global_features, edge_index): ...  # [B,m]

@dataclass(frozen=True)
class Transition:
    observation: Observation
    action: int
    reward: float
    next_observation: Observation
    terminated: bool
    truncated: bool

class ReplayBuffer:
    def add(self, transition: Transition) -> None: ...
    def sample(self, batch_size: int, rng) -> 'Batch': ...
    def state_dict(self) -> dict: ...

class DoubleDQNTrainer:
    def observe(self, transition: Transition) -> None: ...
    def update(self) -> 'TrainStats': ...
    def save(self, path) -> None: ...
    def restore(self, path) -> None: ...
```

主网络 64 维节点/边 embedding，两层双向消息传递、mean aggregation、共享节点更新及残差；全图 mean pooling 拼接全局特征；边评分输入 `[h_i+h_j, abs(h_i-h_j), e_ij, graph_context]`（256 维），MLP 256→128→1。输出原始 Q 值，非法动作仅在选择/target 时 mask 为负无穷，不将负无穷输入 loss。终止样本不求全 False mask 的 argmax。在线网络选择下一合法动作，目标网络评价；Huber loss、gamma=1，正样本 reward=-1。网络置换等变由测试验证，不依赖节点 ID embedding。

沿用 V1 初始配置：AdamW lr=3e-4, weight decay=1e-5；replay 50000、warmup 1000、batch 128；每 4 交互更新 4 次；每 500 梯度步硬同步 target；探索率 1→.05（前 12000 正常 interactions）；grad norm 10；每 seed 30000 interactions、每 2000 验证；seeds 11,22,33,44,55。主训练 epsilon=.01，其他容差单独训练或明确标为 zero-shot。正式配置必须由 pilot 冻结，验证集最低平均成功认证成本选 checkpoint，存在故障不得仅按成功样本成本排序。

Runner 为唯一的 episode 调用循环；训练时 `on_transition` hook 将正常转移交给 trainer，非学习评估使用 no-op hook。工程故障轨迹不作为正常终止 target；训练 runner 先缓冲当 episode 的轨迹，确认正常完成再提交 replay，避免未处理失败的片段污染 replay（更新可按已提交的正常交互数触发）。记录真实交互、提交 replay、梯度步、验证时刻的差异；此提交时序是工程选择，不改变 V1 reward/target。pilot 可比较逐步提交的效率，但异常数据处理必须明确。

checkpoint 保存 online/target、optimizer、replay（完整可恢复模式）、训练计数、探索进度、所有 RNG 状态、数据 manifest hash、配置 hash、特征/边索引 schema、算法版本、最佳验证结果。resume 时严格核对版本和数据分割；不兼容时拒绝，不静默重新初始化。轻量推理 checkpoint 只保存网络与必要配置，明确不可恢复训练。加载本地受信 checkpoint；不执行未知来源 pickle。

## 11. Benchmark 接入：统一插件式协议

### 11.1 Benchmark 不重复实现环境

Benchmark 的职责是定义一组任务、采样/评估先验、公开适用域、认证容差和可选参考值。它不应自行写训练 loop、step、reward 或停止策略。一个 Benchmark 可注入经证明的专用 certifier（例如 R3 解析器），但其判定仍须对所有相容补全成立。

```python
@dataclass(frozen=True)
class BenchmarkSpec:
    benchmark_id: str
    version: str
    n: int
    epsilon: Fraction
    query_cost: Fraction
    certificate_profile: str      # general, r3_analytic, hidden_proof
    reference: 'ReferenceSpec | None'

@dataclass(frozen=True)
class ReferenceSpec:
    kind: str                     # proven, exact_dp, historical_fixture, none
    scope: str                    # task bank, prior, epsilon, cert protocol
    values: dict[str, Fraction]   # e.g. optimal_mean_cost
    source: str

class Benchmark(Protocol):
    def spec(self) -> BenchmarkSpec: ...
    def build_bank(self, split: str, *, seed: int, config: dict) -> TaskBank: ...
    def validate(self, bank: TaskBank) -> 'ValidationReport': ...

class BenchmarkRegistry:
    def register(self, benchmark_id: str, factory) -> None: ...
    def get(self, benchmark_id: str) -> Benchmark: ...
```

registry 由 CLI composition root 显式注册内置工厂；runner 只依赖 Benchmark 接口。`ReferenceSpec` 仅交给 evaluator，不能成为奖励、状态或停止阈值。自定义 benchmark 允许注册新的合法生成器、prior 和已证明认证器；V1 只允许 n=3/5 完整权重优化，超范围立即报不支持。任务 bank 权限与真实 episode 私有任务分开；先验参考可以含所有候选完整矩及其先验概率，但不能含本次被选中候选的 ID。

### 11.2 内置 Benchmark 清单

| benchmark_id | 内容 | 认证器 | 参考值/用途 |
|---|---|---|---|
| `r3_table1` | p=(.8,.6,.5)，报告（2）表 1 三输入，均匀，epsilon=0 | r3_analytic，通用交叉验证 | 最优平均 7/3；最优固定 8/3；worst=3 |
| `r3_random` | 合法随机三模型历史 | r3_analytic | 与通用认证逐状态交叉验证 |
| `hidden_triple5` | 十个均匀位置，p=.75，内部 d=0、其他 1/12，epsilon=0 或 .01 | hidden_proof，通用交叉验证 | 最优平均 51/10、最坏 7；固定 38/5、最坏 10 |
| `general5` | F1–F4 主任务及六类 split | general | 不预设 RL 优越；主对比 |
| `finite_prior5` | 同 p 的 8–16 个合法完整矩及显式 prior | general | 精确 DP 与策略 regret |
| `solver_regression` | A0、star 37/38、product triangle 163/200、末边端点等 | 数学测试 harness | 不计入 R 平均成本 |
| `historical_part6` | product oracle 下固定 horizon 历史策略结果 | 旧流程隔离 replay | 只比较历史目标，非 R 主实验 |

R3 构造：d 输入依次 `(1/20,3/20,0)`, `(3/20,0,1/20)`, `(0,0,1/10)`，顺序为数学 12,13,23；使用报告的 u=0 双错/单错/全对质量构造。Hidden Triple 构造：按报告附录 A，U=1/3 概率 3/4、U=0 概率 1/4，条件下三元组错误状态为三种单错各概率 U、全对概率 1-3U，其他模型条件独立错误概率 U，精确合并状态概率。不能将 F3 的简单随机外部列生成器替代这个精确基准。基准报告（2）§4.2–4.4 和附录 A/B 为理论值依据。

### 11.3 新 Benchmark 的接入示例（接口设计）

```python
# benchmarks/example.py — illustrative only
class ExampleFive:
    def spec(self):
        return BenchmarkSpec('example5', '1', 5, Fraction(1,100),
                             Fraction(1), 'general', None)
    def build_bank(self, split, *, seed, config):
        # generate or load valid joint laws; attach a normalized prior
        ...
    def validate(self, bank):
        # exact mass / moment checks, split isolation, spec compatibility
        ...

# Composition root: registry.register('example5', ExampleFive)
```

新增一个基准只需新增模块、配置、fixture/manifest 与测试，再显式注册 factory；无需更改模型网络、训练循环或 evaluator。若任务需要额外公开特征、非单位成本或新动作，则属于协议版本扩展，不允许仅在 benchmark 内修改语义。接入测试至少覆盖 bank 合法、reset/step、mask、停止证书、随机与一个结构策略运行、相同输入重放一致、评价输出 schema；有参考值时验证 DP 或解析策略复现。

## 12. Runner、评价与实验协议

### 12.1 单一执行链

```python
class EpisodeRunner:
    def run(self, task: TaskSpec, policy: Policy, *, seed: int,
            on_transition=None) -> 'EpisodeResult': ...

class Evaluator:
    def evaluate(self, bank: TaskBank, policy_factory: PolicyFactory,
                 *, seeds: tuple[int, ...]) -> 'EvaluationResult': ...

class MetricAggregator:
    def aggregate(self, episodes, *, reference=None) -> dict: ...
    def paired_compare(self, a, b, *, bootstrap_seed: int) -> dict: ...
```

执行顺序：runner 按冻结 manifest 取 task → 创建私有 Oracle → env.reset → 若 PASS 直接记录 → 构造公开 PolicyInput → policy.act → env.step → 日志及可选训练 hook → 重复直到终止/故障。evaluator 在 episode 结束后才读取私有完整矩并独立求 V(E)；任何离线诊断不回流当前策略。实际例差距 `V(E)-A_m(W;Q_T)` 仅离线统计，与所有补全差距 Γ 不等价。全局认证的证据须单独保存及复验。

### 12.2 评价接口与实验矩阵

主指标平均认证成本，所有任务包含 reset 即成功 T=0；精确先验基准可计算 policy regret。输出中位数、P90/P95、最大值、认证成功、故障、UNRESOLVED 状态比例、实际返回权重可靠下界、固定预算 V 曲线、family 分层、真实离线 gap、LP/B&B/cache 统计及运行耗时。任何失败任务保留，不能将仅成功均值冒充总体均值；精确主比较须完整成功并消除未判定，否则报告未完成或独立保守协议。与 DP 比较只在同先验、同容差、同认证语义下计算 regret。采用同任务、同协议配对；随机基线每任务 10 次，先按任务取平均；profile 聚类 bootstrap 2000 次给 95% 区间，跨 seed 波动单列。

E0 数学回归 → E1 R3/Hidden Triple 小基准 → E2 general5 主比较 → E3 图/MLP 和证书特征 → E4 shaping/专家预训练 → E5 泛化及容差。核心 E0–E2；后续在已验证基础上开展。选择最强非学习基线只用 validation；ID、conditional、OOD 最终独立报告。在线规划计算与真实查询成本分列，不能因规划调用额外 LP 就计为真实查询，也不能隐藏预计算时间。

## 13. CLI、配置、缓存与持久化

### 13.1 运行入口

从仓库根目录运行。建议 `python -m pip install -e './task_extention[dev,train]'`，使用 `pyproject.toml` 中的包配置将 `rl_query` 安装为独立 package。下列命令是规划好的 CLI，当前尚无相应实现。所有相对路径以仓库根目录为基准；CLI 显式 `--root` 可覆盖仓库定位，产物默认只能写入 `task_extention/artifacts/`。

```bash
python -m rl_query.cli list-benchmarks
python -m rl_query.cli list-policies
python -m rl_query.cli verify --suite regression
python -m rl_query.cli generate --config task_extention/configs/general5_pilot.json
python -m rl_query.cli pilot --config task_extention/configs/general5_pilot.json --dataset <dataset_id>
python -m rl_query.cli generate --config task_extention/configs/general5_main.json
python -m rl_query.cli benchmark --config task_extention/configs/r3.json --policies random,fixed,finite_dp
python -m rl_query.cli benchmark --config task_extention/configs/hidden_triple.json --policies random,strong3,finite_dp
python -m rl_query.cli train --config task_extention/configs/general5_main.json --dataset <dataset_id> --policy graph_dqn --seed 11
python -m rl_query.cli evaluate --config task_extention/configs/general5_main.json --dataset <dataset_id> --split test-id --policies random,triangle,graph_dqn --checkpoint <path>
python -m rl_query.cli report --run <run_id>
```

`generate` 产出 immutable manifest；`pilot` 诊断认证效率/数据质量；`benchmark` 解析或 DP/启发式；`train` 只读 train/validation；`evaluate` 只推理；`report` 只读日志。`verify` 无需 torch 即可执行数学测试（依赖按需加载）。CLI 错误返回非零 exit code，禁止覆盖已有 run；resume 显式指定 run/checkpoint。配置使用 JSON，包含 `schema_version, benchmark_id, n, epsilon, cost, mode, solver, certification, dataset, features, policy, training, evaluation, seeds`。分层配置通过显式合并 base + experiment + CLI override，未知字段拒绝；effective config 在执行前冻结。认证 epsilon、探索 epsilon、测量 epsilon 使用不同字段 `cert_epsilon`, `exploration_rate`, `measurement_error`；V1 measurement_error=0。

### 13.2 缓存与证书快照

采用公开信息 key，区分以下缓存：

| cache | key 至少包含 | value |
|---|---|---|
| robust | state key、rule catalog hash、solver/proof/backend version、数值策略与预算 | RobustResult、proof refs |
| cert | robust key、实际返回 rule/可靠 lower、cert epsilon、cert profile、模式、算法/预算版本 | CertificationResult、证据 |
| interval | state key、edge、backend/version | 安全矩区间 |
| DP | state key、prior hash、cert snapshot、cost、epsilon | 最优剩余成本与动作集合 |

持久化建议 SQLite（stdlib sqlite3），原子事务；证书大对象为内容寻址 JSON，校验 hash 后再读取。原始 float LP 候选可缓存但不能冒充 verified。内存 LRU 为前端，cache key 不使用 task_id、真实完整 q、family 或未来回答。cache version 变化自动命名新 namespace；不自动把旧 UNRESOLVED 升格。精确认证离线补算后必须产出新的冻结 snapshot 并重放全部对照；保守实验同一公开状态在所有策略中返回相同判定，固定节点预算、规则顺序、确定性见证生成和 snapshot。策略执行顺序不能改变结果。冷/热缓存分别统计；假想状态预计算和 DP 成本另报。不得遍历 cache 内容获取其他 episode 的隐藏状态。

### 13.3 Run 产物格式

```text
artifacts/runs/<run_id>/
  effective_config.json
  provenance.json             # code/data/config/cache hashes, seed, versions, device
  episodes.jsonl              # task_id (private log), policy, cost, terminal, failure, metrics
  transitions.jsonl           # visible history/action/answer, V bounds, cert status, proof ref
  solver_stats.jsonl          # actual vs hypothetical, LP calls, nodes, time, cache hits
  proofs/                     # or immutable content-addressed proof store refs
  training.jsonl              # updates, loss, epsilon, counts
  validation.jsonl
  checkpoints/               # train only
  summary.json
  tables/                     # CSV
  figures/                    # generated only by report
```

每条 episode 至少含 `run_id, benchmark_id, dataset_id, split, task_id, policy_id, seed, cert_mode, cert_epsilon, status, total_cost, queries, final_rule, final_lower, final_upper, proof_ref, unresolved_count, failure_reason`。status 分 `certified`, `truncated`, `solver_failed`, `unresolved_exact`, `invalid_action` 等。transition 记录 step、public state key、edge、q、raw cost、reward、terminated/truncated；不可把 evaluator 私有字段作为 Replay 特征。统计用 Fraction 字符串保存精确值，同时提供用于绘图的 float 列。依赖版本、硬件、git revision 或源码文件 hash、seed 派生规则须记录。所有写入路径在本扩展内；测试临时目录也可配置到 `task_extention/artifacts/test_tmp/`，避免旧结果或提交文件被覆盖。

## 14. 测试与验收设计

| 层 | 测试重点 | 通过标准 |
|---|---|---|
| Core | 边索引、MSB 状态顺序、Fraction 序列化、置换、非法键 | round-trip 精确；排列同步；无 float cache key |
| Legacy | 原代码导入、版本/路径检查、4/81 枚举、原接口 | 复现本次 smoke test；不写原 results |
| Robust | A0、单边零增益、star、triangle、独立验证 | V(empty)=pmax；37/38、163/200 精确；沿真实路径 V 单调不减 |
| Certification | R3 任意历史、末边端点、Hidden Triple、阈值等号、全查、逻辑补全、Farkas/分支覆盖 | 已知精确 U 一致；零错误 PASS；篡改证书拒绝；超预算明确 UNRESOLVED |
| Data | 120 原子合法性、列交换、F3 k=0、F1 k=0、split 去重 | 256 pilot 合法；不跨 split 共享矩等价类；哈希可复现 |
| Environment | reset 即终止、重复动作、真实查询次数、假想不改变 env、故障截断 | 正常 T≤m；return=-T；终止 mask 全 False；无隐藏信息输入 |
| Policy | 所有 baseline 合法动作、预测可行性、fallback、并列种子 | 相同 seed 重放；真实 Oracle 只被 env 调用 |
| Exact DP | R3、Hidden Triple、有限 prior 固定顺序 | 7/3、8/3、5.1、7.6、最坏 7/10 分别复现；单候选不提前认证 |
| Learning | 张量、梯度、mask target、terminal、checkpoint 恢复、GNN 等变 | 无非法 argmax / NaN；置换后评分同步；resume 结果一致至声明的设备容差 |
| Integration | CLI generate→benchmark→train smoke→evaluate→report | 全链产物 schema 正确；无旧文件修改；失败可追踪 |
| Performance | 256 pilot、随机/Strong-3/结构策略、近阈值状态 | 报告时间分位、LP/B&B、未判定率；>5% 未判定触发优化，不降认证要求 |

重要 adversarial tests：同 p、同公开历史、不同隐藏 q 的两个 task，应产生完全相同 solver/cert、特征和相同 seed 下动作；把真实 task ID/完整矩替换不影响当前决策；训练无法加载 test bank；策略先后顺序不影响固定 snapshot 的停止；在已知真实 V(E) 很低但可能有更好补全时不得 PASS；存在不可行逐对矩组合时拒绝；等号按精确比较；终止时返回的 W 本身拥有可靠 lower。U 的可靠上下界须满足 U≥V，精确 U 随信息单调不增；代理上界不能当精确 U 验证。证书重放不依赖原求解器报告 success。

## 15. 后续实现依赖与交付边界

这是架构依赖关系，不是本地 Agent 的任务书：

| 工程依赖 | 设计完成后需验证的接口 |
|---|---|
| core + legacy → solver/robust + proofs | 原求解器正确性与统一有理数契约 |
| solver/robust + proofs → certification | exact / conservative 三值语义与证书重放 |
| core → tasks（可与 solver 并行） | 合法 law、分割与 manifest |
| certification + tasks → env + planning | 真实/假想转移共用数学服务 |
| env + benchmark registry → runner + baselines + exact DP | 同协议运行、理论基准复现 |
| env + runner + networks → trainer | masked DQN 训练与 checkpoint |
| runner + evaluator + metrics → experiments/reporting | 配对结果、故障、泛化与消融 |

在一般认证实现及 pilot 完成前，不能宣称主五模型精确 R 可大规模训练。可以先通过 R3 和 Hidden Triple 解析认证验证整个架构。若一般认证吞吐不足，按 V1 的独立保守模式/缩小 exact bank 处理，明确区别任务目标。训练是否优于 Strong-3、Triangle 或 lookahead 由实验决定。

## 16. 资料来源、决策与本次验证范围

- `RL_query_research_progress.md`：题面、现有研究进展、RL 元素组织。
- `RL_query_design_v1.md`：§4 认证推导、§5 生成及分割、§6–8 交互与学习、§9 评价、§10 验收；本架构将其原建议目录 `task_b2/part7_rl_query/` 替换为用户指定仓库根 `task_extention/`。
- `report_09_taskB-project2_zh(1).pdf`：《准确率的可达界与稳健权重》，§4–5，规则枚举、star 反例、单边不足性、宽度目标差异。
- `report_09_taskB-project2_zh(2).pdf`：《准确率的可达界与三模型的成对查询》，§4 与附录 A/B，严格认证、三模型与隐藏三元组基准。
- `Ensemble-voting-under-dependence.zip`：根 README、§3 列出的实际源码和结果路径。

本次联网检索不可用，未进行新的在线论文/软件版本调查；工程选型依据已提供材料与通用 Python/RL 工程知识。未对外部包最新 API 或版本做在线确认。新增架构中的类型名、文件名、registry、JSON schema、SQLite 缓存、CLI、精确/保守隔离和 replay 提交时序均为本次工程决策；不是仓库已有实现。未执行新 B&B、环境、数据生成、DP 或训练；只对现有求解器和 VWQ 进行了 §3 的 smoke test。文档中代码片段为接口规格，后续实施需按测试契约验证。

**文档优先级：** 用户指定 `task_extention/` 路径和原题面约束优先；数学正确性以两份报告及经过验证的推导为依据；RL 算法默认值以 V1 设计为依据；工程目录、模块边界与接口以本文为依据。实施过程中若发现冲突或不可行，记录在 `docs/decisions.md` 并同步更新接口版本，不静默改变研究目标。
