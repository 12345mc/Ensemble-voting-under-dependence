# task_RL — RL2 工程架构与接口规范

- 协议：`RL2-20261130`；架构版本：`1.0`；本文件是待实施规范。
- 位置：`<repo>/task_RL/ARCHITECTURE.md`。
- 配套文件：同目录 `IMPLEMENTATION_PLAN.md`（阶段、预算、实验矩阵、门禁的执行依据）。
- 输入依据：最新 `task_extention(1).zip` 中的源码、`docs/project_report.md`、`docs/protocol_g07.md`、`docs/n7_feasibility.md`、`docs/local_gpu.md`，以及第三版 Project Report。实际本地版本以 RG00 冻结的清单为准。

## 0. 架构决策简表

| 关注点 | 选型 | 边界 |
|---|---|---|
| 工作区 | 独立 `task_RL`、Python 包 `rl_stage2` | 旧 `task_extention`、`task_b2` 只读 |
| 主任务 | A5-C 五模型 Conservative-R | 与旧 RL 同认证协议；A5-E 独立可选 |
| 策略 | Masked Graph Double DQN | 只做 RL；MLP 为必要 RL 消融 |
| 数据 | 冻结 bank、训练专属 offline shards、列式 replay | 不访问测试任务隐含信息 |
| 数学后端 | 旧求解/证书复用，结构证书适配 | 认证在 CPU；GPU 不决定 PASS |
| 并行 | CPU worker + 单 GPU learner + 有界队列 | 实测吞吐决定 batch/worker/UTD |
| 多规模 | n 分桶、共享图参数、独立 action index | RG05 通过后才开发/运行 n7 |
| n7 | PairBench 结构证明优先 | Full7/Restricted7 独立条件性扩展 |
| 评价 | 冻结旧/新 RL 的配对评估 | 不运行 Lookahead2 等非 RL 策略 |
| 复现 | 内容寻址、schema 版本、原子 checkpoint、RG 门禁 | 不覆盖旧实验或改写旧 G08/G09 |

## 1. 目标、数学与范围

使用原题面记号：n 个二元正确性指标，边际为 $p_i$，查询边 $e=(i,j)$ 返回精确共同正确概率 $q_{ij}$；$E$ 为全部无序边，$Q$ 为已测边集合，$d_{ij}=1-p_i-p_j+q_{ij}$。$V(Q)$ 是当前信息下最优鲁棒保证；$U(Q)$ 是所有可行补全的完整二阶信息最优保证的最大值。返回实际权重 $W$ 的可靠下界记为 $L(Q)$；只有可靠证书证明 $U(Q)\le L(Q)+\epsilon$ 时终止。允许 $L(Q)<V(Q)$ 的结构/保守后端，不得把二者混同。每次查询成本1、原始 reward=-1、gamma=1；没有 STOP 动作。数学定义及平票计错沿用报告。

只允许训练、复现和评价 RL；旧 DP 最优值/解析证明直接引用；必要数学、数据、GPU 和环境正确性测试允许。禁止调用旧 `policies/baselines.py`、`policies/dp.py`、Lookahead2、Expected1、VWQ、Triangle、Kernel Neighbor、固定顺序或随机查询对照的运行入口。epsilon-greedy 随机探索属于 RL；三元组特征属于 RL 输入；离线单步真实转移属于 RL 训练数据，三者均不构成单独的非 RL 策略。策略禁止使用旧 `PlanningView.hypothetical` / `query_interval` 做动作搜索。旧 `PublicPlanningService.assess` 的数学评估可以复用。

严格先五后七：RG05=PASS 后才允许 R06–R08 相关实现与运行；RG00 可登记旧 n7 资源路径及哈希。本文的 n7 接口是预先规划，不代表现在授权开发。五模型性能目标未达到可以是研究负结果，只有完成全部必要评估和正确性门禁才能进入 n7。

## 2. 工作区布局及模块所有权

```text
<repo>/
├── task_b2/                         # 如存在，只读
├── task_extention/                  # RL1 历史源码/数据/报告/产物，只读
└── task_RL/
    ├── ARCHITECTURE.md
    ├── IMPLEMENTATION_PLAN.md
    ├── README.md
    ├── pyproject.toml
    ├── requirements.lock
    ├── docs/
    │   ├── inputs/                  # 原始资源索引/可选只读副本
    │   ├── source_manifest.json
    │   ├── protocol.md
    │   ├── decisions.md
    │   ├── progress.md
    │   ├── gpu_profile.md
    │   ├── n5_report.md
    │   ├── project_report_RL2.md
    │   └── gates/RG00.json ... RG09.json
    ├── configs/
    │   ├── performance/profile.json
    │   ├── n5/{coverage,hybrid,certificate,multistep,triangle,shaping,auxiliary,mlp,formal}.json
    │   └── n7/{hidden_direct,hidden_transfer,mixed,shift}.json  # RG05 后
    ├── rl_stage2/
    │   ├── __init__.py
    │   ├── cli.py
    │   ├── configuration.py
    │   ├── adapters/
    │   │   ├── resources.py         # 安全路径、只读清单、文件哈希
    │   │   ├── legacy.py            # 旧包导入、精确状态与结果转换
    │   │   ├── legacy_bank.py       # bank v1 序列化兼容与恢复
    │   │   ├── checkpoints.py       # 旧推理加载、权重映射
    │   │   └── pairbench.py         # RG05 后实现
    │   ├── core/
    │   │   ├── state.py             # EdgeIndex/PublicState/有理数
    │   │   ├── contracts.py         # Assessment/Observation/Transition/Episode
    │   │   ├── schemas.py           # schema、序列化及版本检查
    │   │   └── features.py          # 公开特征、三元组索引
    │   ├── env/
    │   │   ├── oracle.py            # 私有 law 与 query accounting
    │   │   ├── certification.py     # 后端 Protocol、旧 A5-C adapter
    │   │   ├── cache.py             # split 隔离的可信 assessment 缓存
    │   │   ├── environment.py       # reset/step/自动终止
    │   │   ├── workers.py           # CPU spawn worker、消息协议
    │   │   └── rollout.py           # 批量 actor、episode 提交与背压
    │   ├── data/
    │   │   ├── banks.py             # split access、benchmark registry
    │   │   ├── scheduler.py         # 无放回分层 epoch
    │   │   ├── offline.py           # 真实历史及单步转移构建
    │   │   ├── shards.py            # 不可变分片与列式 schema
    │   │   └── certificate_labels.py # 条件性完整 DAG 标签
    │   ├── learning/
    │   │   ├── networks.py          # 图网络/MLP/可选 triangle encoder
    │   │   ├── replay.py            # columnar ring、strata、offline mix
    │   │   ├── batching.py          # n 分桶、pinned/GPU buffer
    │   │   ├── targets.py           # masked DDQN、多步及 shaping
    │   │   ├── trainer.py           # 单 learner、梯度更新
    │   │   ├── policy.py            # public-only 批量动作
    │   │   ├── checkpoint.py        # 原子保存、恢复、迁移
    │   │   └── profiling.py         # CPU/GPU/queue 性能采集
    │   └── experiments/
    │       ├── runner.py            # 预算、训练循环、验证调度
    │       ├── freeze.py            # 正式实验封存
    │       ├── evaluation.py        # 只读冻结 RL 评估
    │       ├── statistics.py        # 配对、profile 聚类 bootstrap
    │       └── gates.py             # RG 门禁及证据校验
    ├── tools/                       # CLI 薄封装，不重复算法
    ├── tests/                       # unit/property/regression/integration
    ├── artifacts/
    │   ├── imports/
    │   ├── datasets/
    │   ├── cache/
    │   ├── offline/
    │   ├── profiles/
    │   ├── runs/n5/<protocol>/<run_id>/
    │   ├── runs/n7/<protocol>/<run_id>/
    │   ├── evaluation/<freeze_id>/
    │   └── verification/RGxx/
    └── .cache/                       # 本轮 venv/wheels/tmp/编译缓存
```

n7 解锁后，增加 `env/structural.py`（PairBench 结构证明后端）、必要的多规模支持；若精确五模型可用，再增加 `env/facets.py` 或其适配器；Restricted7 若获准独立实现 `env/restricted.py`。其余文件按需要拆分，不为目录完整而创建空实现。文件名是本轮建议的模块契约；`IMPLEMENTATION_PLAN.md` 中的目录及接口必须保持可追踪。

### 2.1 依赖方向

```mermaid
flowchart TD
  CLI[CLI / gate checks] --> RUN[Experiment runner]
  RUN --> BANK[Bank / scheduler]
  RUN --> ACT[Rollout coordinator]
  BANK --> ORA[Private oracle workers]
  ACT --> POL[Public RL policy]
  ACT --> ORA
  ORA --> ENV[Environment / assessment]
  ENV --> CERT[Certification backend / cache]
  CERT --> OLD[Read-only legacy adapter]
  ENV --> DATA[Validated episode / shards]
  DATA --> REP[Columnar replay / batcher]
  REP --> GPU[Single GPU learner]
  GPU --> POL
  RUN --> FREEZE[Freeze / independent evaluation]
```

`core` 无业务 I/O、不导入 trainer/旧包；`adapters` 依赖 core 并集中访问旧包；env 依赖 core 和认证 adapter，不依赖神经网络；data 依赖 core/env 进行训练经验生产；learning 只消费公开 tensor 和训练标签，不依赖 TaskSpec、Oracle、bank reader、规划器；experiments 编排这些模块。`policy` 不接受完整 episode、私有 task 对象或 certifier callable。GPU learner 是唯一可更新参数及优化器的组件。

## 3. 历史实现审计与复用边界

以下函数签名来自上传 ZIP 中实际源码（不是新接口已完成的声明）。

| 旧文件/接口 | 复用方式与限制 |
|---|---|
| `core/state.py: EdgeIndex(n), InformationState(p, observed), reveal(), key()` | 原 n 只接受3/5；新 PublicState 自有实现，旧3/5适配保留原精确语义 |
| `core/observation.py: make_observation(state, lower, epsilon, done=False)` | 冻结 node1/edge4/global4，旧 checkpoint 使用原 schema；新增特征单独版本 |
| `tasks/model.py: TaskSpec.from_law(...), TaskBank.create(split,tasks,probabilities=None), QueryOracle(task)` | 保留 law、ID、先验、MSB 编码；仅数据/环境端访问私有字段 |
| `tasks/store.py: read_bank(dataset_id, *, root, training, benchmark_id, expected_split)` | 只读验证可复用；`write_bank` 将写入限制在旧 EXTENSION，新 writer 复刻 canonical bytes 并测试 hash |
| `solver/robust.py: RobustSolver.solve(state), verify_robust(...)` | n3/n5 规则求解与证书；不能用作一般 n7 求解器 |
| `solver/certification/hybrid.py: Certifier(solver=None, *, node_budget, profile, witness_budget); check(state,robust,epsilon); verify_certificate(...)` | A5-C 固定预算16/4；必须保留真实 proof，不只复制数值 |
| `env/planning.py: PublicPlanningService.assess(state)` | 可调用公开数学评估；不暴露 `view/hypothetical/query_interval` 给策略 |
| `env/environment.py: PairQueryEnv(...,epsilon,mode,reward); reset(); step(action)` | 旧语义回归参考，新环境统一三种规模、独立写入与证书字段 |
| `learning/networks.py: QNetwork(n,hidden=64); forward(node,edge,global_features,edge_index=None)` | 原参数与两层消息传递优先复用；原构造绑定旧 EdgeIndex，n7 使用新 index 与同构参数 |
| `learning/trainer.py: double_dqn_targets(...), DoubleDQNTrainer(...), load_policy(path,device=...)` | 数学 target/原网络参考；旧 loader 限制旧路径和 schema，trainer 保存绑定旧根，新 loader/trainer 自有路径 |
| `learning/replay.py: Transition.validate(), ReplayBuffer.add/sample/state_dict` | 保持原始 -1 契约；对象式 replay 替换为列式，n-step 是独立训练样本 |
| `learning/experiment.py: train(...), validate(...)` | 旧训练入口不执行；其根目录与预算逻辑为参考 |
| `benchmarks/external/fixtures.py: PairBenchHiddenFive.build_bank(...)` | 只支持 n5 fixture；RG05 后独立扩展 adapter |
| `source/rl_benchmark_suite/pairbench/proofs.py: check(p,observed,lower,epsilon,profile); verify(result,p,observed,lower,epsilon,profile)` | n5/n7 p=3/4 结构证明，check 与 verify 必须使用公开状态；域外 UNRESOLVED |

导入旧包使用显式已冻结 root；`python -B` 与 `PYTHONDONTWRITEBYTECODE=1`，避免 pycache 写旧目录。独立环境安装新包、旧依赖只读导入或拷贝经审计 wheel 到新根。不要 monkey patch 旧模块；若必须复制最小函数，在 `source_manifest.json` 中记录原路径、原哈希、新路径、diff 和原因。禁用旧 CLI、旧保存入口。旧 `load_policy` 可用于原地只读合法路径；复制到新 imports 后须走独立 loader，校验 inference kind、schema、edge index、options 与 hash，再 `load_state_dict(strict=True)`。不绕过安全加载限制；旧训练态不用于本轮 resume。

## 4. Core：公开状态、精确数学、消息契约

下列 Python 类型为接口草案，方法体由 Agent 实施。所有 JSON 合同需带 `schema_version`，概率用 canonical rational string（如 `3/4`）而非 JSON float；浮点只在特征/网络层出现。

```python
from dataclasses import dataclass
from fractions import Fraction as F
from typing import Literal, Protocol
Edge = tuple[int, int]
Status = Literal['PASS','CONTINUE','UNRESOLVED']

@dataclass(frozen=True)
class PublicState:
    p: tuple[F, ...]
    observed: tuple[tuple[Edge, F], ...]   # sorted, no duplicates
    def reveal(self, edge: Edge, q: F) -> 'PublicState': ...
    def key(self) -> str: ...

class EdgeIndex:
    def __init__(self, n: int): ...
    def to_action(self, edge: Edge) -> int: ...
    def to_edge(self, action: int) -> Edge: ...

@dataclass(frozen=True)
class Assessment:
    public_state_key: str
    weights: tuple[F, ...]
    lower: F                      # verified L of returned weights
    exact_value: F | None         # V only when proved
    robust_upper: F | None        # upper bound on current V, not U
    u_lower: F | None
    u_upper: F | None             # bounds on complete-information U
    status: Status
    method: str
    proof_ref: str | None
    verified: bool
    nodes: int
    lp_calls: int

class CertificateBackend(Protocol):
    def assess(self, state: PublicState, *, protocol) -> Assessment: ...
    def verify(self, state: PublicState, result: Assessment, *, protocol) -> bool: ...
```

规则：边为 0-based `(i,j)`，i<j，lexicographic `combinations(range(n),2)`；n5 有10动作，n7 有21；联合分布状态按 MSB 编码 `k=sum(z[i]*2**(n-1-i))`。拒绝 bool/float 概率、重复边、越界动作、违反 Fréchet 的回答。逐对合法不代表联合合法，bank 构造时由真实 law 确保全局一致性。公开状态 key 不包含 task ID、机制、查询顺序；单位成本和确定性后端下同公开历史等价。轨迹日志保留顺序。历史依赖成本不在本轮主协议；将来若加入必须扩充状态 key。

`Assessment.verified` 表示对应结论和证书已核验，不能以存在 proof_ref 或 solver success 代替。CONTINUE 必须有适用的可靠未达标证明（精确模式）；保守模式允许 UNRESOLVED 后继续查询。`robust_upper` 是当前最优 V 的上界，严禁当成 U；空 U 界显式缺失。PASS 需验证返回权重和 L，再验证 U 上界及阈值。数学缓存和策略观测使用同一 assessment 版本。

## 5. Observation / Transition 数据契约

### 5.1 Feature schema

| schema | node `[n,d_n]` | edge `[m,d_e]` | global `[d_g]` | 用途 |
|---|---|---|---|---|
| `public-node1-edge4-global4-msb-lexicographic-v1` | 1 | 4 | 4 | 旧 checkpoint、R02 matched-budget |
| `obs_rl2_v1` | 1 | 5 | 13 | R04 认证感知特征 |
| `obs_rl2_v1_triangle` | 1 | 5 | 13 | 另含 triangle `[C(n,3),6]` |

旧字段严格保持：node=p；edge=(observed_mask, observed_d_or_0, max(0,r_i+r_j-1), min(r_i,r_j))；global=(pmax,L,|Q|/m,epsilon)，其中 m=|E|，r_i=1-p_i。新版边追加 `d/min(r_i,r_j)`，未查或分母0为0，mask区分真实零。新版 global 在旧4维后追加 `u_lower_or_0,u_upper_or_1,u_lower_present,u_upper_present,gap_upper,interval_width,status_continue,status_unresolved,status_pass` 共9维。gap_upper=`max(0,U_upper_or_1-L)`；interval_width 在双界存在时 `U_upper-U_lower`，否则置0，由 presence mask 区分。若使用通用安全界1，必须保留 provenance 与缺失标志；不伪装为精确 U。此13维为工程选型，后续任何字段改变须产生新 schema/hash。

triangle 六维：已查边比例、已查 d 和、未查 d 的 Fréchet 下界和、未查 d 的 Fréchet 上界和、三元组潜在保证上界（用三模型公式的乐观共同错误总量与 pmax_T）、相对当前 L 的潜在正增益。仅依据公开状态；不访问待查询矩。每个三元组无序，预计算 edge-to-triangle incidence；通过共享 MLP 编码并对包含各边的三元组 mean 聚合，不能用固定三元组编号破坏置换等变性。所有特征为 finite float32；action_mask 为 bool，终止/截断全假。编码不能触发昂贵的假想查询。

```python
@dataclass(frozen=True)
class Observation:
    schema: str
    node: 'np.ndarray'
    edge: 'np.ndarray'
    global_features: 'np.ndarray'
    action_mask: 'np.ndarray'
    triangle: 'np.ndarray | None' = None

@dataclass(frozen=True)
class Transition:
    obs: Observation
    action: int
    reward: float                 # raw, exactly -1
    next_obs: Observation
    terminated: bool
    truncated: bool
    evidence_ref: str             # metadata, never model input

class RLPolicy(Protocol):
    def act_batch(self, observations: list[Observation], *, rng, exploration) -> list[int]: ...
```

Observation 数组只读或明确复制；检查 dtype、shape、无 NaN/Inf。Transition 验证 action 在父 mask 合法、子状态仅新增一条已查边、cost=1、终止时无合法动作；真实历史精确字段另存 proof/episode ledger。`EpisodeResult` 含 task_id、seed、所有真实查询、assessment refs、cost、status、failure、timings、policy version，仅 runner/数据治理读取，不传 policy。`terminated` 仅可靠 PASS；`truncated` 是故障、协议未判定或预算中断，二者不能同时真；不将截断样本作为成功训练经验。零查询成功不生成 transition，但计入任务覆盖。

## 6. 环境、认证和缓存

```python
class PrivateOracle:
    def marginals(self) -> tuple[F, ...]: ...
    def query(self, edge: Edge) -> F: ...

class PairQueryEnv:
    def reset(self, *, task_handle, seed: int): ...  # observation, info
    def step(self, action: int): ...                 # obs,reward,terminated,truncated,info
```

环境构造持有私有 oracle 和认证后端。reset 先评估 Q=empty；已通过即结束。step 先检查合法 action，再真实查询、更新 state、评估证书、构造观测。成本以实际 oracle 调用计数，不以训练样本计数替代；非法动作不查询，记 failure。全查后仍无 PASS 为数学/实现故障，不能强制结束为成功。环境公开 info 只含可公开信息，内部 audit info 由 runner 另取。

| backend/protocol | 规则与停止 | 运行边界 |
|---|---|---|
| `A5-C` | 旧 RobustSolver+Certifier；epsilon=1/100、node_budget=16、witness_budget=4、mode=conservative；UNRESOLVED 继续 | 主线；旧新 RL 同协议 |
| `A5-E` | 经过完整性与精确证书核验的五模型凸包面/补全后端 | 可选；UNRESOLVED 截断，不能混同 A5-C |
| `S5/S7` | 独立结构协议，PairBench 的证明域及 epsilon 由 manifest 固定 | n7 在 RG05 后；不冒充全规则最优 V |
| `Restricted7-R` | 明确冻结候选权重族与同族 U、V | 条件性，独立缓存与结论 |
| `Full7-R` | 全七模型规则及可靠认证 | 无完整支持时 BLOCKED |

A5-E 若取得新版报告附录 B 的实现/表，先验证代码版本、规则81/置换7类、面完整性、精确有理数证书和独立 LP/末边端点；仅验证找到的面有效不能证明 U 上界完整。报告的196608个判定不等于当前 ZIP 已有可调用表。没有完整实现则维持 A5-C。若需要附加逐仿射面 LP 法，必须证明面全集完整并测实际成本，不将其扩展成非 RL 策略。

缓存 `AssessmentCache.get/put(state, protocol, split_namespace)`：建议本轮 SQLite WAL 由单写入者或每 worker 独立分片后合并，进程内 LRU 作为热缓存；根据 profiling 可选择等价文件后端。key = SHA256(canonical public state + n + ruleset hash + certifier version + mode + epsilon + budgets + deterministic solver settings + protocol version)。不包含 task ID、不按 float 近似合并；不同 split 物理分库。proof 采用可验证序列化/内容寻址，不接受未经核验 pickle。对 PASS 重放 verifier；UNRESOLVED 缓存仅用于完全相同确定性预算，不用作 PASS。时钟超时、worker crash 不缓存成数学结论。缓存命中与实时计算返回相同 assessment（含特征语义），并分别记录 timing 和 hit。旧 cache 只读，经版本/证书验证方可导入。

## 7. TaskBank、Benchmark 与访问控制

```python
class ResourceRegistry:
    def resolve_readonly(self, resource_id: str): ...
    def resolve_output(self, relative_path: str): ...

class BenchmarkAdapter(Protocol):
    def spec(self): ...                         # n, protocol, allowed splits, source hashes
    def build_or_load(self, split, *, manifest, seed): ...

class BankAccess:
    def open_train(self, bank_id): ...
    def open_validation(self, bank_id): ...
    def open_frozen_eval(self, freeze_id, split): ...
```

原 bank schema v1 使用 `manifest.json`、`tasks.jsonl`、canonical ASCII JSON、精确 prior、SHA256。先恢复旧完整 ID 与内容；重建须保留任务顺序、task_id、family/profile、law、prior、generator 版本和种子，核对原 ID/hash。不得以类似分布新建 bank 冒充旧 bank。新 writer 输出 `artifacts/datasets/<id>/`，内容已存在必须逐字节一致，否则冲突报错。原 ZIP 只有 datasets 目录无文件；RG00 必须真实恢复 train/validation，缺失则 BLOCKED。测试库恢复为 R05 硬依赖。

| Benchmark / split | 入口及用途 |
|---|---|
| general5 train 1536 / val 384 | 旧冻结 ID（实施书 §3.1）；训练与 checkpoint 选型 |
| test-id 384 / conditional 384 / ood 256 | 冻结模型后只读独立 evaluator |
| external-test 20 | 恢复旧 G05 冻结经验任务；不新训练外部分类器 |
| R3、Hidden Triple5 | 旧 RL correctness/预训练资源；不跑额外 DP 策略 |
| b3_hidden_7 / b3_biased_7 / b3_shift_7 | RG05 后读取 PairBench frozen fixtures 与实际 prior |
| b4_redundancy_7 / b34_mixed_7 | RG05 后按证明域核验 |
| b8_mixed_7 | 条件性一般七模型；无数学后端不运行 |

角色隔离：训练进程只接收 train bank capability；验证服务仅输出 aggregate/逐任务验证成本供选型（不向 replay 提供经验）；冻结 evaluator 独立进程加载 test/external。训练不持有测试库路径、派生缓存、完整矩或标签。manifest/hash 审计与语义内容读取分开。进程隔离是防止误用的工程边界，不声称是对恶意同权限本地代码的安全沙箱。split 去重按原规则，并检查分类器置换等价类；若旧冻结库存在冲突，记录并阻塞对应泛化结论，不静默改旧库。结构有限全集与独立泛化区分。外部经验 law 的保证只针对经验分布。

## 8. GPU 数据管线：CPU 生产与 GPU 消费解耦

```text
TrainBank -> stratified scheduler -> bounded task queue
                                  -> CPU oracle/certificate workers (spawn)
                                  <- batched action requests (public observations)
Public observation batch -> actor (GPU batch OR CPU replica, profile 决定)
Completed certified episode -> validation -> columnar online replay
TrainBank -> offline builder -> immutable train shards -> offline replay
Online + offline strata -> batch gather -> pinned buffer / optional GPU resident
                          -> asynchronous H2D -> single GPU learner
                          -> policy snapshots / validation / checkpoint
```

### 8.1 进程职责及消息

- `Coordinator` 独占任务调度、run manifest、accepted transition 计数和预算；负责启动/回收 worker，最多有限在途任务，按序提交或记录真实顺序。
- CPU worker 持有各自 oracle、CPU solver 和局部 cache；Windows `spawn`，入口 main guard，BLAS/OMP 各1线程。worker 不能创建 CUDA context、不能写 checkpoint、不能取 validation/test。异常以结构化消息送主进程，不能静默丢慢样本。
- `ActorRequest(episode_id, step, public_obs, policy_version, rng_token)`、`ActorReply(episode_id, step, action, version)`；每个 episode 同一时刻只允许一个在途 action。主 actor 按 n 聚合请求（R05 前仅 n5），到 batch 或短等待上限后执行；记录实际 batch 分布。若 CPU actor replica 实测更快则采用 CPU，按冻结间隔同步权重；行为版本和 lag 明记。
- `EpisodeEnvelope(episode_id, task_id, ordered_transitions, terminal_status, evidence_refs, timings)`；只在完整正常认证后批量提交至 replay。对故障轨迹保留 attempted cost 和诊断，但不写成正常经验。
- `Learner` 独占 GPU、online/target/optimizer；数据队列有界（初始候选2–4个 batch buffer），空队列可执行预定 offline updates，不能凭空增加预算；背压暂停生产，禁止丢弃样本或重复计数。关闭时 drain 或登记取消的任务，checkpoint 只在明确一致边界。

### 8.2 性能路径

Replay 按字段预分配连续 arrays，批量 gather 一次；node/edge/global/action/next/mask/terminal 与精确审计数据分离。CPU 预取填充 pinned buffer；CUDA non_blocking H2D，必要时 copy stream+event，确保 buffer 生命周期直到传输完成。GPU 驻留只缓存允许的训练 tensor，按显存预算和实测选择，不默认占满显存。固定 n 的 edge index 与 incidence 缓存至 device。batch 内执行 online forward、target forward、gather、Huber loss、backward、clip、optimizer；终止 rows 不进入 masked argmax。日志固定间隔取 `.item()`，不逐样本同步。保持非有限梯度/损失检测；异常 update 不计正常步，保存诊断。

FP32 为基线，AMP/BF16、TF32、compile 仅在单独通过掩码、数值和恢复测试后启用；证书始终 CPU 有理数路径。CPU workers 1/2/4/8、batch128/256/512/1024、UTD1/2/4 按实施书 R01 pilot 选型（不是全笛卡尔大搜索）。先固定数据和模型测试 learner，再固定轨迹测端到端；比较 CPU reference、未优化 GPU、优化 GPU。记录 CUDA event 与 wall time，GPU busy/SM、samples/s、updates/s、accepted transitions/s、完整 episode/s、H2D、queue idle、认证 P50/P95、cache hit、VRAM峰值。目标 learner≥1.5×、端到端≥20%，未达实测目标记录 NOT_MET；不能仅凭利用率或更大 batch 判性能改善。

## 9. 经验生成、Replay 与训练调度

### 9.1 无放回覆盖

`TaskScheduler.next_epoch(seed, bank)` 按 family/profile 分层且层内 shuffle，完整访问1536个训练任务；保留原 prior 与实际 proposal，若重采样则显式记录或加权修正。`state_dict` 保存 epoch、排列、游标、RNG；失败/zero-cost/成功分别计数。coverage 指实际访问的唯一 task ID，不是抽样次数。停止在 episode 边界，预算保留 attempted/accepted/updates 三套计数；重复与零成本不得死循环。

### 9.2 OfflineDataset

```python
class TransitionSource(Protocol):
    def build_train_shards(self, bank_id, *, seed, protocol, budget): ...

class ReplayBatcher(Protocol):
    def sample(self, *, n, batch_size, rng, strata): ...
```

仅从 train law 生成真实单步转移。每个非终止父历史需由正常 reset/step 前缀或可复验证明达到；已 PASS 前缀后的子集不是正常 episode 状态。尤其 A5-C 预算相关，不能假定子集 PASS 数值单调。保存 reachability path/ref；每条数据记录 schema、protocol、bank ID、parent key、action、successor key、raw reward、terminal、proof/trajectory refs。离线分片采用 `.npz` 或等价列式数组 + JSONL audit + manifest；`allow_pickle=False`，hash 验证，原子发布，worker failure 不提交半片。`task_id` 只在 audit index。pilot 64任务×32分层 mask，200条独立重放；后续128→256→512等按实施书预算。n5 全量1536×1024不默认计算；n7 每任务2^21禁止全表枚举。

### 9.3 Replay 采样

在线 ring 与不可变 offline shard 独立维护，样本记录 source、深度、terminal、schema、protocol、n、轨迹 id、生成 policy version。默认 offline:online=1:1；四个互斥桶 terminal 优先归类，其余按父状态归一化深度 `[0,1/3),[1/3,2/3),[2/3,1)` 分 early/middle/late；初始25/35/25/15%，空桶按非空桶比例重分配，记录真实比例和取整规则。训练前固定 schema/protocol/n，不混用 A5-C 与 A5-E。batch size、UTD 按 R01；报告 unique state/action、重复率、分桶覆盖。PER 仅可选独立 RL 实验。混合 n 后按 n 分桶，不直接 np.stack 不同形状。

完整证书标签 `h_a(Q)` 仅从可靠完整 DAG 得到；精确协议可用最短可认证超集递推，保守协议须按实际可达路径和自动停止计算最短完成成本，不能假设单调。`certificate_cost` 含当前动作的乐观剩余成本；标签存 mask/source/protocol，不完整为 unknown 或有证据界，不填假精确值。标签仅供辅助 loss，不进入 policy 输入或部署查表。无需实现近邻/DP 策略。

## 10. Learning：网络、目标、奖励与版本

### 10.1 网络接口

```python
class GraphQNetwork(nn.Module):
    def forward(self, node, edge, global_features, edge_index, triangle=None): ...
    # output [B,m], optional auxiliary output [B,m]

class RLTrainer:
    def update(self, batch): ...
    def save(self, run_id): ...
```

R02 原网络复刻：node/edge encoder，2层共享 MessageLayer（对两端定向消息、mean incoming、残差），global context=mean node+global，边评分采用 `[left+right, abs(left-right), edge_emb, graph_context]` →128→1。宽度32以旧正式配置为准。新 obs schema 可扩维，layer3/width64/LayerNorm 作为独立容量候选，不同时与状态改动混杂。MLP 对照接收相同公开特征、同数据与预算；n 固定，不能作为迁移主网络。三元组 encoder 按共享 incidence 聚合到 edge embedding；只有 RL score 决策。`forward` 接受显式 n 对应 edge_index，模型参数不依赖节点个数；测试节点置换后分数按边置换，argmax tie 单独报告。

### 10.2 Bellman 与辅助 loss

令 Q_net 表示动作价值（不同于已查集合 Q）。默认 gamma=1，one-step target：终止时 y=r；否则 `y=r+target(s',argmax_legal online(s'))`。非法 action mask 不参加 argmax；终止全 false mask 不求 argmax；target no_grad，Huber loss、AdamW lr=3e-4、grad clip10、target sync每500真实更新。epsilon-greedy 只选合法动作；调度按实际 accepted 交互计数，offline-only 的更新和探索调度独立记录。

n-step 训练样本独立于 raw Transition：`TrainingSample(obs,action,return_sum,bootstrap_obs,bootstrap_allowed,steps,trajectory_ref,aux_target,aux_mask)`。3步来自同一真实轨迹，遇 PASS 截断并关 bootstrap；不得拼接独立单步 shard。off-policy 多步偏差须注明或按实施书在非贪心动作处截断；一步和三步预算匹配。奖励 shaping 使用 `Phi=-alpha*(U_upper-L)`，终止Phi=0，raw r=-1 不变；缺界用安全1且标注；相同初态完整轨迹验证 `sum(shaped)=-T-Phi(initial)`。截断不是终止，原始成本始终单独计算。辅助头以完整可信标签训练 Huber，初始 beta=0.1，masked mean（无标签时 aux loss=0）；推理只用 RL head。不同 cost normalization/reward schema 不共用 target/checkpoint。

### 10.3 RL 实验与选择

严格使用实施书 A0–A8（coverage、hybrid、认证特征、3-step、triangle、shaping、aux、MLP/容量），逐项相对获选方案改变；pilot seeds11/22，正式11/22/33/44/55，预算与 wall cap 由实施书控制。checkpoint 用384完整验证选择；监控96子集不能替代；同成本优先较早 checkpoint，再较小网络/较短时间。训练、验证、独立测试、GPU profiling 计数分离，不因性能 profile 而更换数学协议。无收益记 NO_IMPROVEMENT，不强行组合所有候选。

## 11. n7 扩展契约（RG05 硬解锁）

### 11.1 接入方式

不在五模型阶段实现七模型分支。RG05=PASS 后由 `adapters/pairbench.py` 从冻结的 `task_extention/source/rl_benchmark_suite` 读取 Benchmark、CATALOG、fixture、law、prior、容差及 proof profile，校验 source bank、转换后的公开编号及 MSB 状态序列。使用冻结 benchmark ID 和版本，不能因名字匹配而认定证明域成立。

`PairBenchAdapter.build_or_load(split, manifest, seed)` 返回新的不可变 bank handle；原 fixture 不修改。均匀 `b3_hidden_7` 共35个位置的理论平均8、最坏13直接引用原 `DP_OUTPUT.txt` 和报告证明；不重新运行 DP、固定顺序或其他策略。`b3_biased_7`、`b3_shift_7` 的真实权重按 manifest 校验；同支持集改权重属于 prior shift，不宣称新结构泛化。`b4_redundancy_7`、`b34_mixed_7` 分别检查实际 law 与适用 proof。对 `b8_mixed_7` 无通用数学后端时仅记录阻塞。

### 11.2 StructuralBackend

`assess(state, protocol)` 只接收公开 p 和已测 q；验证 p=3/4 的适用域、epsilon、公开回答模式和 proof profile。存在已实测共同错误为零的完整三角形时，输出该三元组权重各1/3、L=1，验证返回规则；否则可返回最强单模型 L=pmax，而 `exact_value` 缺失，除非有单独数学证明。调用原 `check(p,observed,lower,epsilon,profile)` 与 `verify(result,p,observed,lower,epsilon,profile)`；结构证明中的 compatible triple 必须由公开观测构造，不允许 oracle 传真实 T。隐藏三元组在 epsilon<1/8 的适用域内缺少任何内部边不允许 PASS。冗余证明按公开连通分量及返回权重下界核验。原 `StructuralResult` 域外可能无 u_upper，适配器需保留缺失并输出 UNRESOLVED；不能硬填成功。

n7 结构任务不要求全规则枚举。完整测量并不自动授权 PASS：若不在结构证明域且没有全规则或有效受限后端，标记 UNSUPPORTED/TRUNCATED。对结构 proof 必须独立验证实际返回 W 的 L；PairBench `verify` 不能替代 W 的可行性和准确率下界验证。

### 11.3 跨规模张量与参数

| 规模 | joint states | edge actions m | triples | node/edge/triangle batch |
|---|---:|---:|---:|---|
| 5 | 32 | 10 | 10 | B×5×d_n / B×10×d_e / B×10×6 |
| 7 | 128 | 21 | 35 | B×7×d_n / B×21×d_e / B×35×6 |

共享参数、不共享固定节点编号 embedding；edge_index 为非持久化 buffer 或显式输入，不迁移 n5 index 到 n7。按 n 分桶批次共享 learner，不对不同大小图直接 stack。迁移时 schema、hidden、layers、heads 和参数名/shape 逐项验证；仅迁移兼容网络参数，重建 target/optimizer/replay/scheduler/RNG/计数。不同 schema 使用预注册映射或重新训练兼容 n5 pretrain；不能把部分加载视为完整 zero-shot。zero-shot 模型冻结，不用 n7 测试调整参数。先 n7 direct 与 fine-tune 同预算，再按计划 mixed-size；混合规模先保持单位成本，若采用 `r/m` 缩放则为独立 reward schema、明确任务权重，真实评价仍用查询次数。

七模型 n7 结构任务的训练和评价若覆盖同一35个场景，明确为 finite-prior development，不宣称独立泛化；使用真实 prior 权重、全部位置成本、seed 与最优均值8的差距。n7 样本只用可达轨迹/采样状态，不枚举2^21个子集。n5 全表辅助标签不得迁移为 n7 标签；缺失则关闭辅助损失。

### 11.4 条件性一般七模型

Full7 需全规则 A(Q) 与可靠 U 认证，原128列/29等式固定规则 LP 支持不能代替全局权重最优。Restricted7 若获准，冻结七单模型、三元组等权、五模型子集81规则、七模型等权的候选族，按128位 payoff 去重；同一族定义 V_W 和 U_W，证明上下界与满查条件；使用独立协议/cache/model/evaluation。未通过数学门禁不得开始相应 RL，不能以结构或受限结论代替 Full7。预算与条件按 R08。

## 12. 配置、Checkpoint 和实验身份

### 12.1 配置层

`configuration.py` 解析 JSON、拒绝未知字段与跨协议混用，默认值展开后生成 immutable resolved config。配置至少包含：

```json
{
  "protocol_id": "RL2-20261130",
  "experiment_protocol": "A5-C",
  "n": 5,
  "feature_schema": "public-node1-edge4-global4-msb-lexicographic-v1",
  "reward_schema": "unit-cost-v1",
  "certification": {"mode": "conservative", "epsilon": "1/100", "node_budget": 16, "witness_budget": 4},
  "bank": {"train_id": "<frozen-train-id>", "validation_id": "<frozen-validation-id>"},
  "model": {"kind": "graph", "hidden": 32, "layers": 2},
  "replay": {"kind": "columnar", "capacity": 200000, "offline_ratio": 0},
  "training": {"device": "cuda", "lr": 0.0003, "gamma": 1, "target_sync": 500, "interaction_cap": 30000, "update_cap": 30000},
  "performance_profile_id": "<RG01-selected-profile>"
}
```

示例仅说明字段组织，真实超参数按 `IMPLEMENTATION_PLAN.md` 和 pilot 冻结（batch、UTD、capacity、时间上限等须展开）。不允许含占位符的配置正式启动。测试 ID 只存在 freeze/evaluation manifest，不进入 train config。`--resume` 与 `--transfer` 互斥。

### 12.2 Run 目录

```text
artifacts/runs/n5/A5-C/<run_id>/
  provenance.json           # protocol、seed、source/config/schema/bank hash
  resolved_config.json
  events.jsonl              # 调度、失败、恢复、版本、时间戳
  episodes.jsonl            # 成本、真实路径、状态、proof refs
  updates.csv               # gradient step、raw/aux loss、LR、timings
  validation.jsonl          # 完整或监控子集标识
  performance.jsonl
  last.pt                   # training checkpoint
  best.pt                   # selected training checkpoint
  inference.pt              # frozen inference weights
  summary.json
```

run_id 唯一，已完成 run 不覆盖。记录旧 tree hash、新源码 hash、protocol/feature/reward schema、certifier 版本、bank ID、实际设备/torch/CUDA/driver、父模型哈希、seed、训练及梯度预算、起止时钟、失败分母。每个大型产物登记 SHA256；写入临时文件后同文件系统原子 replace；日志追加并带序号，恢复时保留和检查完整前缀。相同路径不得并发写。

### 12.3 Checkpoint 合同

`kind=inference`：schema version、网络构造参数、weights、obs/reward schema、训练规模及兼容规模声明、edge convention、provenance、validation summary。使用 `weights_only=True`、严格 state_dict 检查与来源 hash。

`kind=training`：上述信息加 online/target/optimizer、AMP scaler（若使用）、Replay ring cursor/arrays 或 immutable shard refs、采样器状态、episode 调度游标、RNG（Python/NumPy/Torch CPU/CUDA、worker token）、accepted/attempted/gradient/epoch 计数、探索调度、next validation、best、cache 版本、日志提交位置。可信本轮训练态恢复才可加载需要的非权重对象，禁止任意外部 pickle。保存前排空/明示取消在途 actor 请求、等待 GPU stream 完成，避免重复计数或部分 update。新 run 恢复只允许完全相同 config/schema/protocol/数据与代码版本；设备变化另行记录并核验，不能宣称 bitwise 相同。迁移创建新 run，权重映射报告和 parent hash 必需。至少测试同环境恢复后下一次采样、target、更新和 greedy 动作在已声明容差内一致；并发非确定性单独记录，不伪造严格复现。

## 13. 评估、冻结与产物管理

`FreezeManager` 在测试开启前生成 `freeze_n5.json`（在 `artifacts/evaluation/<freeze_id>/`，docs 中索引），包括旧五个和新五个推理模型 hash、固定模型选择规则、所有评估 bank ID、A5-C 认证参数、统计计划和评价代码 hash。`RLEvaluator.run_frozen(freeze_id, split)` 只加载 manifest 中的 RL 模型和指定 bank；验证 hash、gate、模型/schema 及协议。固定 greedy、预定 tie-breaking、各 task prior；每个 episode 保留真实查询序列和终止证书；验证所有 PASS，必要时独立评估器计算真 full value 以检查报告下界，不向策略提供。A5-E 对比另建 freeze，不能和 A5-C 混算。训练与测试进程、cache、日志完全分区。

```text
artifacts/evaluation/<freeze_id>/
  freeze_n5.json (或 freeze_n7.json)
  splits/<split>/episodes.jsonl
  splits/<split>/per_task.csv
  splits/<split>/summary.json
  statistics.json
  proofs/index.json
  verification.json
  summary.json
```

n5 主要独立比较 1044 tasks × 两组 × 五模型 = 10440 episodes（20 external tasks 已包含在1044中）。以同一任务先平均五 seed，旧成本减新成本，然后按冻结 prior 汇总。ID/conditional/OOD 按 profile 聚类配对 bootstrap 2000次，条件于已训练模型，seed variation 另报；主要效果为 test-id。外部两数据源分别报告，有限经验分布结论；不当成独立总体随机样本。全量认证完成且无错误才报告正式均值和优势，异常必须保留实际分母；zero-query 计入成功与成本0。记录全查率、P50/P95、最大成本、认证成功率、UNRESOLVED、训练/推理时间、family-wise cost、coverage、学习曲线。若已有完整可信 h 标签才报告 excess query；不额外运行非 RL 策略或全任务规划。比较相同认证协议、数据、预算与版本；只在独立 test 得到真实证据时宣称改善。n7 记录 direct/transfer/mixed 各场景成本、理论参考、样本效率及 prior shift；不把结构任务结果泛化为 Full7。

## 14. CLI、门禁与资源治理

CLI 由新包实现，以下为契约，非当前已存在命令。仓库根目录使用新 venv 安装 `rl_stage2`（不安装到旧环境）：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$Py='task_RL/.cache/venv-cuda/Scripts/python.exe'
& $Py -B -m rl_stage2.cli audit --plan task_RL/IMPLEMENTATION_PLAN.md
& $Py -B -m rl_stage2.cli profile-gpu --config task_RL/configs/performance/profile.json
& $Py -B -m rl_stage2.cli train --config task_RL/configs/n5/coverage.json --seed 11
& $Py -B -m rl_stage2.cli build-offline --config task_RL/configs/n5/hybrid.json
& $Py -B -m rl_stage2.cli freeze --stage n5
& $Py -B -m rl_stage2.cli evaluate --freeze-id <n5-freeze-id> --split test-id
# Only after verified RG05=PASS:
& $Py -B -m rl_stage2.cli train --config task_RL/configs/n7/hidden_direct.json --seed 11
```

所有 CLI 子命令先做 ResourceRegistry 路径检查、gate 依赖、配置 hash、bank split 和 schema 检查；路径 resolve 后必须在 `task_RL` 内才可写，拒绝 symlink/junction 逃逸；temp、pycache、torch cache、wheel、SQLite WAL 均指向新根。读取旧资源仅限清单授权路径。`train` 不接收 test 或未批准策略；`evaluate` 不调用训练器或优化器；n7 命令必须从真实 `RG05.json` 及其证据验证放行，不能通过 flag 跳过。旧 G08/G09 不修改也不依赖它们的额外 baseline 完成。

门禁记录 `docs/gates/RGxx.json` 包含 gate_id/protocol_id/dependencies/status/scope/input_hashes/checks/attempts/outputs/blockers/next_action。每条 check 保留命令、退出码、预期、实际、日志、hash、时间。PASS 仅由实际证据签发，不以文件存在代替；研究结果 IMPROVED/NO_IMPROVEMENT/INCONCLUSIVE 与 gate 正确性分开。详见任务书各阶段预算和验收条件，不在本架构降低门槛。

## 15. 测试与阶段交付映射

| Test group | 必需断言 | Gate |
|---|---|---|
| `test_resources`, `test_bank` | 新根安全写入、旧 hash 不变、ID/prior/row hash、split denial、旧 inference schema | RG00 |
| `test_state`, `test_observation` | 精确编号、MSB、重复边、退化 r=0、缺界、mask、置换 | RG01/RG04 |
| `test_gpu`, `test_targets`, `test_resume` | CPU/GPU target、终止全假、有限梯度、恢复、批量一致性、实测吞吐 | RG01 |
| `test_certificate`, `test_env` | A5-C 旧行为回归、PASS verifier、UNRESOLVED、非法动作、零查询、满查、故障 | RG01/RG02 |
| `test_scheduler`, `test_rollout` | 1536任务完整覆盖、任务计数、worker failure、队列背压、无丢失/重复、旧 RL 重放 | RG02 |
| `test_offline`, `test_replay` | 200条独立重放、reachability、train-only、互斥 strata、空桶、恢复 | RG03 |
| `test_features`, `test_multistep`, `test_shaping`, `test_aux` | 特征仅公开、轨迹不拼接、势函数望远镜求和、无标签 mask、置换等变 | RG04 |
| `test_freeze`, `test_evaluator` | 模型 hash、完整分母、配对/聚类统计、测试隔离、所有 PASS 复验 | RG05 |
| `test_pairbench7`, `test_structural7` | 35场景、实际 prior、边序、缺一内部边不 PASS、证明 replay、21动作 | RG06 后 |
| `test_transfer`, `test_mixed_batch` | 同构迁移、无非法 shape、target/optimizer 重置、scale/schema 匹配 | RG07/RG08 |
| `test_final_audit` | 所有必要 RG 证据、旧树不变、冻结重放、无非RL对照新增、先5后7时间序 | RG09 |

精确数学 correctness fixture 可使用报告中的三模型公式、Hidden Triple 证明、五模型满查反例；确定性测试轨迹仅用于证书和环境正确性，不统计其作为新非 RL policy 的成本。A5-E 额外验证仿射面全集完整、独立 LP 与末边端点，证书不全即 BLOCKED；Restricted7/Full7 另设子门禁。测试只能使用对应开发 fixture，不使用独立 test 进行调参。

| 阶段 | 最小代码/产物交付 |
|---|---|
| R00 | adapters/resources、legacy_bank、旧推理加载、source_manifest、独立环境与原库恢复 |
| R01 | core、env 基础、batching/profiling、GPU 正确性测试与实测选型 |
| R02 | scheduler、rollout、columnar replay、trainer、覆盖与旧/新 RL 匹配预算结果 |
| R03 | offline/shards、hybrid sampler、200条重放、训练结果；可选认证/标签支线 |
| R04 | versioned features、targets、shaping、triangle、MLP、条件性 aux；选型报告 |
| R05 | freeze/evaluator/statistics、五模型正式五种子及独立评估、RG05 |
| R06 | 新 n7 index、PairBench adapter、StructuralBackend 及环境/模型测试 |
| R07 | n7 direct/zero-shot/fine-tune 及迁移效率 |
| R08 | 混合规模、prior shift；独立条件性 General7 可行性 |
| R09 | 最终报告、GPU profile、全门禁、资源 hash、复现或 BLOCKED_REPORT |

## 16. 关键风险与未决事项

1. 上传 ZIP 缺少旧冻结 bank 实体，需实际恢复或原配方重建并核对 ID。不能以重新生成的近似任务冒充旧测试库。
2. 第三版报告的凸包认证代码和完整任务表未在当前上传包定位；A5-C 为主线，精确支线保持独立，不以报告叙述冒充已实现 API。
3. GPU 小网络未必比 CPU 快，认证吞吐可能主导总耗时。按实际 profile 选择 CPU actor/GPU actor、batch、workers、UTD；性能目标是待验证研究指标。
4. 保守认证可能受预算影响而非单调，离线可达性、h 标签和缓存必须严格按具体协议处理。
5. 一般 n7 的全规则求解和认证仍待支持。结构 n7 是可独立实施的入口，不能把其结果称为 Full7。
6. 新 feature schema、进程队列协议、缓存后端、文件名和 checkpoint 格式属于架构决策，需要本地 Agent 在对应阶段实现并验收。本文不声明已经编写新业务代码或完成训练。

本文件与 `IMPLEMENTATION_PLAN.md` 合用：任务书决定实施顺序、实验范围、预算及 PASS 条件，架构决定模块边界、数据契约及接口。如发现真实源码版本差异或工程约束冲突，记录 `docs/decisions.md` 和协议版本，不静默修改原任务定义或资源。
