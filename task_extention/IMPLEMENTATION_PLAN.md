# task_extention：RL V1 本地 Agent 实施任务书

版本：1.0（待实施）  
适用仓库：`Ensemble-voting-under-dependence`  
实施根目录：仓库根 `task_extention/`（沿用指定拼写）  
执行者：能够读取本地仓库、运行命令、执行测试和访问经许可的公开资源的开发 Agent。  
本文件是实施指令与验收契约；`ARCHITECTURE.md` 是接口规范，`RL_query_design_v1.md` 是研究设计。本文件不表示代码、测试或训练已经完成。

## 0. Mission 与执行简表

**Goal：** 在不修改原 B2 研究成果的前提下，实现一个可复现、可认证、可接入外部 Benchmark 的自适应成对查询 RL 系统，完成数学服务、任务与环境、基线、Double DQN、内外部基准评测和结果归档。最终交付真实运行证据，评价学习策略能否减少认证成本；不以必须优于基线作为实施成功的前提。

| 阶段 | 实施内容 | 门禁（必须形成书面证据） | 依赖 |
|---|---|---|---|
| M0 | 资源定位、源码审计、运行环境、外部基准调查 | G0：输入/版本/写入边界冻结 | 无 |
| M1 | Core、Legacy Adapter、Moment LP、A(Q) | G1：精确数学回归与可复验证书 | G0 |
| M2 | 认证器、精确端点、析取搜索及安全保守模式 | G2：零错误 PASS、至少 200 个交叉核验状态 | G1 |
| M3 | 数据生成、TaskBank、Oracle、环境及 registry | G3：256 pilot 合法、无泄漏、交互契约通过 | G1；环境验收依赖 G2 |
| M4 | 内部 Benchmark、基线、有限先验 DP、统一 Runner | G4：复现理论最优成本，统一协议比较 | G2/G3 |
| M5 | 外部 Benchmark 获取、转换、注册及冻结 | G5：真实数据来源可追溯、合法经验矩、隔离评估 | G3/G4；资源调查可与 M1 并行 |
| M6 | 图网络、MLP、Replay、Masked Double DQN | G6：张量/target/恢复/训练 smoke 及小基准学习 | G3/G4 |
| M7 | 认证吞吐 pilot、任务质量检查、训练协议冻结 | G7：选定 exact 或独立 conservative 协议及可执行预算 | G4/G5/G6 |
| M8 | 正式训练、验证集选型与锁定模型 | G8：真实训练日志、五 seed 结果或明确缩减范围 | G7 |
| M9 | 内部主测试、外部测试、统计与消融 | G9：配对公平评测、证书及失败全量报告 | G8/G5 |
| M10 | 全量回归、独立复现、交付与研究报告 | G10：交付物完整、原文件无修改、结论可追溯 | G9 |

M0 之后按依赖图推进，不必把无依赖的工作串行化。任何门禁的必需项失败时阻断其下游；仍可推进不依赖该门禁的分支。G2/G3/G4/G7–G10 分别记录 exact 与 conservative 子门禁；保守分支仅能依赖已经通过的安全性、对应环境和基准子门禁，不因 exact 分支阻塞而自动视为通过。原始 exact 分支的主门禁保持 BLOCKED，保守分支的结果独立交付。优先完成 E0–E2 核心实验；E3–E5 扩展实验和外部真实数据评测的覆盖范围必须独立说明。外部基准接入和至少一个真实外部数据源的实际评测属于本任务书新增的交付要求，不以 synthetic fixture 代替。

## 1. 冻结题面及研究协议

$n$ 个固定二分类器在同一样本上的正确性指标为 $f_i\in\{0,1\}$，$p_i=P(f_i=1)$。权重 $W$ 非负且归一化；$S=\sum_iw_if_i$，$A=P(S>1/2)$，平票计错。$E$ 为所有无序模型对，$Q\subseteq E$ 为已查询对，$q_{ij}=P(f_i=1,f_j=1)$，$d_{ij}=1-p_i-p_j+q_{ij}$。

令 $\mathcal P_Q$ 为与当前 $p,Q,q_Q$ 相容的全部联合分布：

$$A_m(W;Q)=\min_{\mathcal D\in\mathcal P_Q}P_{\mathcal D}(S>1/2),\qquad V(Q)=\max_W A_m(W;Q).$$

A0 对应 $Q=\varnothing$，$V(\varnothing)=\max_i p_i$。A(Q) 求最优鲁棒权重。R 从 A0 起逐边查询，最小化期望累计查询成本。设 $U(Q)$ 为全部可行完整二阶矩补全上的最大 $V(E)$，$\Gamma(Q)=U(Q)-V(Q)$。精确模式下在 $\Gamma(Q)\le\epsilon$ 时停止；实际返回权重须有可靠下界 $L\le A_m(W;Q)$，认证条件为 $U(Q)\le L+\epsilon$。

$$\min_\pi\mathbb E\left[\sum_{t=0}^{T-1}G(Q_t,i_t,j_t)\right].$$

V1 固定：一般任务 $n=5$、单位成本 $G=1$、主容差 $\epsilon=1/100$、精确总体矩、完整 81 条 tie-free 规则、无 STOP 动作、自动认证停止、每次真实查询奖励 -1、折扣 1、masked Double DQN。R3 使用 4 条规则；报告的 R3 table1 为 $\epsilon=0$；Hidden Triple 使用 $0\le\epsilon<1/8$。程序索引 0-based，报告索引 1-based，边按字典序，状态 MSB-first。

以下是不可变的研究边界：

- 采样先验用于策略规划，不用于缩小认证的全部可行联合分布；任何 episode 的真实完整矩、家族、隐藏三元组、真实 $V(E)$ 均不能进入普通策略输入、奖励或停止器。
- 完整二阶信息的最优鲁棒保证与已知真实联合分布的最优准确率不同。历史固定 horizon 宽度/增益实验不是认证 R 成本实验。
- 精确 R 与 conservative-R 分开配置、缓存、报告；保守模式的额外查询不能宣称是精确最优策略成本。`UNRESOLVED` 不等于数学 `CONTINUE`。
- V1 不扩展到任意规模精确权重枚举、噪声矩、联合训练分类器、不同动作空间。外部数据适配必须维持本题面。任何改变研究目标的建议只能作为独立 proposal，不能静默实施。

## 2. 文件资源、文档优先级与写入规范

### 2.1 输入资源清单

先在本地仓库定位下列资源；若用户随任务提供的是 ZIP，解压至本地工作区并以解压后的实际仓库根为准。不要假设聊天环境中的 `/mnt/data/` 路径在本地存在。

| 输入 | 推荐本地位置/定位方式 | 用途 |
|---|---|---|
| `ARCHITECTURE.md` | `task_extention/ARCHITECTURE.md` | 工程接口、模块边界、CLI、数据契约 |
| `RL_query_design_v1.md` | `task_extention/docs/RL_query_design_v1.md` | §4 认证；§5 任务分布；§6–8 状态/奖励/训练；§9 评价；§10 验收 |
| `RL_query_research_progress.md` | `task_extention/docs/RL_query_research_progress.md` | 题面、理论成果与已有推进 |
| `report_09_taskB-project2_zh(1).pdf` | 用户提供位置，或原样副本 `task_extention/docs/sources/` | §4–5：规则、star、单边不足性、宽度目标反转 |
| `report_09_taskB-project2_zh(2).pdf` | 同上 | §4、附录 A/B：停止条件、最优策略与复杂度 |
| 原仓库源码与结果 | `task_b2/`、`references/`、`submission/`、`output/` | 只读依赖、回归 fixture 与文献依据 |
| `Ensemble-voting-under-dependence.zip` | 可选原始输入档案 | 校验来源；已有本地仓库时无需反复解压 |
| 本任务书 | `task_extention/IMPLEMENTATION_PLAN.md` | 进度、门禁、外部基准与交付契约 |

本任务书编制时所见输入 SHA-256（用于识别版本，不要求本地所有后续合法版本与其一致）：

```text
ARCHITECTURE.md                 713929ab180d77681410435a3d9af157fb54e02ae75f9e8f2d8833f1908ef39e
RL_query_design_v1.md            e64f9624dd5a2f1acf9170a86a0282cfb9d15351c21e7f719d8c2caf7b5654c2
RL_query_research_progress.md    9ea04bc46a4e6a7a0972994bc8443bd500737f4c55d76d8d0e490018078fab02
report_09_taskB-project2_zh(1)   de672db5cabc8db1c6229509b6470daac0d74e4256ede3869da5dbdfc6a9cbca
report_09_taskB-project2_zh(2)   1e072d1319bc928a4329e86072a3f0a1aaaca57e7764ac7e33679210536bd99f
Ensemble-voting-under-dependence.zip 526311c3fde0d879bfb731aad889fd2b8a284cd78a889f8477a37b71ff763590
```

读取实际版本并写 `docs/source_manifest.json`：路径、SHA-256、来源、是否存在、版本差异、实际使用章节/函数。若资源缺失，先搜索工作区，不伪造内容。缺少核心设计、源码或必需数学依据导致无法确定契约时标 G0 BLOCKED；仅非关键文献缺失可在限制中记录后继续。

优先级：用户题面与指定根目录 > 可验证数学结论 > V1 研究协议 > ARCHITECTURE 工程契约 > 本任务书的执行细节。发现冲突须记录 `docs/decisions.md`（原文、问题、影响、最小修复、验证、状态）；正确性修复可以实施并同步规范，改变目标、认证语义或正式数据协议需要明确记录并重新门禁，不可自行把旧目标替换为容易训练的目标。

### 2.2 只读与写入边界

`task_extention/` 之外的原源码、报告、notebook、参考文献、submission 和 results 一律只读；不得重跑会写旧目录的 main，不得重置用户改动、覆盖旧结果或提交未经授权的 Git 操作。G0 保存扩展外文件的内容清单和 Git status（如有 Git）；G10 重比对。原有未提交变更视为用户输入。源文件 hash 与当前 Git revision 同时记录。

所有新增项目文件与运行产物均放在 `task_extention/`。将 `.venv`、pip/第三方数据缓存、pytest 临时目录、下载与编译中间文件定向到本目录；`PYTHONDONTWRITEBYTECODE=1` 或 `PYTHONPYCACHEPREFIX` 指向扩展内，防止导入旧模块生成旧路径 `__pycache__`。不全局安装、不修改系统配置。路径由 CLI 的 root 解析，拒绝 `..`/symlink 逃逸。网络下载只用于许可明确的公开资源或依赖；不上传本地数据、源码、密钥。不得执行从网页抓取的任意代码；外部代码需要审计、许可及固定 commit 后才可复用。

### 2.3 目录补充（与 ARCHITECTURE §4 合并）

沿用原架构目录，新增下列实施与外部资源位置；不另建一套 RL 框架：

```text
task_extention/
  IMPLEMENTATION_PLAN.md
  ARCHITECTURE.md
  README.md
  pyproject.toml
  requirements.lock
  .gitignore
  docs/
    RL_query_design_v1.md
    RL_query_research_progress.md
    sources/                    # 许可允许的原样输入副本，可选
    source_manifest.json
    decisions.md
    external_benchmark_review.md
    progress.md
    gates/G00.json ... G10.json
    final_report.md
  configs/
    base.json ...
    external_openml.json
  rl_query/
    core/ legacy/ solver/ tasks/ env/ policies/ learning/
    benchmarks/
      api.py ...
      external/                 # 扩展目录，统一 benchmark 协议
        registry.py
        sources.py              # 获取、来源校验（显式调用才下载）
        empirical.py            # 正确性矩阵 -> law -> TaskSpec
        openml_binary.py        # 外部数据任务适配
        pair_moment.py          # 可选外部原生矩任务适配
    experiments/ ...
  tests/
    unit/ integration/ regression/ performance/
  artifacts/
    external/<source_id>/<version>/
      source_manifest.json
      raw/                      # 原始公开文件或合法下载缓存
      derived/                  # 留出预测/正确性表及转换 metadata（私有）
    datasets/<dataset_id>/
    caches/<cache_id>/
    runs/<run_id>/
    verification/<gate_id>/
    test_tmp/
  .venv/                        # 不纳入版本控制
```

大文件、模型权重、原始外部数据、solver cache 与临时文件不得默认加入版本控制；提交 manifest、生成脚本、小型可公开 fixture、测试、配置与摘要。禁止把不可再分发的数据复制进提交包；用来源、版本、哈希及获取步骤替代。

## 3. Agent 执行循环与门禁制度

### 3.1 每阶段执行程序

1. 读取上游门禁、架构对应章节、已有代码，写出本阶段的具体改动清单和测试用例；不得直接按目录名猜测函数签名。
2. 实施最小可运行增量；优先补契约测试，再实现；复用原接口，经 Adapter 隔离兼容问题。
3. 执行阶段测试、跨模块集成测试、前序相关回归；保存命令、返回码、实际输出、耗时、环境版本、输入与产物 hashes。
4. 逐条对照门禁表，生成 machine-readable gate record；更新 `docs/progress.md` 和 `docs/decisions.md`。只在证据满足时标 PASS。
5. 门禁失败先分类：数学错误、接口错误、依赖/资源、数据不合规、性能、研究效果。修复并重跑同门禁；超出资源时记录 BLOCKED 或明确 DEFERRED，不伪造结果。研究效果未达到假设不等于实现错误。
6. 按依赖推进下一阶段；恢复运行时先校验冻结配置与代码/数据版本，不无条件重做已验证工作。

### 3.2 门禁状态与审计证据

状态仅 `NOT_STARTED`、`RUNNING`、`PASS`、`FAIL`、`BLOCKED`、`DEFERRED`。DEFERRED 只用于非核心扩展项或经记录的范围缩减；必需的 M0–M10 项未完成时不能宣称全目标完成。单个 gate 可有子项状态；主 gate PASS 必须所有 mandatory 子项 PASS。修复后保留旧失败记录，不覆写日志。任何数学/数据/配置/代码版本改变影响上游证据时标失效并重跑相应门禁。

建议 gate 文件形态（仅 schema 示例，非验收结果）：

```json
{
  "gate_id": "G02", "status": "NOT_STARTED",
  "mandatory": true, "dependencies": ["G01"],
  "attempts": [], "checks": [], "evidence": [],
  "source_hash": null, "config_hash": null, "data_hash": null,
  "blocking_reason": null, "next_action": null
}
```

`attempts` 记录命令、cwd、exit_code、时间戳、日志路径；`checks` 含预期值、实际值、判定、容差与证据。精确值写 Fraction 字符串。`evidence` 记录文件相对路径及 SHA-256。门禁结论不得仅依赖 Agent 自述、截图、测试数或求解器 `success` flag；数学证书必须由独立 verifier 重放。命令用非零退出码表示失败，任何 skip 都列明原因。

### 3.3 不可跳过的红线

- 任何错误 PASS、未验证剪枝、隐藏真值泄漏、跨 split 重复、终止 mask/reward 错误或覆盖原文件，立即停止受影响实验，修复并重跑全部相关门禁。
- 认证超时/预算耗尽只产生 UNRESOLVED；不能提高认证 epsilon、改用真实 gap、先验唯一候选或经验准确率来伪装成功。
- 不允许先调测试集、再选择数据源/基线/模型/阈值；冻结后若必须变更，保留旧版本并另开新协议，不能把旧测试重新当未见样本。
- 训练无提升、置信区间跨零、外部迁移失败均是真实研究结果；不得为了成功率删掉零成本任务、失败任务、困难 profile 或低收益 family。

## 4. M0：资源审计、环境建立及基准调查

**实施：** 确认仓库根及只读范围，检查输入文档的实际内容；复核 ARCHITECTURE §3 的 `part4/ensemble_lp.py`、`part5/robust_weighted.py`、`research_extension/pair_query.py`、`part6_joint_design/adaptive_policies.py`、`part5_validation/independent_verification.py`。确认函数签名、返回 dict 结构、精确证书、导入路径、旧脚本写入副作用。建立最小 package、开发/训练/外部数据依赖组，使用本地虚拟环境。NumPy/SciPy/PyTorch/pytest 为核心；scikit-learn/OpenML 客户端（或受控 HTTPS 下载）为外部可选组。版本在安装成功及 smoke 后锁定，勿猜测最新版。记录 CPU/RAM/GPU、磁盘、可用时长、网络/许可限制和预估训练资源；pilot 后再确定正式预算。

同时执行 §9.1 的外部基准调查，先核验候选来源与许可并记录；此阶段不读取最终外部留出正确性表现来选择数据源。

**交付：** `source_manifest.json`、扩展外文件基线清单、`pyproject.toml`、`requirements.lock`、`.gitignore`、README 初稿、`external_benchmark_review.md`、G00 日志。

**G0 门禁：** 核心来源全部可读或有明确等价版本；源码调用路径确认；原目录只读、环境 import/test smoke 成功；记录真实版本和资源；调查至少识别一个可直接/经转换接入的公开候选（联网阻塞时记录，外部评测门禁仍待完成）。不得凭空标记外部源已下载。

## 5. M1：Core、Legacy、Moment LP 与鲁棒权重

依 ARCHITECTURE §5–6：实现 `EdgeIndex`、`InformationState`、Fraction 编解码与稳定 key、异常类、`LegacyBackend` 集中加载旧模块并校验路径、`MomentService`、`RobustSolver`、LP 返回类型及独立证明 verifier。A0 走解析解，3/5 模型完整规则，精确 primal/dual 验证；不可重建证明时用明确可靠界或 exact fallback。仅数值 infeasible 不得视为证明。`RobustResult.lower` 必须属于实际返回 W，`upper` 是全局 V 上界。原 rule ID 与 payoff 保持一致。

**交付：** `core/`、`legacy/`、`solver/{moments,rules,robust,lp,proofs,cache}.py`、单元及 regression tests，证明样本和机器可读回归表。

| G1 必测项 | 通过标准 |
|---|---|
| 规则/索引 | 3/5 模型 4/81 条不同有效规则；状态表 8×3/32×5；代表权重非负归一化、无平票；边索引 round-trip |
| A0 | 含 p=0/1、异质、并列等边际，精确 V(empty)=max p |
| 单对查询 | 多种合法回答下 V 不变；全局不可行逐对矩输入拒绝 |
| 报告（1）star | 完整保证 37/38；最佳奇数等权子集 18/19；全体等权 15/19 |
| 报告（1）triangle | p=(.60,.65,.70,.75,.80)，最高三模型 product 三边 V=163/200；两边不足以提高该实例保证；路径阈值 1/31 按报告重放 |
| 独立验证 | 与 `independent_verification.py` 的可信参考、已存有理数 fixture 或独立 LP 对照；证书逐项可验证 |
| 证书鲁棒性 | 修改 RHS、payoff、原始/对偶变量使不合法，verifier 拒绝；不从浮点取整直接断言 exact |
| 写入安全 | 导入与测试不写旧 results/bytecode；缓存公开 key 不含私有真值 |

G1 PASS 前不使用新 solver 训练。原仓库数值与报告精确证书冲突时记录并独立核验，不选择有利的一方。

## 6. M2：一般认证模块（关键路径）

依据 V1 §4.3–4.4、ARCHITECTURE §6.3，实现 `solver/certification/` 的 API、解析条件、乐观上界、单边端点、补全见证、互补析取 B&B、hybrid 调度、证书验证。三值语义：`PASS` 已证实全部可行补全的 U≤L+epsilon；`CONTINUE` 有合法补全的可靠完整保证严格超过阈值（精确 V 时即必须继续）；`UNRESOLVED` 未证实二者。等号 PASS。

实现顺序：解析与全查 shortcut → 唯一确定矩/单未知边端点 → 可靠乐观上界 → 公共约束下的补全见证 → 每规则互补析取。B&B 节点使用原始 LP 上界和对偶可行性；分支 `x_z=0` 或该对偶约束为等式，两个分支覆盖所有互补可行解。每个剪枝附可靠 LP/Farkas/等价证据；所有未处理规则和未关闭节点都应追踪。见证只能来自公开约束，不读取当前私有 law。独立 verifier 对闭树覆盖、分支条件、所有界及 witness 重放；浮点只能提供候选。先实现小规模 exact fallback，再优化；不能通过任意 Big-M 的取值假定对偶范围。

**G2 门禁（全部必需）：**

| 核验对象 | 标准与证据 |
|---|---|
| 三模型解析对照 | 任意合法 p、Q、q，精确公式与通用实现结果一致；包括 0 次停止、阈值等号、必须查全 |
| 200 个以上公开历史 | 以预先固定 seed 生成不少于 200 个不同小规模状态，含 R3、末边、近阈值、Hidden Triple；与独立解析/端点/穷举投影顶点等可得精确参考交叉核验。报告分层数与方法，不用同一实现自证 |
| 五模型末边例 | 使用 V1 §4.5 的完整输入；缺失 12：V=.815,U=.85；缺失 45：V=.80,U=.865；精确端点复验 |
| Hidden Triple | 在报告适用域内缺任一内部零边不得 PASS（epsilon<1/8），三边实测即 PASS；专用器仅基于公开信息；通用器交叉核验 |
| B&B | 至少覆盖实际使用分支的 PASS 闭树、CONTINUE witness、节点预算耗尽、Farkas/等价不可行证据、篡改/缺子树拒绝；必要时用小人工例强制走 B&B，不能只测试 shortcut |
| 单调性/安全性 | 沿同一真值路径精确 V 不减，精确 U（可计算时）不增且 U≥V；已证 PASS 与独立参考无矛盾；所有 PASS 对返回 W 的 L 可验证 |
| 预算与一致性 | 低预算产生 UNRESOLVED；exact 阻断，conservative 明确继续；相同公开历史、不同隐藏 law 的认证结果一致；固定快照不依赖策略运行顺序 |

200 个对照状态是最低正确性验证规模，不保证一般 n=5 搜索可扩展。通用难例未判定不能计入“200 个已精确交叉核验”；单独列其数量、证据及耗时。G2 数学安全可通过而吞吐尚未通过，M7 单独负责性能。若无法实现通用可靠 B&B，不得标记通用 exact 认证已完成；可在 G2 子项记录 BLOCKED，独立完成有证明的解析/端点和保守协议，相关 exact 主分支仍阻塞。

## 7. M3：任务数据、环境、公开规划和注册协议

### 7.1 任务生成与 split

依 V1 §5，120 个等概率原子、边际网格 .70 至 .85 步长 .025；F1 高重叠、F2 低结构、F3 互补三元组、F4 群组依赖各 25%；列内交换次数 {0,3,12,30}；F1/F3 的 k=0 极端结构验收。先生成 law，p/q 从 law 派生。完整二阶矩共同置换等价类去重；同一 p profile 的关联规则按设计执行；置换增强仅在 split 后。

| 数据集 | 初始规模 | 权限 |
|---|---:|---|
| pilot | 256 | 生成与认证诊断，不进入正式训练/测试 |
| train | 48×32=1536 | 梯度、训练先验、专家预训练 |
| validation | 12×32=384 | 选配置与 checkpoint |
| test-id | 12×32=384 | 新 profile，最终评估 |
| test-conditional | 12×32=384 | 训练 profile、新依赖矩 |
| test-ood | 256 | 分层扰动/边际/家族及 star stress |

base seed=20261129；每 split 独立派生 RNG。正式 bank 在 M7 冻结。M3 先完成 pilot manifest 与分割功能测试，勿过早反复打开最终测试数据。任务内容及概率、profile、family、版本和 hash 按架构 §7.3 保存；真实标签只供 evaluator。生成失败和重复率不得静默隐藏。

### 7.2 环境与公共交互

实现 `QueryOracle`、`PublicPlanningService.assess/query_interval/hypothetical`、`PairQueryEnv.reset/step/public_input`、`Observation`、`PolicyInput`、奖励与单一 `EpisodeRunner`。图特征 node[n,1]=p；edge[m,4]=查询 mask、已知 d（未知填 0）、共同错误 Fréchet lower/upper；global[4]=max p、可靠 V lower、|Q|/m、epsilon；action_mask[m]。所有 solver/认证使用 Fraction；特征才 float32。mask=False 边禁止查询；reset PASS 为 T=0，不调用策略、不写伪 transition。终止后全 False mask，不允许继续 step。真实每步一次 Oracle；假想转移既不访问真实 Oracle，也不改变真实状态、查询成本或 Replay。

Registry 使用 ARCHITECTURE §11 的 `BenchmarkSpec`, `Benchmark.build_bank/validate`, `BenchmarkRegistry.register/get`；不得为外部任务另写 runner、reward、停止规则。先实现 schema、注册器、fixture 加载路径和 CLI 骨架。

**G3 门禁：** 256 pilot 全部 law 合法、p/q 精确一致、F1/F3 极端值验证；种子重放/hash 一致；跨 split 矩等价类无交叉；所有正常 episode T≤m、return=-T、证书能重放；重复/越界/终止后动作拒绝；T=0 正确；真实和假想调用计数分离。对同 p、同查询历史、不同未查值任务做 metamorphic test：同 seed 时公开输入、认证和策略动作相同。验证训练加载器拒绝 test bank；外部接口 fixture 通过而真实外部源留 M5。exact 环境未判定显式失败；保守模式必须独立标记。

## 8. M4：内部 Benchmark、基线与精确策略

按 `benchmarks/` 注册并接入共同 runner：

| ID | 预期/验收 |
|---|---|
| `r3_table1` | 报告（2）表 1 的三输入等先验；epsilon=0；最优自适应均值 7/3，固定 8/3，最坏 3 |
| `r3_random` | 合法随机三模型；解析与通用认证对照 |
| `hidden_triple5` | 报告（2）附录 A 的精确 U 混合构造，十种均匀位置；自适应均值 51/10、最坏 7；固定均值 38/5、最坏 10 |
| `general5` | F1–F4；统一认证；不预填胜负结果 |
| `finite_prior5` | 8–16 个同边际合法任务、显式概率；DP/reference scope 明确 |
| `solver_regression` | 数学 fixture（非 R 统计） |
| `historical_part6` | 只读原结果或隔离 replay；固定 horizon 历史目标（非 R 统计） |

R3 与 Hidden Triple 的精确构造使用架构 §11.2，禁止用 F3 的扰动生成器代替 Hidden Triple 定理的输入。实现 `random`, `fixed`, `strong3`, `triangle`, `vwq`, `product_myopic`, `expected1`, `lookahead2`, `finite_dp`，`adv_grid` 可选；`no_query`/`full_query` 仅性能参考。三角评分、条件回答模型、两步叶启发式沿用 V1 §9，128 候选、带宽 2/120、至多 8 个代表回答。预测值先检查可行性，fallback 固定并记录。VWQ 的 measurement epsilon=0，不混淆认证容差。

DP 按可见回答精确分组、期望剩余成本 Bellman 递推；停止仍取全部补全认证，先验只剩一条任务也不能直接停。对同先验/容差/认证模式计算 regret；若 DP 有测试有限先验而 RL 无，则标 oracle-prior reference，禁止当公平线上 baseline。固定顺序允许提前认证停止。对照策略共享同一 cert snapshot，不通过预先接触真实回答打分。

**G4 门禁：** 精确复现上表 R3 与 Hidden Triple 成本；DP 与小规模直接枚举一致（含非均匀先验）；所有核心 baseline 在合法动作空间运行，公平先验与预测可行性有测试；一次实际查询仅计 1；对照结果附同协议证书；Runner/Evaluator/MetricAggregator 输出 schema，固定预算曲线终止后保持最后 V。必须保存按实例的成本及 DP 表/证据，不能只填报告上的目标值。

## 9. M5：外部 Benchmark 的调查、获取、转换与接入

外部 Benchmark 的目标是检验策略是否能迁移到项目自身 F1–F4 之外的依赖结构，而非将另一个 RL 游戏或特征获取任务的 reward 改成可比较的数字。外部来源本身可以是既有成对矩任务、分类器共同预测数据或公开二分类数据集。由数据转换得到的任务应命名为 **external-data-derived R benchmark**，不声称其是已有文献发布的原生 R benchmark。

### 9.1 外部资源调查（M0 开始，M5 冻结）

本任务书编制环境的 Web Search 不可用，下列为待本地联网核验的具体候选及调查方向，并非已下载或已验证的外部 Benchmark。Agent 必须在本地使用可用网络资源核实来源、版本、许可和数据访问方式；若有访问限制，保存真实错误并转向其他合规候选，不编造搜索结果。

| 候选/来源 | 初始入口（待核验） | 定位 |
|---|---|---|
| 公开的原生 adaptive pair-query / robust ensemble 数据或复现实验 | 搜索 `adaptive pairwise moment queries robust majority vote benchmark`, `cost-efficient robust ensemble voting pairwise information acquisition`, `moment constrained classifier ensemble benchmark` | 优先核查是否存在与 R 同目标的公开任务库；尚不假定有成熟同题 Benchmark |
| OpenML `credit-g`（候选 data ID 31） | https://www.openml.org/d/31 | 外部真实二分类数据 |
| OpenML `diabetes`（候选 data ID 37） | https://www.openml.org/d/37 | 外部真实二分类数据 |
| OpenML `breast-w`（候选 data ID 15） | https://www.openml.org/d/15 | 外部真实二分类数据 |
| UCI Machine Learning Repository | https://archive.ics.uci.edu/ | OpenML 候选不可获得时的公开数据替代；必须保留原始出处和版本 |
| scikit-learn `load_breast_cancer` | https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html | 已安装包可提供离线转换 smoke test；仍需记录实际数据来源/版本，不作为多个独立数据源 |
| Janisch et al., *Classification with Costly Features as a Sequential Decision-Making Problem* | https://arxiv.org/abs/1711.07364 | 主动特征获取的算法/协议参考；不直接比较 accuracy/cost 数值 |
| Double DQN 原始研究 | https://arxiv.org/abs/1509.06461 | 学习算法与 target 实现参考；不是本题 Benchmark |

调查流程：先读项目 `references/README.md` 与 V1 §11；再检索直接同题任务；之后评估公开预测库与公开分类数据。对每个候选记录论文/作者/正式链接、下载 URL、发布日期/版本或 commit、许可、访问条件、原生任务、数据格式、公开/隐藏信息、动作、成本、终止目标、可比较性、是否能构造合法联合分布、预估资源量、保留/拒绝理由。文件写到 `docs/external_benchmark_review.md`。优先使用原始发布者和正式数据页；论文与代码库中的实验参数须对应实际版本。至少核验两个可获得候选，并在可能情况下保留三个不同来源的真实二分类数据集；若仅能获得一个合规真实源，仍应评测并标注来源覆盖不足。不要因初步 RL 成本较高而更换数据源。

### 9.2 外部 Benchmark 分级与接入判定

| 级别 | 来源类型 | 适配方式 | 能否参与主 R 成本比较 |
|---|---|---|---|
| X1 | 已发布的原生 R/成对矩任务 | 完整矩或 law 导入，统一 TaskSpec，验证其协议与参考值 | 仅在相同 n、成本、容差、认证语义、信息权限下可以；不同协议单列 |
| X2 | 同一样本的多个分类器预测与标签 | 逐样本构造 correctness matrix，再转换为经验 law | 可以作为独立外部测试，不与合成 ID 混合总体均值 |
| X3 | 公共二分类数据集 | 固定训练五个分类器，使用共同留出预测，按 X2 转换 | 可以作为独立 external-data-derived R 测试 |
| X4 | 主动特征获取、普通 RL 或仅 accuracy benchmark | 借鉴算法、网络、评价规范 | 不能直接比较原论文的成本与本题成本；只允许适配其策略后在本 R 环境重跑 |

只接受真实、有限、合法、可追溯数据，不从论文中的相关系数表反推未验证的联合分布。X1 若只给完整 pair moments，必须构造并独立验证可行 law；若只给部分矩且没有可获得的完整 Oracle，不可作为可查询任务。若需要超过五个模型，可预先按公开规则选固定五个成员并记录子任务定义；不得在所有组合上看测试结果后选择有利成员。原研究值若属于其他目标，只作为 `historical_fixture`，不作为认证参考。

### 9.3 V1 最小必需外部数据方案（X3，X1/X2 可补充）

默认实施 `external_openml5`：核验 §9.1 的 OpenML 候选；优先处理三个不同来源的数据集，最低验收至少一个经核验、许可合规的真实数据源完成注册、生成及实际评测。离线 scikit-learn fixture 可用于工程测试；如果实际网络访问不可用且本地已有合法真实数据副本，允许使用该副本作 X3 正式来源，须明确来源与版本，不能把 synthetic 数据标为外部真实数据。任何真实外部源均不可获得时 G5 BLOCKED，不得用内部基准替代交付。

**构造流程：**

1. 冻结数据源列表、版本、目标列、二元标签映射、去标识/缺失处理规则及许可证。每个数据源以固定 seeds `{101,202,303,404,505,606,707,808,909,1010}` 做独立确定的分层 70/30 train/holdout 划分（初始配置，可因数据类型在读取性能前调整并记录）。记录原始 row ID；若数据包含同一患者/实体重复记录，采用分组划分；时间数据采用有依据的时序划分或拒绝。禁止让同一实体穿越训练和留出集。若小类不足以形成合法划分，报告并拒绝该数据源，而非删标签。
2. 在每个划分上训练同一预先冻结的五种分类器。初始候选：LogisticRegression、DecisionTree、RandomForest、ExtraTrees、SVC（明确 scikit-learn 版本、随机种子与超参数，例如两个树集成各 100 trees、其余固定库版本默认值或配置显式值）。类别编码、缺失值填补和标准化放在 sklearn Pipeline/ColumnTransformer 内，仅在 train 拟合；类别目标不得进入特征。记录五个独立 pipeline、fit 时间、模型配置和输入维度。训练分类器仅为构造任务，不属于 R 中的 RL 更新。
3. 使用五个模型对同一 holdout 行、同一标签产生预测。按原题面构造 $F_{ki}=\mathbf1\{\hat y_{ki}=y_k\}$；矩阵形状 $N\times5$，元素 0/1。禁止把模型预测标签直接当正确性指标，禁止把不同留出集的 accuracy/相关系数拼成联合分布。所有模型均在相同顺序的留出样本上评测。禁止根据 holdout 准确率筛掉弱分类器或挑选“有增益”划分。
4. 按 MSB-first 编码每行正确性向量，统计 32 个状态的整数计数 $c_z$，定义 `law[z]=Fraction(c_z,N)`。统一由 law 精确派生 p、完整 q 和 d，并用直接列计数独立交叉验证。每个冻结划分产生一个 TaskSpec；样本数、划分 ID、预处理版本、模型指纹等放私有 metadata。TaskSpec 的 p 允许超出 synthetic 边际范围；这正是外部压力测试的一部分，不强行重新校准边际。
5. TaskBank 使用冻结的每划分等概率权重；重复完整矩或完全相同经验任务按共同置换等价 key 去重，并记录原 multiplicity/评估权重及实际任务数，不静默丢失先验权重。默认三源×十划分，最多 30 个原始 episode 任务；每个已保留任务正常评估所有策略。若只有一个源，按单源描述性结果处理，禁止把十次重叠 holdout 当十个独立数据集。
6. 生成不可变 `external-test` bank，使用同样的 `general` 认证 profile、epsilon=1/100、G=1、精确规则枚举、同一 observation、reward 和自动终止。不要按真实数据源或 family 选择更宽松认证器。外部性能用冻结 synthetic-trained checkpoint 做 zero-shot；不重新训练、微调、选 checkpoint 或调整基线。外部适配 smoke 只检查 schema 与数学可行性，不用最终外部策略成本调参。若需要真实数据适配训练，作为独立后续协议，划分真实 source/train/validation/test 并使用从未评测的 holdout 数据。

**统计含义：** 这里以有限 holdout 经验分布为任务真值；每个矩在该经验分布上精确，并不等于现实总体准确率或总体相关系数已精确获得。该转换模拟“付费访问已计算的配对矩”，不代表真实评估只需付出一次 API 调用。不能宣称有限样本证书为总体分布置信保证。重复 holdout 划分是同数据源相关任务；优先报告逐源成本、离线 gap、零增益及非均匀权重比例。外部结果与 synthetic ID/conditional/OOD 分开。数据源数量较少时只作描述性迁移结论；若有足够独立来源，再按 source 聚类统计。不能把重叠样本当独立 episode 计算过于窄的置信区间。

### 9.4 外部适配接口、权限与命令

延续 `Benchmark` Protocol，不引入新的环境类型。以下为应实现的接口草案，与架构类型保持一致：

```python
# rl_query/benchmarks/external/sources.py
class ExternalSource(Protocol):
    def fetch(self, spec: SourceSpec, *, cache_dir: Path) -> SourceArtifact: ...
    def verify(self, artifact: SourceArtifact) -> SourceVerification: ...

# rl_query/benchmarks/external/empirical.py
def correctness_to_task(correctness, *, task_id: str, metadata: dict) -> TaskSpec: ...

# rl_query/benchmarks/external/openml_binary.py
class ExternalOpenMLFive:
    def spec(self) -> BenchmarkSpec: ...
    def build_bank(self, split, *, seed, config) -> TaskBank: ...
    def validate(self, bank) -> ValidationReport: ...
```

`SourceSpec` 至少含 provider、source_id、明确版本、正式数据页、下载 URL、license、target、checksum（发布者提供时）、获取方式、允许再分发标记；`SourceArtifact` 包含本地只读 raw 路径及实际 SHA-256。来源版本与文件 hash 不符立即拒绝；不要自动用最新版本替代。`fetch` 必须显式 CLI 调用、支持 offline cache；训练和普通 benchmark 运行不隐式联网。外部 raw/derived 文件只有 builder 与 evaluator 授权访问；policy 仍只拿 `PolicyInput`。外部 prior 只在独立明确授权的 finite-prior 对照中使用；普通 baseline 和 DQN 不得读取 external-test bank 完整矩。对于 X1，来自论文的 reference 通过 `ReferenceSpec` 标注原文、适用任务 bank、成本/epsilon/认证条件；若条件不等价，不能写成理论最优值。

外部 p 可能不落在 120 原子的边际网格。`expected1/lookahead2` 的条件预测不得把 p 四舍五入后伪装成同一问题；在正式评测前固定一个不访问外部真值的适配规则，例如对不适用原候选生成器的 p 直接使用公共 Moment LP 的可行区间两端（相同值合并、均匀权重）作为明确标记的 fallback。记录 fallback 比例、是否影响比较，合成协议仍沿 V1 原预测器。不得根据外部测试结果选择更有利的 fallback。

`BenchmarkRegistry` 显式注册 `external_openml5`；另有已验证 X1/X2 时注册独立 ID。`configs/external_openml.json` 冻结 source versions、模型配方、split seeds、协议、缓存路径、是否只允许 offline、数据集 manifest ID。以下命令是新增 CLI 规格，由本地实现并测试，不表示当前已存在：

```bash
python -m rl_query.cli external fetch --config task_extention/configs/external_openml.json
python -m rl_query.cli external verify --config task_extention/configs/external_openml.json --offline
python -m rl_query.cli generate --config task_extention/configs/external_openml.json
python -m rl_query.cli list-benchmarks
python -m rl_query.cli benchmark --config task_extention/configs/external_openml.json --dataset <external_id> --policies random,strong3,triangle
python -m rl_query.cli evaluate --config task_extention/configs/external_openml.json --dataset <external_id> --split external-test --policies random,fixed,strong3,triangle,vwq,product_myopic,expected1,lookahead2,graph_dqn --checkpoint <frozen_checkpoint>
```

G5 只允许用独立开发 fixture 或预先固定的单次工程 smoke 路径验证真实外部接口；正式全策略外部评价在 G8 冻结 checkpoint 后执行 M9，不能在 G5 查看完整外部比较结果再调参。`benchmark` 的正式外部命令同样在 M9 执行。外部网络失败可以缓存后重试，设固定重试上限并记录，不得无限下载或用网络结果覆盖已有数据。对本地真实数据副本的许可、hash 和导入过程采用同一规范。

### 9.5 G5 外部门禁与最终交付

| 必需验证 | 通过标准 |
|---|---|
| 来源核验 | 有正式来源、版本、许可、实际取得方式、hash 和预先冻结的选择理由；至少一个真实源成功取得 |
| 数据构造 | train/holdout 行或实体隔离；五模型在相同留出行计算正确性；计数 law 合法、精确 p/q 与独立计数一致 |
| 任务契约 | TaskBank、BenchmarkSpec、registry、manifest 和 runner 共用内置协议；无独立 reward 或停止实现 |
| 复现 | offline 加载相同 raw/derived 与版本，重建任务 hash 一致（若第三方拟合受平台差异影响，冻结已生成预测、记录差异并验证 count law） |
| 隐藏信息隔离 | model/data source 标签、真实完整矩、真实 V(E)、测试 bank 不进入策略；外部测试数据不能被 train/validation 或自动选型加载 |
| 执行 smoke | 新 ID 在 registry 可见；随机及至少一个结构策略可用统一 runner 运行开发 fixture；真实外部源的 schema/可行性已通过；证书可重放 |
| 解释范围 | 原生 R 与外部数据转换任务有明确标签；其他 RL 论文成本不直接比较；有限 holdout 的局限已记载 |

交付 `external_benchmark_review.md`、每源 `source_manifest.json`、获取/转换脚本、外部配置、冻结 TaskBank manifest、接入测试及 G05 证据。最终 G9 必须实际运行至少一个真实外部 source 的已冻结评估，报告所有任务及失败，不以 G5 下载成功或 smoke test 代替。若只能做到工程接入而无法联网获取真实数据，保留可运行适配器和 fixture，标外部真实评测 BLOCKED，整体为部分交付。

## 10. M6：Agent、训练器与小规模学习验收

依 ARCHITECTURE §10 及 V1 §8，实现 `QNetwork`、共享边消息传递网络、MLP 对照、`ReplayBuffer`、`DoubleDQNTrainer`、`dqn_policy`、checkpoint 与可选专家预训练。网络：64 维 node/edge embedding、两层双向 message passing、mean aggregation、残差、全图 mean pooling；对边拼接 `[h_i+h_j, abs(h_i-h_j), e_ij, graph_context]` 形成 256 维输入，MLP 256→128→1。合法动作才参与 argmax。在线网络选下一合法动作，目标网络评估；正常终止 target=reward，不对全 False mask 求 argmax。故障截断不是成功终止；按架构先缓冲完整正常 episode 再提交 replay，未完成轨迹不可作为正常 terminal target。

| 初始训练项 | V1 默认值（正式冻结于 G7） |
|---|---|
| Optimizer | AdamW lr=3e-4，weight decay=1e-5 |
| Replay/warmup/batch | 50000 / 1000 / 128，均匀采样 |
| Update/target | 每 4 次正常交互 4 次梯度更新，500 梯度步硬同步 |
| Exploration | epsilon-greedy 1→.05，前 12000 次正常交互线性退火 |
| Reward/discount/loss | -1 / 1 / Huber，梯度 norm 裁剪 10 |
| Budget | 30000 正常 interactions/seed，每 2000 验证 |
| Seeds | 11,22,33,44,55 |

`cert_epsilon` 与 exploration rate、measurement error 独立命名。Checkpoint 含网络、target、optimizer、replay、计数、全部 RNG、manifest/config/schema hash 和最佳验证记录，区分可恢复版本与纯推理版本。恢复严格检查兼容性，只加载本地受信 checkpoint。

**G6 门禁：** 前向/反向形状正确，无 NaN/inf 进入 loss；网络置换等变（固定数值容差及设备）、mask、terminal/nonterminal 手算 target、随机探索合法性、保存恢复一致、梯度更新真实发生；训练与评估模式隔离。至少在 R3 和 Hidden Triple 分别执行可复现训练，报告成本曲线及相对精确 DP 差距。V1 工程目标：R3 差距≤0.15 次，Hidden Triple≤0.5 次；应使用独立确定的评估 seeds/全部任务及同认证协议。若不达目标先排查 reward/target、mask、数据和训练预算；记录有限诊断与复验。学习质量门槛与正确性门槛分开，功能通过但未达学习目标须单列 NOT_MET，不声称学到近最优策略。G6 的功能正确是正式训练必需；是否继续主实验由 G7 资源和诊断决定，不能通过把 DP 动作硬编码进 DQN 冒充训练成功。

## 11. M7：Pilot、性能门禁和正式协议冻结

使用 M3 的 256 独立 pilot，Random、Strong-3、Triangle 等产生可见历史，另采样近阈值及末边难例；运行通用 certifier 而非读取真值停止。记录 robust/cert LP、B&B 节点、冷/热缓存耗时分位数、状态去重率、UNRESOLVED 比例和内存/磁盘。单状态 B&B 初始 2000 节点；固定确定性预算，wall-clock timeout 只作工程故障。不要直接执行整个 1536×1024 状态空间的预计算；按访问缓存，必要时对小型 bank 做可复现离线补算。

### 11.1 任务分布门槛

- 零增益或增益≤主容差的任务占比至少 15%；增益>主容差至少 15%。由私有 evaluator 计算，不回流策略；若未达，在 pilot 阶段调整生成器家族权重/扰动并使用独立新 pilot 复核，记录变更前后结果。
- 若非均匀权重严格优于最佳奇数等权子集的比例不足 5%，独立建立 `nonuniform_stress` 分层（报告 star 的 76 原子计数和保持边际扰动），不能当自然混合分布结果。不得根据 DQN 胜负调整任务筛选。
- 验证 profile 分布、同边际不同矩、任务重复率、候选查询的区分能力。生成器/正式 split 冻结后不得用测试集修正超参数。

### 11.2 认证与资源决策树

| 情况 | 处理 |
|---|---|
| 数学错误、错误 PASS 或证书无法复验 | FAIL，回到 M1/M2；禁止训练与发布 |
| 超过 5% 的非终止 pilot 访问状态未判定，或吞吐不支持既定训练预算 | 优先按 V1 优化矩阵/缓存/见证顺序、减少 exact bank 规模；重新 pilot |
| 可完成 exact | 冻结 exact 模式、预算与证书版本；正式训练和评估访问状态均须可靠判定，UNRESOLVED 是阻塞，不是成功 |
| 仍无法支持大规模 exact，但安全认证可用 | 冻结独立 conservative-R：同一可靠 PASS、固定预算下 UNRESOLVED 继续，正常全查必须认证；单列额外查询与未判定比例；保留严格 exact 小基准，不宣称完成原一般精确 R |
| 资源不足以运行任何可靠主协议 | G7 BLOCKED；保存可验证的小基准和中止证据，不开启伪造的主训练 |

正式比较必须共享固定证书算法版本、相同节点预算及同一冻结快照。exact 模式的未判定状态只能以公开约束独立补算，再冻结新快照并重放受影响的全部策略；不使用后续真实回答修正历史认证。缓存 key 为公开状态与版本，禁止不同策略访问顺序导致停止改变。保守模式中即便后续发现了更好证明，也不能只对某个策略升级缓存。独立计量真实查询和在线/离线计算成本。

### 11.3 G7 冻结产物

生成 `configs/general5_main.json`、正式 train/validation/test manifests、external config 与测试 bank 版本、solver/cert profile hash、训练/测试预算、硬件与 seed、计划对照列表、统计方案、预注册主假设。超参数选型只在 validation：初始搜索 lr={1e-4,3e-4}、hidden={32,64}、是否 reward shaping；先用两个训练 seed 比较，选定后冻结五 seed 评估。若使用 shaping，势函数只依赖公开状态、终点势归零、主 reward 与塑形分列；禁止改变主任务累计成本定义。G7 必须写出 pilot 实测时间、预计总计算需求和可执行预算；任何预算缩小（bank、正常 interactions、seed）明确标为协议改版，不把未运行的五 seed 填为已完成。外部数据预处理和预测 fallback 在此之前冻结；不以 external-test 策略表现选方案。

## 12. M8：正式训练与模型冻结

训练入口只读取 train 和 validation。为每个 seed 独立初始化网络、RNG、replay 与 checkpoint；记录 normal interactions、实际查询成本、episode 数（含 T=0）、梯度更新、故障、验证曲线、缓存与 solver 开销。零查询任务保留在评估与采样日志，不制造空 transition；若训练 bank 全部 T=0 或正常交互无法增长，应明确阻塞。验证集选最低平均认证成本且完整成功的 checkpoint，并列取更早者；故障不能从均值中删掉。

先跑小规模 smoke（短训练、至少 warmup 后若干真实更新，验证端到端），再按冻结预算运行。正式主训练为 5 seeds；若受本地算力/时间限制，只完成子集，明确声明有效 seeds、实际交互、未完成项，不复制 seed 或用旧模型冒充独立结果。允许按 checkpoint 恢复，禁止静默重新初始化。不得在最终测试前加载测试完整矩或利用测试成本选择 checkpoint。

**G8 门禁：** 对每个计划 seed 有可恢复 checkpoint、实际训练日志、验证统计和可复核配置；选型依据仅 validation；冻结每 seed 的最终 checkpoint hash 及最强验证非学习 baseline ID；所有训练故障和未判定率完整留存；若训练缩减，结论范围标明并保持原目标未完成的状态。未达研究效果不阻止如实进入评估。G8 正式冻结以后，任何训练改动均须另开实验版本，已用测试集不能再宣称未见。

## 13. M9：评测、统计与实验矩阵

### 13.1 内部与外部评测

| 实验 | 必须执行/报告 |
|---|---|
| E0 | 数学回归、三模型解析、五模型端点、Hidden Triple、B&B 独立证书 |
| E1 | R3、Hidden Triple：精确 DP/固定顺序、启发式、RL；报告最优成本差距 |
| E2 | `general5` 主任务：Random/Fixed/Strong-3/Triangle/VWQ/Product-myopic/Expected1/Lookahead2/Graph DQN；同协议配对 |
| E3 | Graph vs MLP、公开基础特征 vs 证书增强（可按资源分阶段，单列未完成项） |
| E4 | -1 vs 势函数塑形、纯 RL vs 专家预训练（扩展，不伪造） |
| E5 | test-ID / test-conditional / test-OOD；容差 0、.025、.05 重训或明确 zero-shot（容差扩展可延期） |
| EXT | 冻结的外部真实数据 TaskBank；至少一个源实际评测所有已定义核心策略与冻结 Graph DQN；逐源报告 |

E0–E2 是 V1 核心；三种主泛化 split 与 EXT 为本任务书必需评估（可明确报告其未完成原因）；E3/E4、额外容差属于扩展。外部来源任务量可能较小，不虚构大型公共同题 benchmark。额外 X1/X2 若可接入，使用相同 runner、独立标明参考范围。EXT 不重新调参；如果主模型只在 conservative-R 训练，外部也用明确标记的同协议比较；若同时有 exact 结果，则单列，并解释两个模式的不同停止规则。

每个策略使用同一个 bank、容差、成本、认证版本、协议和 frozen snapshot。随机基线每任务 10 次，先对任务取平均；各 DQN seed 分开报告。DP 只在其已知先验的理论适用域比较。评价器只在终止后做真实 V(E) 的私有诊断，在线 policy 不访问它。实际失败、未判定、非法动作、资源截断、T=0 全部保留。exact 主结果存在未判定/失败则不能报告完整精确平均成本或 DP regret；给出分母、失败类型及可比较范围，并重跑或标未完成。

### 13.2 指标与统计契约

主指标：所有任务的平均真实认证查询成本（含 T=0）。次指标：median/P90/P95/max、认证成功/失败、UNRESOLVED 访问比例、最终权重可靠下界、离线 `V(E)-A_m(W;Q_T)`、固定预算 V 曲线（认证后保持最终 V，不实际多查）、非均匀权重增益、按 family/profile/source 分层、LP/B&B/cache 与在线耗时。可靠上界及证书引用独立保存。若分母为零（无可获增益），归一化增益单列。主假设：DQN 平均成本低于预先由 validation 选定的最强非学习基线，同时和 expected1 比较。按 profile 聚类 bootstrap 2000 次、95% CI；跨训练 seed 波动另报；外部少量 source 用 §9.3 的描述性统计。CI 跨 0 或方向相反，结论写未建立优势或性能较差。不能依据结果删改对照或改变胜负定义。

**G9 门禁：** 冻结模型与数据版本一致；所有计划任务均有记录或明确中断状态；配对分母、失败、UNRESOLVED、真实查询与计算耗时完整；所有 PASS 证据可复验；理论参考 scope 精确；外部数据来源及经验分布限制明确；统计脚本可从原日志重建 summary/table/figure。未完成外部真实运行或主精确协议失败应标相应子项 BLOCKED，不因图表生成成功而标整体完成。

## 14. CLI、运行资源与产物约定

从仓库根运行。以下均为目标 CLI 规范，实施时需落地并测试；占位符替换为实际生成 ID，不可把示例输出当结果。Python 解释器选扩展内 `.venv`；设置缓存/临时目录在扩展下。建议通过 pip 安装独立 package（`python -m pip install -e './task_extention[dev,train,external]'`，按已核验的 extras 名称修订）。使用 lock 文件复现，记录依赖树与 solver backend 版本。

```bash
python -m rl_query.cli list-benchmarks
python -m rl_query.cli list-policies
python -m rl_query.cli verify --suite regression
python -m pytest task_extention/tests/unit task_extention/tests/regression
python -m rl_query.cli generate --config task_extention/configs/general5_pilot.json
python -m rl_query.cli pilot --config task_extention/configs/general5_pilot.json --dataset <pilot_id>
python -m rl_query.cli benchmark --config task_extention/configs/r3.json --policies random,fixed,finite_dp
python -m rl_query.cli benchmark --config task_extention/configs/hidden_triple.json --policies random,strong3,finite_dp
python -m rl_query.cli generate --config task_extention/configs/general5_main.json
python -m rl_query.cli train --config task_extention/configs/general5_main.json --dataset <dataset_id> --policy graph_dqn --seed 11
python -m rl_query.cli evaluate --config task_extention/configs/general5_main.json --dataset <dataset_id> --split test-id --policies random,triangle,graph_dqn --checkpoint <path>
python -m rl_query.cli report --run <run_id>
```

外部 CLI 见 §9.4。训练、评估、报告、认证验证可分别调用，不依赖 notebook 的隐式状态。配置未知字段拒绝；每次运行保存 effective config；禁止覆盖已有 run。并行使用独立 worker 进程，避免旧模块的 sys.path/audit 全局状态串扰；solver 并发上限按实际 CPU/RAM 设定，避免 BLAS 多重过度并行。正式运行前先保存资源预算，有限重试，若超过预算 checkpoint 后退出并记录 BLOCKED；不无界循环、无限搜索或承诺未实际完成的训练。

每个 `artifacts/runs/<run_id>/` 按 ARCHITECTURE §13.3 保存：

```text
effective_config.json
provenance.json
# dataset/config/code/cache/backend hashes, seed, version, device, protocol
episodes.jsonl
transitions.jsonl
solver_stats.jsonl
proofs/                         # 或内容寻址的 immutable refs
training.jsonl                  # train only
validation.jsonl
checkpoints/
summary.json
tables/
figures/
```

`episodes.jsonl` 必须含任务/策略/seed/协议、实际查询成本、动作序列、终止状态、可靠下界、认证状态/证据、故障及未判定数。真实隐藏字段仅私有日志/evaluator；不能作为 replay 特征或普通 policy 输入。日志用 Fraction 字符串保存精确值，附 float 绘图列。`provenance.json` 记录数据 manifest、所有冻结参数、当前代码 hash 及硬件。报告脚本只读日志和证据，不重新训练或在线获取数据。

## 15. M10：最终验收、复现和交付

最终执行全量单元、集成、回归、性能/协议测试，重放认证证据；使用干净扩展环境及锁定依赖重跑至少一个小型端到端流程（generate → benchmark → train smoke → evaluate → report），以及外部真实数据的 offline manifest/转换/评测重放（可复用冻结预测和 checkpoint）。不要求重新进行全部昂贵训练，但必须验证 checkpoint 恢复和结果再生成。重比对 G0 扩展外文件 hash/Git status；不得覆盖旧文件。确认每份产物存在、hash 匹配、命令可执行、所有失败可定位。报告中以真实测得值为准，目标值与观察值必须区分。

最终交付清单：

| 交付物 | 内容与标准 |
|---|---|
| `README.md` | 安装、运行、目录、协议、内部/外部 Benchmark 使用、常见故障、复现命令 |
| `ARCHITECTURE.md` + `docs/decisions.md` | 与实际接口一致，新增外部适配和协议变更已记录 |
| `rl_query/`, `configs/`, lock, tests | 完整可运行源码、冻结配置、测试；没有空壳必需模块或未标注 TODO |
| `docs/source_manifest.json` | 输入、源码、文献与版本审计 |
| `docs/external_benchmark_review.md` | 外部调查、选择、许可、版本、接入方式、拒绝项及实际数据覆盖 |
| `docs/gates/G00.json` 至 `G10.json` | 每阶段证据、失败记录、命令和状态 |
| `docs/progress.md` | 实施轨迹、已完成、受阻、延期和实际预算 |
| datasets/cache/proofs manifests | 可复验任务、冻结证书和缓存版本；私有/不可再分发数据只保留受许可路径与再获取说明 |
| checkpoints + runs | 每 seed/策略真实日志、训练/验证/测试、外部评估及失败信息 |
| `docs/final_report.md` | 题面、方法、理论复现、主结果、外部迁移、计算成本、消融、局限、是否支持假设 |

G10 结论分三层：

1. **工程完成度：** 接口、实现、数据、证书、内外部接入与复现是否满足全部 mandatory 门禁。
2. **原始精确 R 完成度：** 是否实现并运行了指定一般五模型精确认证主协议；如果只完成 conservative-R，必须明确写“严格精确 R 主实验未完成”，不能用其代替原目标。区分理论基准与一般任务。
3. **研究效果：** DQN 是否优于基线、差距、泛化、置信区间和失败情形；即使没有优势，也可以在工程与协议均完成时得出有效的负面结果。

所有必需项真实通过才可声明 Goal 完成。若任何必需项因权限、资源、通用认证复杂度或外部数据访问受阻，交付已经完成的可验证部分、准确的阻塞点、证据、剩余任务及最小可行后续步骤，不把阻塞标 PASS。可选扩展未开展列 DEFERRED。最后返回实际文件路径、运行 ID、主要观察指标、gate 状态表及限制；无需重复整份任务书。

## 16. 本任务书编制说明与新增决策

- 本文件基于本次实际读取的 `ARCHITECTURE.md`、`RL_query_design_v1.md`、`RL_query_research_progress.md`、报告内容及 ZIP 目录。精确理论值沿用原报告与 V1 的前置核验记录。本次仅编制实施计划，未运行新的数学验证、外部下载、DQN 训练或 benchmark 评测。
- 当前会话联网检索不可用，§9 中候选数据页、论文与 OpenML ID 是需要本地核验的入口；未声称已验证可用性、许可、最新版本或存在原生同题公共 Benchmark。
- 外部真实数据评测、X1–X4 分类、OpenML 候选、70/30 划分、五类 sklearn 模型、十个划分种子、外部区间端点 fallback、资源缓存边界、G0–G10 门禁证据及目录补充均为本任务书新增的工程决策。它们不改变原始 R 的目标与认证条件。M0 核验资源并在冻结前记录必要调整。
- 最大技术风险仍是一般五模型的精确认证吞吐量；其次是外部数据来源可用性、任务分布可学习性、实际训练开销。安全优先于速度，真实证据优先于预定胜负结果。
