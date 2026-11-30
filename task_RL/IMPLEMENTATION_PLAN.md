# task_RL：RL 训练增强与七模型顺序扩展实施任务书

- 协议 ID：`RL2-20261130`（独立于 `task_extention` 的 M0–M10/G00–G10）
- 入口：仓库根目录下 `task_RL/IMPLEMENTATION_PLAN.md`
- 执行者：本地工作区 Agent；本文是实施规范，不是已完成结果。
- 主线：先提升一般五模型 Graph Double DQN，再扩展七模型；只做 RL 及保证其结论有效的必要验证。
- 资料基线：最新 `task_extention(1).zip` 内的 `docs/project_report.md`（2026-11-30，08:51 UTC 截止）、`docs/n7_feasibility.md`、`docs/protocol_g07.md`、`docs/m8_m9_runs.md`、`docs/local_gpu.md`、第三版 PDF 报告，以及实际源码和冻结配置。

## 0. 执行摘要

| 阶段 | 工作内容 | 门禁 | 必需 |
|---|---|---|---|
| R00 | 资源冻结、隔离、恢复旧任务库及 RL 模型 | RG00 | 是 |
| R01 | 公共数据契约、GPU/CPU 正确性及性能基线 | RG01 | 是 |
| R02 | 五模型采样、缓存、批量训练与完整任务覆盖 | RG02 | 是 |
| R03 | 五模型 Hybrid Replay 与分层离线经验 | RG03 | 是 |
| R04 | 五模型认证感知 RL、三步回报等逐项选型 | RG04 | 是；昂贵扩展可独立延期 |
| R05 | 五模型正式多种子训练、模型冻结、独立评估 | RG05 | 是；七模型的硬前置门禁 |
| R06 | 七模型结构环境及 PairBench 接入 | RG06 | 是 |
| R07 | 七模型直接训练、零样本迁移、微调 | RG07 | 是 |
| R08 | 七模型混合规模/结构训练；一般七模型可行性 | RG08 | 混合规模必需；一般七模型条件性扩展 |
| R09 | 最终 RL-only 评估、资源核验与报告 | RG09 | 是 |

顺序为 R00 → R01 → R02 → R03 → R04 → R05 → R06 → R07 → R08 → R09。R05 完成且签发 `RG05=PASS` 前，禁止启动七模型代码扩展、训练、试验及额外资源调查；R00 仅可登记已有七模型资源的路径与哈希。五模型未达到期望性能时，按有限预算结束、记录负结果，通过正确性和完整性验收后才可转入七模型。不能靠降低门槛或更换测试集制造性能改进。

## 1. 任务目标与边界

### 1.1 研究目标

保持 R 的数学目标不变。给定边际准确率 $p_i$，真实查询一条尚未查询的边 $e=(i,j)$ 返回精确 $q_{ij}$，每次成本 1。设 $Q$ 为已查边集合，$E$ 为全部边，$V(Q)$ 为当前信息下的最优鲁棒保证，$U(Q)$ 为所有相容完整二阶矩补全下的最高完整信息最优保证。可靠停止条件为 $U(Q)\le L(Q)+\epsilon$，其中 $L(Q)$ 必须是实际返回权重的可验证下界。主任务最小化 $\mathbb E[T]$，每步奖励 -1，折扣 1；环境自动终止，网络不拥有 STOP 动作。

1. 在旧 `general5` 冻结的 Conservative-R 协议、训练库和验证库上，改善现有 RL 的训练效率、任务覆盖及查询性能。
2. 通过 RL 内部消融判断改善来自覆盖、Replay、特征、奖励、网络还是训练预算。最终报告独立测试而非验证集上的效果。
3. 五模型完成后，以已有七模型 Hidden Triple 证明及 35 个位置为入口，完成可变规模 Graph RL、直接训练、迁移与混合规模训练；只在数学能力具备时扩展一般七模型。
4. 提升 GPU 有效利用及端到端训练吞吐，避免每条转移执行同步的小批量 GPU 调用或重复 CPU 认证。

### 1.2 允许与禁止

| 类别 | 本轮处理 |
|---|---|
| 旧五种子 Graph DQN | 必需对照；冻结推理模型，在新 RL-only 评价器中重放 |
| 同预算原网络重训、MLP DQN、RL 消融、从头训练/迁移 | 允许且按下文最小实验矩阵执行 |
| 旧 DP 理论最优值、已有解析证明 | 只读引用，作为小型 RL benchmark 的正确性/最优性参考；不新建 DP 策略实验 |
| 数学求解器、认证器、任务合法性、无泄漏测试 | 必需基础设施验证，不属于额外查询策略对照 |
| 新旧认证协议匹配重放 | 仅用 RL checkpoint；用于归因，不运行非 RL 策略 |
| Lookahead2、Expected1、VWQ、Product-myopic、Triangle、Strong-3、Random、Fixed、Kernel Neighbor | 不补跑、不新建、不调参、不重新排名。只保留已有报告原始结果（如引用必须标注原分母、协议） |
| 离线合法转移与最短证书标签 | 仅作为 RL 训练数据，不作为部署查询策略；不得访问测试库 |
| 外部数据 | 使用已有 20 个冻结经验任务评估 RL；不新增数据来源调查、额外分类器训练或外部非 RL 对照，缺失时仅恢复同一任务库 |

不以本次完成来替代上次 G08/G09 的原始要求。旧 G08 为 RUNNING、精确子门禁 BLOCKED；旧 G09 的主评估仍未冻结。禁止修改旧门禁状态或删去旧验收项。新 RL-only 冻结规则仅适用于 `RL2-20261130`。不以新 RL 优于旧 RL 推导其优于所有非 RL 方法。

## 2. 文件资源与隔离规范（强制）

### 2.1 根目录及资源优先级

```
<repo>/
  task_b2/                       # 原数学代码，只读（如实际仓库存在）
  task_extention/                # 上一阶段全部源码、报告、门禁、数据、运行；只读
  task_RL/                       # 本轮唯一写入根目录，大小写按此拼写
```

以本任务书规定本轮范围、顺序和门禁；数学定义以项目报告及第三版报告为依据；真实接口以资源冻结时源码为依据。旧 `ARCHITECTURE.md`、`IMPLEMENTATION_PLAN.md` 和 V1 设计属于历史背景，不是本轮待执行的任务清单。出现冲突在 `docs/decisions.md` 记录，不能隐式改变目标或旧资源。

### 2.2 预先核对的输入资源

本任务书编制时实际读取 ZIP 中源码及文档。以下哈希对应收到的附件字节，不代表本地解压目录的 tree hash；本地若更晚版本须单独登记，不可覆盖原快照。

| 资源 | SHA-256 |
|---|---|
| `task_extention(1).zip` | `15ec4088157349bbf7b6e8c9c997fec3bc1dda0ac34882f58eaf7e002535812f` |
| `report_09_taskB-project2_zh(3).pdf` | `866819dc0851a2936f6ccaf20fa31bac5f3aca8786aa32712a9cd72caded03ee` |
| `Ensemble-voting-under-dependence.zip` | `526311c3fde0d879bfb731aad889fd2b8a284cd78a889f8477a37b71ff763590` |

必查旧资源（相对 `task_extention/`）：

- `docs/project_report.md`、`docs/n7_feasibility.md`、`docs/protocol_g07.md`、`docs/m8_m9_runs.md`、`docs/local_gpu.md`、`docs/workspace_snapshot.json`、`docs/source_manifest.json`、`docs/gates/G07.json`、`G08.json`、`G09.json`。
- `configs/general5_main.json`、`configs/r3.json`、`configs/hidden_triple.json`、`requirements.lock`、`pyproject.toml`。
- `rl_query/core/{state,observation}.py`、`tasks/{model,store,generators}.py`、`env/{environment,planning}.py`、`solver/`、`learning/{networks,replay,trainer,experiment}.py`、`experiments/{runner,evaluation}.py`、`benchmarks/external/fixtures.py`。
- `artifacts/m8/snapshots/`、`artifacts/m8/validation/`、`artifacts/verification/G06/reference.json`、`artifacts/verification/G05/summary.json`、`artifacts/m9/reference.json`；选中模型以 `docs/workspace_snapshot.json` 的完整路径及 SHA-256 为准，不按文件名猜选。
- `source/rl_benchmark_suite/`（PairBench 源码、fixtures、`docs/CATALOG.json`、`docs/DP_OUTPUT.txt`、`pairbench/proofs.py`）；R05 前仅登记。

**已发现的资源缺口：** 上传的 ZIP 中 `artifacts/datasets/` 含目录但没有任何文件。ZIP 含 62 个 `.pt` 文件和大量训练日志，但不能因此认定本地全部数据和选中 checkpoint 可用。优先从实际本地旧工作区找回冻结数据；如缺失，使用原生成器、原种子、原配置在 `task_RL/artifacts/datasets/` 重建，逐一核对 dataset ID、任务顺序、权重、完整矩、去重键和原清单哈希。不能为使 hash 对齐而改写 manifest。不能对齐时标记 `BLOCKED_MISSING_FROZEN_BANK`，旧协议配对结论不成立；只有显式新协议、同一新库上重放旧 RL 后才能另行研究，并保持原门禁未通过。外部任务缺失时先尝试按旧清单恢复，不自动下载未经核实的数据。第三版 PDF 的凸包认证实现与原始 192 任务表尚未定位；不把 PDF 的算法叙述当作可调用代码。

### 2.3 本轮目录规划

```
task_RL/
├── IMPLEMENTATION_PLAN.md
├── README.md                       # 从根目录运行命令及恢复说明
├── pyproject.toml
├── requirements.lock               # 本轮锁定，CPU/CUDA 环境分别记录
├── docs/
│   ├── inputs/                     # 原资源索引、只读报告副本（可选）
│   ├── source_manifest.json        # 来源路径、tree/file hash、版本、缺口
│   ├── protocol.md                 # 本轮正式协议、允许读取的 split
│   ├── decisions.md
│   ├── progress.md
│   ├── gpu_profile.md
│   ├── gates/RG00.json ... RG09.json
│   └── project_report_RL2.md        # 新报告；旧报告不改
├── configs/
│   ├── n5/                         # coverage/hybrid/feature/TD/正式配置
│   ├── n7/                         # RG05 后创建正式配置
│   └── performance/                # GPU/CPU profile
├── rl_stage2/                      # 独立 Python 包名；不覆盖 rl_query
│   ├── adapters/                   # 旧代码、资源和 checkpoint、PairBench
│   ├── core/                       # versioned Observation/Transition/EdgeIndex
│   ├── env/                        # 认证桥、缓存、批量 rollout
│   ├── data/                       # bank access、offline transitions、coverage
│   ├── learning/                   # Graph DQN、Replay、trainer、transfer
│   ├── experiments/                # 训练/评价、统计、freeze
│   └── cli.py
├── tools/                          # audit、gate、profile、train、evaluate
├── tests/                          # 单元/属性/回归/集成
├── artifacts/
│   ├── datasets/                   # 恢复/重建的冻结库，内容寻址
│   ├── cache/                      # 新认证/特征缓存，协议分区
│   ├── offline/                    # 训练 split 经验分片
│   ├── imports/                    # 旧 checkpoint 等只读副本，保留出处
│   ├── profiles/                   # 原始 GPU/CPU profile
│   ├── runs/n5/<protocol>/<run_id>/
│   ├── runs/n7/<protocol>/<run_id>/
│   ├── evaluation/<freeze_id>/
│   └── verification/RGxx/
└── .cache/                         # venv、临时文件、wheel 缓存（不进版本控制）
```

架构首选通过只读 adapter 复用旧包。已查明旧 `tasks/store.py` 限制写入旧 EXTENSION、旧 `learning/experiment.py` 把运行目录绑定到旧根、旧 `load_policy()` 限制 checkpoint 路径及 schema，不能直接调用这些写入型入口。需要在 `rl_stage2` 提供可注入新路径的 runner/store/loader；确需复制的函数最小化 vendor，记录来源相对路径、原 SHA-256、修改理由和 diff。禁止全局 monkey patch 旧模块、安装 editable 到旧 venv、静默修改旧源码或向旧目录写 pycache、缓存、checkpoint。设置 `PYTHONDONTWRITEBYTECODE=1`、`python -B`，新包用独立环境/独立入口。路径 `resolve()` 后校验在 `task_RL` 根内，拒绝链接逃逸。只读资源可由显式配置指向旧目录。旧目录与原数学目录在 R00/R09 做内容树哈希核验（排除明确列出的系统临时项；不得排除实验产物）。

### 2.4 资源、运行及缓存身份

每个 run 的 manifest 必须包含 `stage=RL2`、`protocol_id`、`n`、`seed`、`run_id`、父 checkpoint hash、旧源 tree hash、新代码 hash、训练/验证/测试 bank ID、认证器版本及预算、epsilon、feature_schema、reward_schema、网络宽度/层数、Replay 策略、实际 device、torch/CUDA/driver 版本、配置 hash、开始与结束时间。`resume` 只允许完全相同的配置及 schema，`transfer` 是新 run，不能使用 resume 冒充迁移。文件先写临时路径、原子替换，保留中断尾部与完整前缀。推理 checkpoint 和包含优化器/RNG/replay 的训练 checkpoint 分开。

缓存 key 必含精确边际、排序后的已查边及有理数回答、n、规则族、认证器版本、预算、容差、协议版本及必要的确定性求解配置。禁止使用 float rounding 合并不同公开历史，禁止用 task ID 替代公开信息 key。缓存训练/验证/测试物理隔离；公共数学相同也不允许训练读取已测试库的派生结果。旧缓存只读且经过版本验证方可导入。记录命中率和 proof hash；只持久化可信证书或明确的 UNRESOLVED 结果，后者不能作为 PASS。

## 3. 冻结实验协议与评价契约

### 3.1 五模型主协议 A5-C

沿用旧 G07：`n=5`、`epsilon=1/100`、成本 1、`mode=conservative`、16 个搜索节点、4 次候选见证；UNRESOLVED 继续查询并记录，只有可验证 PASS 结束；满查询仍需有效证书。不得修改其行为来改善 RL 得分。

| 数据 | 数量及身份 |
|---|---|
| Train | 1536；`f23d28323b52ee71a54a6b948a1862a3c1f4f05acd62b6cf587e2e952e0761dd` |
| Validation | 384；`a789d8ac2f7cd4998c9cf059c1b6120377e463c9da1def5fb07645b26e923167` |
| test-id | 384，未见边际 profile；ID 由旧冻结清单恢复 |
| test-conditional | 384，已见边际 profile 新依赖；ID 由旧冻结清单恢复 |
| test-ood | 256，分布外 profile/机制；ID 由旧冻结清单恢复 |
| external-test | 20，两来源各十个经验任务；ID 由 G05 冻结清单恢复 |

训练只可读 train；验证只在选型/监控时读取 validation；测试和外部库直到 R05 模型冻结才由独立 evaluator 读取，训练进程不持有相应路径或派生经验。结构有限全集与泛化测试分开描述。以完整二阶矩在分类器置换下的等价类检查 split 泄漏。外部保证仅针对经验联合分布。

旧 Graph DQN 五种子参考（同一验证库，非独立测试）：11: 1163/128，22: 1167/128，33: 3535/384，44: 3515/384，55: 1751/192；均值约 9.136。实际选中点以原 checkpoint hash 为准。旧宽度32、lr=0.0003、6000交互、128 batch；初始化均值 9.248。不能将初始化的成本当作唯一对照。

### 3.2 独立认证协议 A5-E（条件性）

第三版报告附录 B 已给出五模型凸包下侧面、七类规则代表、196608 个任务-子集确定判定。R03 可在有限预算内定位或复用它，优先用于提高离线数据可用性及精确辅助标签；不把一般精确认证复建作为本轮所有 RL 的前置。若需要自行实现，必须验证面完整性（仅验证每个面有效不足以保证 U 上界）、有理数证书、与旧 LP/三模型公式/单缺边端点交叉核验，并复现报告必须查满十边的反例。若实现不完备，记录为 BLOCKED，继续 A5-C 主线；禁止漏面放行。

若 A5-E 通过，作为独立 RL 协议：旧 RL 与新 RL 均使用相同精确环境重放，报告认证变化和策略变化的分解，不与 A5-C 混合训练目标或缓存。精确模式的 UNRESOLVED 不准当作数学 CONTINUE；按该协议截断并报告，禁止伪造终止。主目标仍以 A5-C 完成，A5-E 为增强。

### 3.3 共用 RL 契约

- 公共观察：p、已查 mask、已查 q 或 d、已验证的求解和认证信息。未知矩、真实联合分布、完整 V(E)、任务 ID、生成机制、隐藏三元组、最短证书标签绝不能作为 policy 输入或在线动作评分来源。
- 环境负责真实 Oracle 和证书。策略只能选择合法未查边；非法动作计故障；终止 mask 全假；terminal target 不 bootstrap；满查询不可隐式奖励/成功。
- CPU 精确数学保持有理数及可靠界；GPU 浮点仅计算神经网络。公开认证结果固定、可重放，不依赖 GPU 数值精度或并发调度。Budget 的 CPU 执行节点数固定，超时为故障/未判定而非证书。
- 经验只能来自已认证的正常 episode（沿用旧规范），或经过可靠重放验证的训练库离线状态；故障、非法动作和截断不伪装成 terminal。可验证的零查询成功任务计入覆盖/成功率，但无 transition，不得使探索循环死锁。

## 4. 门禁与推进规则

`RGxx.json` 至少包含 `{gate_id, protocol_id, dependencies, status, scope, input_hashes, checks, attempts, outputs, blockers, next_action}`。每条 check 含 ID、命令、预期、实际、退出码、日志路径、文件 hash、开始结束时间。状态仅 NOT_STARTED/RUNNING/PASS/FAIL/BLOCKED/DEFERRED。PASS 必须有实际可复核证据，不能只有代码存在或 Agent 陈述。必需检查 FAIL 时修复后重跑；有限重试仍失败为 BLOCKED，不启动依赖阶段。性能未提升不等于数学/工程失败：门禁记录 `research_outcome=IMPROVED|NO_IMPROVEMENT|INCONCLUSIVE`，与正确性 PASS 分开。

每次阶段启动前审查输入、日志和前置门禁；阶段结束写 `docs/progress.md` 记录真实命令、预算、完成数量、运行速度、风险和下一阶段。不可无限续跑：每个实验按交互/梯度/时钟上限停止，在 episode/批次边界原子 checkpoint；默认同一故障最多两次针对性修复重试。资源不足时保留部分数据并标记，不增加非 RL 实验。任何超出下文预算的扩展先记录理由与新配置 hash；不能事后放宽测试标准。

## 5. R00 / RG00：资源审计与旧 RL 复现准备

1. 读取 §2.2 资源，建立清单，冻结旧代码、模型、数据、参考报告。根据完整 hash 确定五个选中 checkpoint（旧报告中的 hash 前缀只是辅助定位）。记录旧 G08/G09 状态，不调用旧 m8/m9 批量入口。
2. 按 §2.2 恢复数据。冻结 split、任务先验权重和去重规则；校验 law 非负、归一化、p/q 重算一致。对测试库只做 manifest/hash 审计，语义验证由独立 evaluator 完成，不输出隐藏矩给训练模块。
3. 准备独立 `task_RL` 环境，复用可验证 wheel/锁定依赖，不自动升级；记录 Python、PyTorch、SciPy、NumPy、PairBench 版本及真实硬件。核验旧 root tree hash。
4. 构造兼容旧推理模型的 adapter，旧文件只读，`weights_only=True` 等安全加载方式；训练态恢复仅限来源可信且配置完全匹配。检查模型输出、edge 顺序、权重、旧 schema 与 frozen IDs。

交付：`docs/source_manifest.json`、`docs/protocol.md`、`artifacts/imports/manifest.json`、bank manifest、`README.md`、环境 lock、资源审计日志。

RG00 PASS：五模型 train/validation 原 ID 和内容一致；五个旧 RL 模型已绑定完整 hash；原协议与根目录边界确定；测试/外部库有可恢复清单；无对旧资源写入。测试库若不可恢复，R05 必须保持 BLOCKED；不偷偷换新库。若主 train/validation 不可恢复则本门禁 BLOCKED，不能开展原协议配对训练。

## 6. R01 / RG01：GPU 正确性与端到端性能基线

### 6.1 设备准备

旧 `docs/local_gpu.md` 报告 Windows x64、Python 3.12.13、RTX 5070、compute capability 12.0、约 12 GB 显存；旧 CPU venv 与 CUDA venv 独立，旧记录已通过 GPU 反向传播及同环境 checkpoint 恢复。以上为历史记录，本机必须重新核验。优先从旧 `.cache/wheels` 只读复用已核验的 CUDA wheel；缺失时按本地官方 PyTorch 兼容版本核验并下载到新根，记录 URL、版本、hash，禁止覆盖旧环境。运行 `nvidia-smi` 与 `torch.cuda.is_available()`，实测矩阵运算、反向传播、Graph DQN update、全 false terminal mask、合法动作选择、梯度有限、恢复后下一更新一致。

### 6.2 优化 GPU 数据路径（本轮重点）

采用生产者/消费者分离，而非仅把 `device` 改成 CUDA：

```
CPU solver / Oracle workers (spawn, 1 BLAS thread per worker)
    -> public-state certification cache / immutable shards
    -> bounded queue -> prefetch tensor batches (pinned host memory)
    -> single GPU learner (batched online/target, backward, optimizer)
    -> versioned policy snapshots -> batched rollout / CPU certificate workers
```

- CPU 并行生成真实训练轨迹或离线经验，不调用 Lookahead 或公共假想规划器。workers 只执行所分配训练任务，不能各自创建 CUDA context；Windows 使用 spawn 和 `if __name__ == '__main__'`。限制 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`，pilot 比较 1/2/4/8 CPU workers（受实际核心数和内存限制）。队列有上限、背压、异常传播与可恢复分片；不允许丢弃慢样本导致偏置。
- Replay 采用列式数组或预分配张量环形缓冲，批量 gather；不在每次梯度更新重新 Python 遍历数百对象/多次 `np.stack`。精确元数据与 GPU float tensors 分开；pinned buffers 通过 `non_blocking=True` H2D，必要时双缓冲；若数据集小且显存允许，评估 GPU-resident tensor cache。
- 一次前向处理多个公开观测；rollout 用 GPU 批量 inference 或经实测更快的 CPU actor replica，避免逐动作 GPU `.item()` 同步。GPU learner 集中做梯度更新；CPU actors 按固定步数同步 checkpoint，日志记 actor policy version/lag，必要时同步波次确保确定性。禁止使用过时行为标签伪装成当前 greedy 动作。
- 同步仅用于 profile、固定间隔 logging 和验证，不逐 step `loss.item()`；梯度有限检查保留。记录实际 CUDA event timing，区分 host launch 与完成时间。预计算 edge index 与 triangle index，按 n 组织 batch；GPU 数据拷贝、forward/target/backward/optimizer 分开计时。小网络下 GPU 可能无优势，应测批量吞吐而非宣称 GPU 加速。
- 首先 FP32；评估 batch 128/256/512/1024 和 update-to-data ratio 1/2/4，固定模型与相同输入测纯吞吐。AMP/BF16、TF32、`torch.compile` 仅作为可选性能优化，分别做数值/掩码/恢复核验；不能用于 Moment LP 或证书。避免显存过量，峰值建议 < 实际可用显存的 85%；OOM 回退记录，不删除失败运行。

### 6.3 性能验收

固定 5 节点、10 动作、宽度32及相同训练样本；warm-up 后每配置至少 3 次各 500 updates 或 60 秒稳定窗口。另使用相同冻结训练任务片段和行为轨迹测端到端 ≥100 个正常 episodes 或等量经验处理，控制 CPU worker 数、cache 冷/热和精确数学预算。分开测 CPU reference、旧逐步 GPU、优化 GPU。记录 wall time、accepted transitions/s、updates/s、samples/s、有效 GPU 活跃比例/SM利用率、峰值 VRAM、队列空闲比例、H2D 时间、CPU 认证 P50/P95、cache hit、完整 episode/s、验证耗时。不能仅以 `nvidia-smi` 瞬时占用或更大 batch 的 updates/s 断言更快。

选型：优先在正确性相同下最大化固定 update budget 的吞吐并提升端到端效率。建议目标：GPU learner samples/s 至少比同配置未优化路径提升 1.5 倍，且端到端 accepted transitions/s 或相同数据/更新预算 wall time 改善 ≥20%。这是性能目标而非伪造 PASS 条件。若优化无收益，提供 profiler 证据定位 CPU 认证/queue/H2D 瓶颈，选实测最快正确方案并写 `performance_goal=NOT_MET`；CUDA 不可用或正确性失败则 RG01 BLOCKED，不能静默用 CPU 宣称完成 GPU 任务。

交付 `docs/gpu_profile.md`、原始 profile JSON/CSV、独立性能脚本、批量接口测试、吞吐选型配置。RG01 PASS：真实 GPU 运算及恢复正确、无非法动作、CPU/GPU 同输入可复验（FP32 合理容差、并列动作单独处理），完成三种路径及端到端 profiling，选定并记录实际最快可行配置。

## 7. R02 / RG02：五模型覆盖训练与原 RL 对照

- 实现按 family/profile 分层的确定性无放回 task scheduler。一个 epoch 遍历 1536 个训练任务（每任务按原权重需要的重复/权重处理），记录 unique task IDs、每族数量、zero-cost/failed/certified。每 epoch 在分层内打乱；主数据分布与重采样分布分开记录，必要时通过权重修正或明示改变训练分布。
- 仍使用 V1 图网络（宽度32、两层、原特征 1/4/4、成本 -1），先检验工程与预算，不同时引入特征。旧五个模型只作冻结对照。先用 seed 11/22，按 6000、15000、30000 正常交互或至少一个完整任务 epoch 的较晚边界报告；可扩至 60000，但选型预算须先冻结。原 V1 matched-budget 重训只需要两个 pilot seeds；保留同配置原 6000 结果，避免额外重复计算。
- 统一记录梯度更新次数、真实交互次数、独立任务覆盖、训练 wall time，不能仅用不同训练预算证明算法改进。正式报告至少包含同交互预算、同梯度预算和时间开销三种视角。
- 验证默认使用同一 384 任务；高频监控可用固定分层 96 validation 子集（只从 validation 抽取），用于早停预警；所有候选最佳 checkpoint 必须完整 384 评估，不能以子集替代冻结结果。认证一致时重用数学缓存。
- 每个 seed 初始训练上限 30000 accepted transitions、30000 updates、6 小时 wall time（episode 边界）；未覆盖全部任务时先诊断缓存/吞吐，最多一次扩至 60000 transitions 或 12 小时，记录预算变更；两者是本任务书建议上限，不是已有测量。覆盖失败不可标记完成。

RG02 PASS：每个用于覆盖训练的 pilot seed 1536/1536 独立训练任务访问并登记，正常转移合法、认证 100%，GPU learner 有实际梯度更新，checkpoint 可恢复，旧五种子验证成本在同协议重放时一致（精确成本或逐条差异审计），新旧完整验证数据可配对；旧 RL 与覆盖版本的结果均保存。性能下降仍是有效负结果。

## 8. R03 / RG03：离线经验与 Hybrid Replay

### 8.1 数据生成与契约

训练任务的每个真实 q 固定。离线仅使用 train law 生成公开历史的合法单步真实转移，可按 mask 枚举或采样；不在 policy act 内模拟未来回答。每个非终止父状态必须可由环境实际合法到达（若某前缀已终止，不得把其后继当作 episode 的正常状态）；保守协议的证书单调性可能受预算影响，必须用真实前缀或可复验证明确认 reachability，不能仅以子集未 PASS 推断可达。每条记录包括公开观察、action、-1、公开 successor、terminated、证书引用、轨迹/可达性证明；隐含任务 ID 只作数据治理。数学失败不转为负奖励或 terminal。完整精确认证表可直接支持 DAG reachability。

- Pilot：分层 64 个训练任务，每任务 32 个查询 mask，覆盖早/中/晚深度和真实 terminal 转移；先执行全部合法性校验与至少 200 条独立重放（不同任务/深度/边）。记录 generation throughput、存储量、认证失败/未判定率。
- Expansion：资源允许时 128→256→512 个训练任务；按测得吞吐决定是否扩展至 1536。五模型全枚举最多 1,572,864 个任务-子集，不默认全算；离线生成初始预算 4 小时，扩展最多再 8 小时，只有明确实际收益才扩大。完整认证标签仅在具备精确或已验证的固定保守协议全表时计算，并标识协议。
- Replay 首选 offline:online=1:1，候选 1:3、3:1 仅在 pilot 必要时比较。Depth-balanced 初始按早/中/晚/terminal 25/35/25/15%，互斥分桶，空桶按明确规则重分配；状态深度按 |Q|/|E| 归一化。记录有效抽样分布、去重率、动作覆盖和重复率。不要用验证库缓解数据不足。
- 先进行 10k offline updates，视验证曲线扩展至 30k（上限50k），随后 15k–30k online transitions 微调；update budget 与 R02 匹配的对照必保留。GPU 采用 R01 选定批量路径。对比同网络均匀 replay 与分层 hybrid（只需 RL）。

### 8.2 精确认证和标签支线

查找新版报告对应实现/产物，有则先验证其版本、证书完整性、公开输入接口，再决定是否接入 A5-E。没有则只做有限 pilot，不将实现复杂通用求解器变成新的主要任务。`h_a(Q)` 是知道完整任务后包含 Q 的最短可认证超集大小；若用固定保守认证表，须区分可达路径及协议下最短完成成本，不能假定保守 PASS 自动对所有超集成立。仅完整、经过核验的 DAG 可产生精确乐观标签，部分表只输出 unknown/有证据的界。该标签是事后成本下界，不能直接当作未知任务的最优动作价值。无需实现 Kernel Neighbor、Lookahead2 或 DP 查询策略。

RG03 PASS：离线 schema 和 cache 可复验、200 条重放零错误、train-only 测试通过、非终止样本可达、terminal 不 bootstrap、实际完成 hybrid 训练及 matched-budget RL 比较；记录 CPU 预计算与 GPU 训练的独立开销。A5-E/完整标签子门禁可 BLOCKED，不影响 A5-C。

## 9. R04 / RG04：认证感知 Graph RL 选型

### 9.1 状态和网络

新 schema `obs_rl2_v1` 与旧 schema 明确分离。默认使用共享边打分器及 mean aggregation；初始宽度32、两层消息传递。增强版宽度64、三层、残差与 LayerNorm 仅作为单独候选，不与特征改动混为一个不可解释的实验。

| 特征 | 实施要求 |
|---|---|
| 基础 | 旧 node 1/edge 4/global 4 保留，支持旧 checkpoint 直接推理 |
| 归一化共同错误 | 已查边 d/min(1-p_i,1-p_j)，分母零时取0，mask 区分未查和已查零 |
| 认证特征 | L、U_lower、U_upper、上界差距、上下界跨度、证书状态及缺失 mask；仅用公开历史产生的已有结果 |
| 三元组增强 | 统计每个三元组已查边数、已查 d 总量、未查边 Fréchet 界、潜在增益上界，再对含候选边的三元组做共享聚合 |

未知/未提供的认证界须有独立 missing flag；缺省可使用通用安全界 1 并标识来源，不伪装成精确 U。三元组特征只进入网络，不单独选边。状态数学计算保持有理数；训练特征转 float32。所有层保持节点重标号等变性；对置换输入，边分数应相应置换（并列 argmax 允许约定的差异）。当旧权重映射至新增输入维度时，记录逐层映射并验证兼容部分；不能声明完全等价恢复。

### 9.2 RL 改进矩阵（顺序消融，不作全组合网格）

| ID | 相对当前获选 RL 的唯一主要变化 | 预算优先级 |
|---|---|---|
| A0 | 旧冻结 Graph DQN、原架构同预算重训（R02） | 必需 |
| A1 | 完整任务覆盖+GPU数据路径（R02） | 必需 |
| A2 | Hybrid Replay（R03） | 必需 |
| A3 | 认证与归一化特征 | 必需 |
| A4 | 三步 TD（对比一步） | 必需 |
| A5 | 三元组增强 | 必需 pilot |
| A6 | 势函数奖励塑形 | 必需 pilot |
| A7 | 证书成本辅助头 | 条件性：完整可靠标签可用时 |
| A8 | 宽度64/三层、或 MLP 对照 | 至少 MLP 与获选 Graph 同预算；容量扩展可延期 |

A3 起继承前一轮实际选中的配置（无收益则保留上一版），每次只改变指定模块。MLP 输入同样公开特征、同样数据/成本/梯度预算，输出合法边 Q 值；报告参数量，避免把不同容量造成的差异直接归因于图结构。

- One-step Double DQN 为可靠基准，gamma=1，masked online argmax + target gather，终止时无 bootstrap；Huber loss、AdamW、lr=3e-4、梯度裁剪10。Target sync 按梯度步数500，初始 batch 与 UTD 按 R01 固定。
- Multi-step 使用真实同一轨迹的连续转移，最多3步，在终止处截断；不随机拼接离线单步经验。明确行为策略导致的 off-policy 偏差，可采用截断在非贪心动作处的多步回报，或把三步作为独立有偏实验；保留一步更新及纯一步对照。原始 transition 奖励仍为-1；另存 training target schema。
- Reward shaping 候选 alpha=2或5，默认先试5；势函数 Phi(s)=-alpha*(U_upper-L)，终止 Phi=0，r'=-1+Phi(next)-Phi(s)。每条完整轨迹验证 shaping 总和与原成本仅差初始势；不将截断视为终止，不用 shaping reward 计算实际查询数。
- Auxiliary head 预测 h_a(Q∪{e})-|Q|（含当前动作的乐观剩余成本）；标签使用训练任务完整证书 DAG。Huber 辅助损失与 DDQN loss 分开记录，初始 beta=0.1。未证实标签 mask 掉；策略推理只用 RL head，禁止直接查隐藏标签或运行近邻。若没有足够完整认证表则 A7=DEFERRED，给出缺口及覆盖统计。
- PER 不是必需；仅当分层 Replay 仍有明确训练不足且预算允许时加入，记录重要性权重及其采样分布。PPO、Transformer 和大规模超参搜索本轮不实施。

### 9.3 选型与门禁

每候选先用 seeds 11、22 的固定 pilot 预算（默认 6000 新交互/10000 更新，或者等量 offline-only updates）；仅在 pilot 显示验证改善且无故障时扩大到30k交互/30k更新，最多两档预算。每个 pilot 默认 2 小时 wall cap，扩大后最多6小时；同一比较两组预算一致。完整验证集选择指标：全部任务取得可靠证书时的加权平均查询成本，成本相同取较早 checkpoint，再按较小模型/更少 wall time。不得使用测试结果选择网络、奖励或特征。

RG04 PASS：完成 A3、A4、A5、A6 的最小 pilot 与 MLP RL 对照，所有有效运行正常认证且无数据泄漏；终止、特征缺失、置换、reward telescoping、n-step target 等单元测试通过；辅助标签/容量扩展明确 PASS/DEFERRED/BLOCKED；产生完整的 RL-only 选型报告和候选配置清单。不能以未跑的消融声称提升来自该模块。

## 10. R05 / RG05：正式五模型训练与独立 RL-only 评估（七模型硬门禁）

### 10.1 冻结

在开启任何测试 split 前，登记 `freeze_n5.json`：原5个旧模型 hash、新最终配置、五个新 seed 11/22/33/44/55、每个最终模型 hash、选型验证数据及代码版本、训练/梯度/时间预算、评价指标、统计方法。Pilot 可沿用同配置同协议的训练 checkpoint，记录实际训练史；不可从多个最终测试模型中事后择优。最终配置原则上每种子至少覆盖训练全集，主预算 30k 正常交互/30k 更新，可按 R04 冻结到 60k/50k；默认6小时每 seed，预先登记最多12小时扩展。若发生 early stop，按验证规则记录完整训练计数及原因。

### 10.2 评价范围

只运行以下两个必需组：冻结旧 Graph DQN 五种子、冻结新获选 RL 五种子。MLP 和其他消融只报告 validation；可在预注册并有预算时增加一个 RL 组，不因此阻塞主任务。原 1044 个测试任务全部运行，每组每任务5个模型，预计 10,440 个 episode（不含验证）。不运行旧 G09 的其他策略。各 split 使用同样认证、容差、task prior 和动作契约；缓存只读导入需通过 §2.4。

对每次 episode 记录：任务 ID（仅评估层）、模型 hash、实际查询路径、返回权重及下界、每步证书状态、proof 引用、实际成本、失败原因、wall time、GPU 推理与 CPU 认证耗时；计算零错误放行、全量任务覆盖、UNRESOLVED 比例。所有 PASS 用 verifier 复核；一般五模型离线 evaluator 可核验真 full value 与返回 L 差距≤epsilon，不能将 full value 暴露给 policy。评估异常不删除，成本均值只在完整分母且全部正常认证时出具，否则给覆盖和故障分母，不出“正式优势”结论。

- 主指标：相同任务上旧减新真实查询成本。先在任务内按预定五个 seed 平均，再按冻结任务权重汇总；报告均值、P50/P95、最大成本、全查率、认证成功率。
- 主统计：对 ID/conditional/OOD 分别按边际 profile 聚类做2000次配对 bootstrap，95%区间，seed 变化另报（该区间条件于已训练模型）；主要效果指标预先指定 `test-id`，其余为泛化描述。外部20任务按两个数据源分别报告逐任务配对，不将相关的 holdout splits 当独立总体样本。
- 次指标：训练学习曲线、unique task/state/action coverage、每单位交互/更新/时间的收益、计算开销、family-wise 成本；有完整可信 h 表时报告 excess queries 和可节省任务上的效率，不为评估额外穷举新非 RL 策略。
- 研究目标：同 A5-C 验证均值先低于9.136，再争取 ≤9.0、≤8.8；8.5是探索目标，不作强制 PASS 数值。独立测试的改进必须实际观察；可设 `IMPROVED` 为主配对差值95%区间下端>0，若点估计为正但区间跨0则 `INCONCLUSIVE`，若均值未改善则记录未改善。

### 10.3 进入七模型的条件

RG05 PASS 当且仅当：RG00–RG04 必需项已通过；五种子正式训练完成或按预注册 early-stop 正常结束；模型/配置冻结；三组合成测试库及已有20外部经验任务的旧/新 RL 配对评估完整、零错误证书、完整日志及统计；完成 `docs/n5_report.md` 和 `freeze_n5.json`，并确认旧资源未被修改。若指标未达到目标，记录 NO_IMPROVEMENT/INCONCLUSIVE 和已耗预算，仍可 PASS（研究负结果）。若必要数据缺失、证书错误、评估不完整或 GPU 训练未完成，则 RG05 BLOCKED/FAIL，不进入 R06；报告真实缺口。可选 A5-E、A7 不作为硬门禁。此处新门禁不解除旧 G08/G09 的约束，只授权本轮独立 RL-only evaluator。

## 11. R06 / RG06：七模型结构环境（仅 RG05 后）

### 11.1 复用已有 PairBench，禁止重做非 RL 策略

旧 `source/rl_benchmark_suite` 已含 `b3_hidden_7` 的35个位置、`b3_biased_7`、`b3_shift_7`、`b4_redundancy_7`、`b34_mixed_7` 等结构 fixtures；实际数量、先验、epsilon 及 profile 从 CATALOG 与 manifest 核验。`pairbench/proofs.py` 中 `check/verify` 仅接受公开 p、observed、lower、epsilon、profile，支持 n=5/7、p=3/4 的特定证明域；不要按 benchmark 名称直接判终止。旧 `DP_OUTPUT.txt` 的均匀 Hidden Triple 7 理论最优平均8、最坏13（报告证明），只读引用，无需重新运行 C++ DP 或固定顺序搜索。

通过 `PairBenchAdapter` 加载 frozen fixture、校验其 law 和 priors、映射 0-based lexicographic edges，记录源 manifest/hash；旧 fixture 不写入。训练与评估必须声明 finite development prior，不能把全部35位置同时训练与评价说成独立泛化。biased/shift 使用不同先验时须按实际权重训练/评价，并注意其可能是同一支持集、只改变概率的 prior shift。

### 11.2 数学与接口边界

- 新 EdgeIndex 接受 3/5/7，n7 有21个动作、128个联合状态、35个三元组。原 `rl_query/core/state.py` 仅接受3/5，不在旧文件中放开限制；使用新 core 契约。
- StructuralBackend 从公开信息构造可验证返回权重：发现实际已测零共同错误三角形，给其成员各1/3，保证1；否则至少用最强单模型下界。对 redundancy proof 按公开连通分量验证，不能从隐藏类别推断。未验证的候选下界不冒充精确 V(Q)。`check` 与 `verify` 都要执行，profile 域外 UNRESOLVED 必须按独立保守协议处理或标为不支持，不假定可满查认证。
- `hidden_proof` 在适用域内，epsilon<1/8，实际三条内部边观测完才可通过；未闭合时依据公开相容补全及反例证明非终止。不得把隐藏 T 传给认证器。
- 原一般 n7 完整规则目录/外层最优/通用证书未验收。固定规则 LP 已有 128 列/29 等式能力的历史核验，但不意味着全规则优化。结构任务只要求可证返回 L 及正确终止； evaluator 不直接调用旧 n5 `RobustSolver` 计算 n7 full value，使用适用证明和可验证 full reference。
- 兼容新 obs schema，对 n5/n7 保持特征维度一致；公共认证字段缺失时 mask；在 Hidden Triple 中已知 U=1 需由公开证明取得，不由 task family 直接泄漏。

RG06 PASS：35个位置的 law/priors/边顺序一致；用确定性测试轨迹（仅环境 correctness，不做策略成本对照）验证正确零三角、所有单缺内部边不能 PASS、全查、非法动作、mask、proof replay；新 n7 Graph RL batch/target/checkpoint 测试通过。对 mixed/redundancy fixtures 分别核验，不在不支持域上报告完整 R。结构协议可独立 PASS，一般 n7 不因其通过而视为完成。

## 12. R07 / RG07：七模型 RL 直接训练与迁移

| 实验 | 初始化 | 数据与评价 |
|---|---|---|
| N7-A | 随机初始化，共享 Graph RL | Hidden Triple 7 从头学 |
| N7-B | n5 已冻结兼容模型 | zero-shot，不更新参数 |
| N7-C | 同一 n5 checkpoint | fine-tune Hidden Triple 7 |

N7-B 优先采用 n5 Hidden Triple checkpoint 或同构新 Graph RL 在 n5 结构任务的预训练权重；一般 n5 checkpoint 迁移作为附加 RL 比较，分别登记训练来源。宽度/特征维度不同不得直接声称兼容，明确使用统一 schema 的预训练或可验证映射。只迁移网络参数；target 从 online 复制，重新初始化优化器、replay、计数、RNG。zero-shot 不得用 n7 结果调参数。

- 首轮 seeds 11/22，直接和微调使用同预算 10k/25k/50k 正常交互或相同更新数；冻结最终比较预算，扩展至五种子。默认每种子50k交互/50k更新、3小时；有验证学习趋势可一次扩至100k/100k、6小时。结构环境可先实测吞吐再冻结正式上限，不按固定数量盲目耗尽。
- 先验为均匀时以全部35位置等权计算；所有 RL 比较使用相同任务和 prior。使用独立探索 seed 与最终 greedy rollout，完整场景拟合评价不宣称泛化。记录各位置成本、均值、最坏、证书、距离8的平均 regret；目标≤8.8，挑战≤8.4；这些为研究目标，非强制数学验收。
- 优先使用 n5 获选有效 RL 模块（特征、分层 replay、多步或辅助），保持成本目标一致；n7 全子集每任务2^21，不构建全量状态表。采样可达轨迹和状态、缓存重用；若 n5 辅助标签在 n7 不可得，明确禁用辅助损失，不能制造 h 标签。

RG07 PASS：N7-A/B/C 三组有效完成、至少 A/C 五种子正式训练，全部35位置每组可复验，合法动作、可靠认证、无泄漏；按相同预算报告学习曲线和迁移效率（达到固定验证成本的交互/更新时间，未达到则记录）；完整报告是否达到8.8/8.4，不为达到目标新增非 RL 策略。

## 13. R08 / RG08：混合规模与一般七模型边界

### 13.1 Mixed-size RL 与分布迁移

使用同一 Graph 参数，按 n 分桶批次，n5/n7 各自 EdgeIndex、action mask、认证协议；初始大小混合比例1:1，按冻结实际训练先验采样。选择统一单位成本 Q 或一致缩放 r/|E|、Q/|E|：若缩放，所有 target 与辅助头同尺度且明确混合任务权重，评价始终用真实查询次数。禁止混用 raw 和 scaled checkpoint。保留原 n5 冻结模型，不覆盖它；混合训练后对 n5 再评估是否遗忘（validation/结构开发集，不重新利用主测试调参）。

按已有 fixture 的适用证明，依次进行：Hidden Triple 5/7 混合 → biased prior 训练及 shift 评价 → 已验证 redundancy/mixed structural 任务。不同先验支持相同的场景时，只能称为 prior shift，不称全新机制。记录每规模/每机制训练分配、独立 task key、seed、wall time、认证与迁移效果。先两 seed pilot，选定后至少五 seed 的主要混合方案；预算默认每 seed 30k accepted transitions/30k updates、4小时，超预算需登记。若某 mixed fixture 证明域外，单独 BLOCKED，不以错误停止填齐。

### 13.2 General7（条件性，不阻塞本轮 RL 主线）

只在 R07 与混合规模任务完成后开展有限 feasibility pilot（最多4小时 CPU 求解及2小时 RL 小试）。已有一般七模型 fixtures 可登记/接入，若全规则通用 A(Q) 与精确/保守认证缺失，不启动伪全规则 RL。可独立研究 Restricted7：冻结候选权重族（七单模型、所有三元组等权、每个五模型子集上嵌入81规则、七模型等权，按128位 payoff 去重），严格按同一族定义 V_W(Q) 和 U_W(Q)。只有候选族的可靠上界与证书通过才训练，结果标注 `Restricted7-R`；不能作为 Full7 原问题结论。一般七模型数学回归至少验证真实 law、固定规则 LP、满查、缺边证书与可靠上界；无完整性证明时只能保守/未判定，不放行。

RG08 PASS：完成混合规模 RL 与至少一个已有先验迁移评价，结果、预算和数学证明域清晰；一般七模型子门禁可 PASS/BLOCKED/DEFERRED，提供失败原因及已有可复现 pilot。不得把 Full7 缺失隐去；若主混合 RL 不完整则 RG08 BLOCKED。

## 14. 接口与执行命令规范

下列为本轮应实现的接口和 CLI 契约，非旧代码已有命令。可按现有实现细化，但必须保持职责及输出隔离：

```python
# conceptual contracts; exact dataclasses and serialization versioned in rl_stage2
class ResourceRegistry:
    def resolve_readonly(self, resource_id): ...
    def resolve_output(self, relative_path): ...
class CertificateBackend:
    def assess(self, public_state, *, protocol): ... # L, weights, status, verified bounds, proof
    def verify(self, public_state, result, *, protocol): ...
class TransitionSource:
    def build_train_shards(self, bank_id, *, seed, protocol, budget): ...
class ReplayBatcher:
    def sample(self, *, n, batch_size, rng, strata): ...
class RLTrainer:
    def update(self, batch): ...
    def save(self, run_id): ...
class RLPolicy:
    def act_batch(self, public_observations): ...
class BenchmarkAdapter:
    def build_or_load(self, split, *, manifest, seed): ...
class RLEvaluator:
    def run_frozen(self, freeze_id, split): ...
```

从仓库根目录运行（PowerShell 示例，Agent 实现命令后在 README 写实际参数）：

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
# RG05 must be PASS before this command is accepted
& $Py -B -m rl_stage2.cli train --config task_RL/configs/n7/hidden_direct.json --seed 11
```

CLI 必须主动检查 gate、split、resource hash 与协议；`evaluate` 只接受冻结 RL checkpoint，`train` 不接受 test，n7 命令在 RG05 前拒绝。旧 G08/G09 不作为本轮 CLI 门禁，也不修改旧 CLI。重启通过明确 `--resume <run-id>`；传递 `--transfer` 创建新 run；不可覆盖同名已完成实验。输出 `summary.json`、`episodes.jsonl`、`updates.csv`、`validation.jsonl`、`last.pt`、`best.pt`、`provenance.json`、性能记录及证明索引。最终 inference checkpoint 单独存档。

## 15. R09 / RG09：最终验收与交付

必须生成 `docs/project_report_RL2.md`、机器可读 `artifacts/evaluation/summary.json`、逐任务成本表、训练曲线、GPU profile、模型与数据清单、全部 RG 门禁及 `docs/progress.md`。报告顺序：旧阶段来源与本轮边界 → n5 性能/覆盖/GPU → n5 RL 消融与独立测试 → n7 结构证明域及学习/迁移 → mixed-size/general7 子门禁 → 局限与负结果。

| 验收维度 | 要求 |
|---|---|
| 文件隔离 | 新产物全部在 task_RL，旧源码、G00–G10、报告、配置、checkpoint、旧数据均不变 |
| RL 范围 | 新运行策略仅 RL；理论值仅引用，数学测试仅正确性；无 Lookahead 等非 RL 续跑 |
| 顺序 | RG05 PASS 时间早于任何七模型开发/训练/实验；审计 run manifest 与命令 |
| 数学正确性 | 零错误放行、无非法动作、证书可回放；保守/精确/结构/受限协议分别报告 |
| GPU | 实际 GPU 训练与恢复通过，给出优化前后同预算的吞吐和 wall time；未达到目标如实报告 |
| 五模型 | 五种子新旧 RL 同协议独立测试完整；区别训练改进与认证改进 |
| 七模型 | 35位置结构训练及 direct/zero-shot/fine-tune，混合规模和 prior shift 结果完整 |
| 复现 | 新环境一次完整单元测试；从冻结 checkpoint 独立重放至少每个协议10个任务（n7结构覆盖全35位置的最终结果已保存）；日志/证书/成本一致或明确数值差异 |
| 研究判断 | 改善、无改善、不确定分别标记，不要求必然超越旧 RL；一般七模型未解决时独立标记 |

RG09 仅在所有必需阶段 PASS 后签发；可选子门禁保留真实状态。若数据/设备/数学前置不足，提交 `BLOCKED_REPORT.md`（原因、已完成、复现命令、剩余依赖、最小恢复操作），不要用部分成本或伪造结果替代最终验收。

## 16. Agent 最终执行指令

从 R00 开始，逐门禁推进；优先使用已有代码、数据及 checkpoint，不扩展本轮无关基线。先解决 CPU→GPU 数据供应和训练覆盖，再优化五模型 RL；完成正式五模型冻结和独立评估后，才进入七模型。每阶段明确资源预算及真实产物，出现阻塞按门禁处理，不无限重试、不覆盖历史实验。所有新工作写入 `task_RL/`，每次进展均记录可复验的命令和证据。最终判断研究成功的依据是可靠实验，而非目标数字必然达到。

---

编制说明：本任务书依据实际检查的上传工作区文件及第三版报告的已知结论制定。新门禁、预算、GPU 性能目标、目录、接口与 RL 消融顺序均为本轮实施决策，未执行训练或验证本地硬件。上传快照缺少数据集文件，须由本地 Agent 恢复；凸包精确认证实现是否可取得、实际 GPU 提速以及 Full7 通用认证均待本地验证。
