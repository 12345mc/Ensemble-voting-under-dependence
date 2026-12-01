# 从一条查询读懂 task_extention 工作区

**阅读位置**　本文路径以 `task_extention/` 为基准，PowerShell 示例从仓库根目录执行。基线现场取自 2026-11-30 08:51 UTC 停止时的账本。需要引用研究问题、方法和阶段结论时，可直接使用[阶段研究报告](project_report.md)。

## 跟踪一次真实查询

以 `hidden_triple5` 为例。五个模型的准确率都为 3/4。初始状态有十条未查边，单看节点谁也没有优势。假设策略购买模型 1 和模型 2 的关系，得到联合正确率 1/2，则共同错误率为 $1-3/4-3/4+1/2=0$。再发现第三个模型与前两个模型的共同错误率也都为零，这三个模型就可以多数投票并取得保证 1。代码使用从 0 开始的节点编号，示例中的模型 1 和 2 对应边 `(0, 1)`。

| 这一步发生什么 | 去哪里看 | 在该处可核实什么 |
| --- | --- | --- |
| 生成任务 | [内部基准](../rl_query/benchmarks/internal.py)、[任务与查询接口](../rl_query/tasks/model.py) | `HiddenTripleFive` 枚举十个可能位置。完整联合分布归任务持有，环境通过查询接口逐条取回答。 |
| 开局和选边 | [公开观测](../rl_query/core/observation.py)、[投票图网络](../rl_query/learning/networks.py) | 节点存准确率。每条边存已查标记、已测共同错误和两个边际界。全局给出最强单模型准确率、当前鲁棒下界、已查比例和容差。零共同错误与尚未测量靠标记区分。 |
| 购买并计费 | [交互环境](../rl_query/env/environment.py) | `PairQueryEnv.step` 检查掩码、调用 oracle、写入公开状态并重新认证。一次计费 1，奖励 −1。重查边和结束后出手都会报错。起始状态也会检查能否零成本结束。 |
| 求权重和判停 | [鲁棒优化](../rl_query/solver/robust.py)、[通用认证](../rl_query/solver/certification/hybrid.py)、[解析认证](../rl_query/solver/certification/analytic.py) | `RobustSolver` 计算当前可保证的投票结果。Hidden Triple 从已测零边和相容性证明判断何时停止。普通五模型使用通用认证器，任务生成时的家族标签不参与决策。 |
| 模拟一个可能的回答 | [公开规划服务](../rl_query/env/planning.py)、[条件回答模型](../rl_query/policies/conditioning.py) | `hypothetical` 只评估公开状态加一个候选回答。Expected1、Lookahead2 使用此路径。真实购买由环境单独计数。 |

## 选哪个入口才能看到对应的模型

基准注册表把任务构造、停止协议和参考答案绑到同一名称。以下几类输入能产生不同性质的结果。[注册表](../rl_query/benchmarks/general.py)

- **带答案的开发题。** `r3_table1`、`hidden_triple5` 可以把策略成本直接与已知最优值比较。`finite_dp` 利用明确的有限先验做自适应动态规划，`optimal_fixed` 优化整条固定顺序。普通 `fixed` 只按边际排序。Hidden Triple 上两种固定顺序分别用 7.6 和 8.2 次查询，引用时要写清名称。另有 `r3_random`、`finite_prior5` 用于扩展小题覆盖。[基准定义](../rl_query/benchmarks/internal.py) · [有限先验求解](../rl_query/policies/dp.py)
- **一般五模型。** `general5` 的 F1–F4 由固定边际生成器构造。一个 profile 指排序后的五个准确率。训练取 48 个 profile，每个有 32 个任务。验证和 test-ID 各有 12 个独立 profile。test-conditional 复用 12 个训练 profile 并更换完整矩，test-OOD 把一个边际移到 7/8，同时增加 F3/F4 比例。这样可分辨对新边际和对新依赖的泛化。[任务生成与切分](../rl_query/tasks/generators.py) · [冻结配置](../configs/general5_main.json)
- **求解回归与扩展基准。** `solver_regression` 保存星形和三角形的鲁棒值，`historical_part6` 保留固定查询预算的历史设定。PairBench 的 B0–B8 提供结构样例，其中七模型 Hidden Triple 的 C++ 动态规划独立于主训练器。一般七模型还需核验完整规则搜索、通用认证和 21 动作输入输出契约。[历史算例](../rl_query/benchmarks/internal.py) · [PairBench 目录](../source/rl_benchmark_suite/README.md) · [七模型证据与边界](n7_feasibility.md)
- **真实分类器构造的外部任务。** 外部模块名沿用 `openml_binary`，冻结输入来自 UCI 144 和 UCI 17。每个划分先在训练折拟合预处理和五种分类器，在留出折生成“样本 × 模型”的正确性矩阵，再把相同的五位模式计数归一化。每来源十个任务。G05 记录离线重建一致、正式外部策略评测数为零。[分类器配方](../rl_query/benchmarks/external/openml_binary.py) · [经验分布转换](../rl_query/benchmarks/external/empirical.py) · [G05 汇总](../artifacts/verification/G05/summary.json)

八个非学习策略共用一套动作接口。要追查为什么某条边获选，可从 `build_policy` 定位规则。Lookahead2 在适用的五模型网格上生成 128 个候选任务，按与已查历史的接近程度加权，每条候选边最多取八个代表回答。第一步回答后仍需考虑第二步能选的边，随后以剩余边数与证书缺口估计叶节点成本。取到一个真实回答后重新规划。条件模型缺少可用样本时使用公开可行区间端点，这会影响外部或分布外任务的规划行为。[策略实现](../rl_query/policies/baselines.py) · [回答加权与回退](../rl_query/policies/conditioning.py)

Graph DQN 走另一条选边路径。`QNetwork` 经两层均值消息传递和残差更新，将端点表示之和、绝对差、边表示及全图上下文送入共享打分器。`masked_argmax` 仅从合法边中选取动作。Double DQN 用在线网络选择下一动作、目标网络评估其价值。`MLPQNetwork` 将同一输入展平，保留作 E3 对照。冻结的正式配置使用 CPU。独立 CUDA 检查已在 RTX 5070 上验证批量 128 的图网络更新和同设备 checkpoint 恢复，其记录只说明该学习路径可运行。[网络](../rl_query/learning/networks.py) · [训练器](../rl_query/learning/trainer.py) · [GPU 实测](local_gpu.md)

## 从阶段找到验收证据

M 是实施阶段，G 是对应验收记录，E 是实验编号。例如 M9 内的 E1 已通过，同时 G09 仍在等待一般任务。这三种编号可在同一工作区同时成立。[实施计划](../IMPLEMENTATION_PLAN.md)

| 阶段 | 截至本次整理的状态 | 对应的工作产物 |
| --- | --- | --- |
| M0 资源与环境 | G00 通过 | 旧求解器接口、输入和依赖有记录，便于判断复用范围。[资源清单](source_manifest.json) · [审计结果](../artifacts/verification/G00/summary.json) |
| M1 鲁棒投票 | G01 通过 | 投票规则目录和矩线性规划给出可重算的权重收益。[规则目录](../rl_query/solver/rules.py) · [星形与三角形回归值](../artifacts/verification/G01/summary.json) |
| M2 停止认证 | G02 通过 | 公开状态、见证和证书可核对。通用规模与吞吐另在 M7 检验。[搜索实现](../rl_query/solver/certification/branch_bound.py) · [交叉核验](../artifacts/verification/G02/summary.json) |
| M3 任务与环境 | G03 通过 | 256 个先导任务覆盖 256 个完整矩等价类和 170 个边际 profile，可确定性重建。[G03 汇总](../artifacts/verification/G03/summary.json) |
| M4 内部基准 | G04 通过 | 自适应与固定顺序的最优成本可复算，可检查策略分数偏离最优多少。[精确参照](../artifacts/verification/G04/summary.json) |
| M5 外部任务 | G05 通过 | 冻结真实来源、拆分和经验矩，形成将来 EXT 使用的任务库。[来源核验](external_benchmark_review.md) · [验收记录](gates/G05.json) |
| M6 学习器 | G06 通过 | R3 和 Hidden Triple 均达到开发学习目标，形成独立的小规模学习检查。[小基准学习验收](../artifacts/verification/G06/summary.json) |
| M7 正式协议 | G07 总状态 BLOCKED，保守子项 PASS | 精确探针两档预算均留下未判定状态。训练、验证和测试使用的五模型保守协议单独冻结。[门禁](gates/G07.json) · [先导实验与参数](../artifacts/verification/G07/reference.json) |
| M8 正式训练与冻结 | G08 RUNNING，验证 worker 已暂停 | 五个种子已训练并选点，尚余 3,711 条基线验证记录。完整对照选定是整阶段冻结的前提。[训练快照](workspace_snapshot.json) · [G08](gates/G08.json) |
| M9 评测 | G09 RUNNING | E0、E1 已核验。一般主比较、三个泛化分割及 EXT 待 G08。E3/E4 和附加容差为扩展项。[G09 子项](gates/G09.json) · [运行范围](m8_m9_runs.md) |
| M10 最终复现 | 待上游正式评测 | 计划在干净环境重放小流程、外部转换与评测证据，本次交付为阶段报告。[验收定义](../IMPLEMENTATION_PLAN.md) |

## 怎样核对训练完成和验证暂停这两个事实

版本库中的 `workspace_snapshot.json` 捕获于 07:37 UTC，内含五个种子的选中点、恢复和推理文件的路径及 SHA-256、E1 的成本和证书总数。当时基线已完成 **2,643** 条，其中 Lookahead2 **147** 条。08:51 UTC 停止时的本地审计按相同验证库核对了 12 份 profile 账本，最后共 **2,817** 条，其中 Lookahead2 **161** 条。引用训练使用快照的 `formal_training`，引用暂停进度使用后一个时间点。运行目录中的权重与逐条账本保存在本机，Git 中的快照提供核对标识。[版本化快照](workspace_snapshot.json) · [停机结果说明](m8_m9_runs.md) · [本地停止审计](../artifacts/m8/operations/20261130T081033Z/partial_validation_audit.json)

例如种子 33 在第 4,002 次交互处的模型，对 384 个验证任务共查了 3,535 次。原始运行摘要的 `best.actual_queries` 和 `best.episodes` 给出分子分母。快照的 `formal_training[].inference` 指向选中模型，`last_checkpoint` 指向续训状态。两条路径各有独立哈希。M8 的 `winning_grid`、`verify_trial` 和 `freeze` 分别负责比较超参数、核对训练证据和执行联合冻结。[选点与冻结实现](../tools/m8_training.py)

非学习验证的分母可直接从设计推得。每任务 Random 有十次重复，另外七种策略各一次，所以 $384\times17=6{,}528$。文件 `artifacts/m8/validation/<profile>.json` 的每行由任务、策略和重复号标识。`cost` 计真实购买，`hypothetical_calls` 计假想后继，`seconds` 计 episode 用时，`unresolved` 计途中未判定次数。12 份账本均有已认证行，全部仍带有 `complete=false`。只有任务、重复、证书和 profile 覆盖齐全，程序才会计算用于选型的全库分数。[账本写入与汇总](../tools/m8_validation.py)

| 八种策略共同覆盖的 161 个任务 | Random | Fixed | Strong-3 | Triangle | VWQ | Product-myopic | Expected1 | Lookahead2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 每任务平均真实查询数 | 9.139 | 8.950 | 8.963 | 8.820 | 9.137 | 8.957 | 8.814 | 8.671 |

此表先在任务内平均 Random 的十次重复，再对共同任务等权平均。精确分数存于停止审计的 `policies[].paired_mean`。两个重要分母还包括正式训练选点使用的 **384 个验证任务**，以及正式评测计划的 **1,044 个任务**。后者每任务有五个学习种子、十个 Random 重复和七个其他基线，合计 22,968 个计划 episode。正式报告入口会核对冻结信息，并对内部测试做配对统计，外部两来源分别汇总。[评测调度](../tools/m9_evaluation.py) · [统计与证书重放](../tools/m9_report.py)

## 只读复核示例

以下 PowerShell 读取既有 JSON 和权重文件，可在验证暂停期间执行。第一段只需版本化文件。第二段使用本次运行保留在本机的产物。

```powershell
$ext = 'task_extention'
$snapshot = Get-Content -Raw "$ext/docs/workspace_snapshot.json" | ConvertFrom-Json
$snapshot.formal_training | Format-Table seed, interactions, gradient_steps, best_cost
$snapshot.exact_evaluation | ConvertTo-Json -Depth 3
Get-ChildItem "$ext/docs/gates/G*.json" | ForEach-Object {
    Get-Content -Raw $_.FullName | ConvertFrom-Json | Select-Object gate_id, status
} | Format-Table
```

```powershell
$audit = Get-Content -Raw "$ext/artifacts/m8/operations/20261130T081033Z/partial_validation_audit.json" | ConvertFrom-Json
$audit | Format-List stopped_at_utc, checked_rows, paired_tasks
$audit.policies | Format-Table policy, observed, planned, paired_mean
$seed33 = $snapshot.formal_training | Where-Object seed -eq 33
(Get-FileHash (Join-Path $ext $seed33.inference) -Algorithm SHA256).Hash -eq $seed33.inference_sha256
```

本次整理采用的工作流依次为核对模型与门禁范围、从原始账本复算同任务成本、用快照核验训练文件、撰写独立报告并校验两份文档的数字和相对链接。以后更新数字时，先确定数据属于训练、验证、精确开发基准还是正式测试，再记录分母、协议及时间点，即可沿同一路径复核。
