# RL V1 实施进度

| 阶段 | 门禁 | 状态 | 证据 |
| --- | --- | --- | --- |
| M0 资源与环境 | G00 | `PASS` | [门禁记录](gates/G00.json) · [来源清单](source_manifest.json) · [B2 基线](b2_baseline.json) · [外部候选调查](external_benchmark_review.md) |
| M1 核心与鲁棒求解 | G01 | `PASS` | [门禁记录](gates/G01.json) · [精确回归表](../artifacts/verification/G01/summary.json) |
| M2 认证 | G02 | `PASS` | [门禁记录](gates/G02.json) · [216 个独立交叉核验](../artifacts/verification/G02/summary.json) |
| M3 任务与环境 | G03 | `PASS` | [门禁记录](gates/G03.json) · [Pilot manifest](../artifacts/verification/G03/pilot_manifest.json) |
| M4 内部基准与基线 | G04 | `PASS` | [门禁记录](gates/G04.json) · [运行摘要](../artifacts/verification/G04/summary.json) · [逐任务结果](../artifacts/verification/G04/reference.json) |
| M5 外部基准 | G05 | `PASS` | [门禁记录](gates/G05.json) · [来源与冻结任务库](../artifacts/verification/G05/reference.json) |
| M6 Double DQN | G06 | `PASS` | [门禁记录](gates/G06.json) · [训练与验证曲线](../artifacts/verification/G06/reference.json) |
| M7 认证 Pilot 与正式协议 | G07 | `conservative-R PASS` · `exact BLOCKED` | [门禁记录](gates/G07.json) · [冻结协议](protocol_g07.md) |
| M8 正式训练与选型 | G08 | 五个种子已核验，基线已暂停 | [训练结果与运行说明](m8_m9_runs.md#已核验的训练结果) · [现场清单](workspace_snapshot.json) |
| M9 配对评测 | G09 | E0 与 E1 已复核，正式测试等待 G08 | [门禁状态](gates/G09.json) · [现场清单](workspace_snapshot.json) |

| 精确基准 | 自适应最优均值 | 固定顺序最优均值 | 最坏查询次数（自适应 / 固定） |
| --- | ---: | ---: | ---: |
| R3 表 1 | 7/3 | 8/3 | 3 / 3 |
| Hidden Triple | 51/10 | 38/5 | 7 / 10 |

G04 通过 32 项测试，独立重放两组精确基准的 106 份证书。一般五模型另完成一次保守协议 smoke。G00 基线中的 258 个扩展外文件在 G04 验收时逐字节复核一致。

G05 冻结两份公开数据的 20 个任务并离线复建，开发 fixture 重放 118 份证书，36 项宿主测试和 8 项 PairBench 测试通过。

G06 在官方 CPU 版 PyTorch 上通过 40 项测试。初轮未达到学习门槛，扩展训练预算复验后，R3 验证均值达到 7/3，Hidden Triple 达到 26/5，相对精确最优值的差分别为 0 和 1/10。两次复验分别执行 9,748 和 7,748 次梯度更新。

G07 保守协议通过全部 256 个 pilot 任务的证书核验，冻结正式任务库、外部协议和五种子训练预算。一般五模型的两个精确预算探针均遇到 5 个未判定状态，精确支路保留为 BLOCKED。正式训练属于 M8。

M8 五模型训练 smoke 完成 1,106 次交互和 108 次梯度更新。正式训练选定隐藏宽度 32、学习率 0.0003，五个种子共完成 30,026 次正常交互。已核验每个种子的验证曲线及恢复、推理 checkpoint。基线在途 episode 已写盘，验证已暂停，G08 待完整基线结果。M9 的 E0、E1 已复核，主测试和真实外部评测待 G08 冻结。

本机 RTX 5070 已通过原生 CUDA/cuBLAS 计算检查。GPU wheel 的发布校验和分段下载均已核实，正式 CPU 运行继续按 G07 配置进行。[GPU 调查与配置](local_gpu.md) · [七模型适用性](n7_feasibility.md)

阶段变更按日期记录于 [更新日志](update_log.md)，资料差异与协议决策见 [实施决策](decisions.md)。
