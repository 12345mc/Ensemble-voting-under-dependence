# M8 和 M9 运行记录

正式任务沿用 G07 的五模型 `conservative-R` 配置。运行入口先检查 G07 门禁证据、配置哈希、任务库 ID、认证器 profile 和容差。训练和基线选型只访问冻结的 train 和 validation，真实外部任务库和三个主测试分割在 G08 冻结后才开放给评估工具。G08 记录正式运行的源码哈希及 G07 认证配置哈希。相比 G07，`rl_query` 的改动集中在 `learning/experiment.py` 的训练预算、断点和运行统计。[G07 运行协议](protocol_g07.md)

## M8 训练与选型

在 Windows PowerShell 中从仓库根目录运行。训练搜索使用独立进程，记录每一次运行的 CPU 并发、预算和配置。

```powershell
$Py = 'task_extention/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $Py -B task_extention/tools/m8_training.py smoke
& $Py -B task_extention/tools/m8_training.py pipeline --workers 4
& $Py -B task_extention/tools/m8_validation.py --workers 3
& $Py -B task_extention/tools/record_gate.py G08 --script task_extention/tools/m8_training.py freeze --pytest task_extention/tests
```

训练与非学习基线验证可用各自终端并行运行。验证完成后才冻结。每个训练尝试预算为五小时，验证基线每个边际 profile 的尝试预算为八小时。预算从 episode 边界检查，正在执行的单个 episode 仍会完成。再次运行时，训练会找出最先进且与冻结协议相容的 checkpoint，包括中断后尚未生成总结的试验。统计旧日志时只计入该 checkpoint 已保存的前缀，原始尾部保留供审计。验证基线沿用已记录的 profile 和 episode。每个训练尝试和每次验证使用独立日志。

有空余 CPU 时，可用 `m8_validation.py --workers 2 --profile <id1> <id2>` 处理指定 profile。每份验证账本同时由一个进程写入。`--attempts-per-profile 4` 可在保存部分进度后继续，最多四个有限预算尝试。分组运行写入同一验证账本，全部 profile 完成后使用完整运行或 G08 冻结统一汇总。

使用 `m8_validation.py --drain` 结束当前批次。该命令写入 `artifacts/m8/validation_drain.json`，阻止新分组和续跑尝试。支持该标记的 worker 在当前 episode 写入账本后退出。发出命令前已载入旧实现的 worker 会在其已开始的预算尝试结束时保存结果。恢复计算前，确认旧批次已退出，再移除暂停标记并启动正常验证命令。

若中断发生在验证完成后、正式总结写入前，G08 合并原验证摘要和恢复 checkpoint 内嵌的最优点。缺失点可用 `m8_training.py replay-validation --seed <seed> --initial-width <width> --replay-run <run-id>` 在冻结验证集上复测。初始点按同一 seed 和网络宽度重建，checkpoint 点绑定 `last.pt` 的哈希。冻结记录保留验证点来源及中断尾部的尝试、故障和未判定计数，并重新核对曲线覆盖及最早最优规则。

在八个验证运行上比较四个预注册配置。每种配置汇总种子 11 和 22 的最早最优 checkpoint，均值并列时依次按隐藏层宽度和学习率排序。获选配置沿用两个搜索种子的已完成模型，并追加其余三个正式种子。非学习策略在同一验证任务库上比较，选择完整认证的最低加权均值，并列时按策略 ID 排序。验证曲线、检查点哈希和原日志哈希写入 G08 证据。

### 已核验的训练结果

训练搜索的 8 组结果及 3 个补测点已核验。两种子平均验证成本分别为 `3563/384`（宽度 32、学习率 0.0001）、`1165/128`（32、0.0003）、`3527/384`（64、0.0001）和 `3505/384`（64、0.0003）。因此正式训练采用 **宽度 32、学习率 0.0003**。验证集固定为 384 个任务。

| 种子 | 正常交互 | 训练 episode | 梯度更新 | 选中点交互数 | 验证平均成本 | 推理 SHA-256 前缀 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 11 | 6,001 | 651 | 5,004 | 6,001 | 1163/128 | `be01f85803df` |
| 22 | 6,003 | 657 | 5,004 | 2,009 | 1167/128 | `597da3b58986` |
| 33 | 6,009 | 657 | 5,012 | 4,002 | 3535/384 | `c55b866305cc` |
| 44 | 6,004 | 661 | 5,008 | 6,004 | 3515/384 | `13aad4279cb8` |
| 55 | 6,009 | 659 | 5,012 | 6,009 | 1751/192 | `09ddfd29a6fa` |

五个种子的四个验证点齐全，恢复和推理 checkpoint 均已核验。共记录 30,026 次正常交互、3,285 个认证训练 episode 和 25,040 次梯度更新。实际公开状态访问中，1,983 / 33,311 次判为 `UNRESOLVED`，约占 5.95%。五个选中点的验证平均成本为 9.136，种子间样本标准差为 0.046。完整路径和哈希可在快照中复核。[训练及 checkpoint 清单](workspace_snapshot.json)

2026-11-30 08:51 GMT，暂停请求中的八个 `Lookahead2` episode 均已认证写盘，全部验证 worker 已退出。最终账本保存 2,817 / 6,528 条认证结果，其中 Lookahead2 为 161 / 384。12 个 profile 均有账本。补全验证基线后，才能选定最强非学习对照并验收 G08。[本地停机记录](../artifacts/m8/operations/20261130T081033Z/stop_report.json)

八种策略共有 161 个任务具备完整配对结果，Random 每个任务保留十次重复。在这个子集上，Lookahead2 和 Expected1 的平均成本分别为 8.6708 和 8.8137。按每条缺失结果可能使用 0–10 次查询计算，两种策略的全验证集成本分别落在 [3.6354, 9.4427] 和 [3.8177, 9.4948]。区间重叠，现有结果无法确定全验证集最强策略。还需完成 3,711 条计划记录，其中 223 条是 Lookahead2。[本地配对范围核查](../artifacts/m8/operations/20261130T081033Z/partial_validation_audit.json)

## M9 评测和统计

```powershell
$PlotPy = '.venv/Scripts/python.exe'
& $Py -B task_extention/tools/m9_evaluation.py references --workers 2
& $Py -B task_extention/tools/m9_evaluation.py external --workers 3
& $Py -B task_extention/tools/m9_evaluation.py main --workers 4
& $Py -B task_extention/tools/record_gate.py G09 --script task_extention/tools/m9_math.py --script task_extention/tools/m9_report.py all --plot-python $PlotPy --pytest task_extention/tests
```

精确参考与保守主任务按各自协议汇报。评估前验证推理 checkpoint 的 SHA-256、维度、容差、认证器和 G08 验证任务库。分块的日志保留任务、重复次数、实际成本、未判定状态、证书和故障。报告先在每个任务上汇总随机策略的十次重复，再以冻结任务权重汇总成本及分位数。主实验按边际 profile 做配对聚类 bootstrap，外部任务逐来源报告描述性配对结果。

正式评测记下公开状态认证、区间和规则 LP 缓存命中与未命中、认证器 LP 请求和实际分支节点，并单独计量离线诊断耗时。规则 LP 求解和认证器 LP 请求可能重叠，报告保留各自计数。早期精确参考的原始日志提供在线时间和查询数。

本工作区根目录的 `.venv` 提供 Matplotlib 3.11.2。其他环境可通过 `--plot-python` 指定可导入 Matplotlib 的 Python。G09 同时生成统计 JSON、`metrics.csv` 和 `paired.png`，门禁记录文件哈希。

### 下一步评测范围

E0 数学回归已核验。E1 的 R3 与 Hidden Triple 共完成 208 次 episode，重放 735 份证书引用。正式任务数从 G07 冻结清单读取。每个任务计划运行五个 DQN 种子、Random 十次，以及其余七个非学习基线各一次。

| G08 后执行的范围 | 任务数 | 计划 episode |
| --- | ---: | ---: |
| `test-id` | 384 | 8,448 |
| `test-conditional` | 384 | 8,448 |
| `test-ood` | 256 | 5,632 |
| `external-test` | 20 | 440 |
| 合计 | 1,044 | 22,968 |

正式运行以通过 G08 为入口。三个内部 split 使用冻结的最强验证基线与 Expected1 进行配对比较，外部评测报告逐来源的描述性结果。
