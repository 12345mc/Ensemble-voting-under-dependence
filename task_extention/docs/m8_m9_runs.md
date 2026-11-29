# M8 和 M9 运行记录

正式任务沿用 G07 的五模型 `conservative-R` 配置。训练和基线选型只访问冻结的 train 和 validation，真实外部任务库和三个主测试分割在 G08 冻结后才开放给评估工具。[G07 运行协议](protocol_g07.md)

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

训练与非学习基线验证可用各自终端并行运行。验证完成后才冻结。每个训练尝试预算为五小时，验证基线每个边际 profile 的尝试预算为八小时。预算从 episode 边界检查，正在执行的单个 episode 仍会完成。再次运行时，训练从相容的 checkpoint 恢复，验证基线沿用已记录的 profile 和 episode。每个训练尝试和每次验证使用独立日志。

在八个验证运行上比较四个预注册配置。每种配置汇总种子 11 和 22 的最早最优 checkpoint，均值并列时依次按隐藏层宽度和学习率排序。获选配置沿用两个搜索种子的已完成模型，并追加其余三个正式种子。非学习策略在同一验证任务库上比较，选择完整认证的最低加权均值，并列时按策略 ID 排序。验证曲线、检查点哈希和原日志哈希写入 G08 证据。

## M9 评测和统计

```powershell
& $Py -B task_extention/tools/m9_evaluation.py references --workers 2
& $Py -B task_extention/tools/m9_evaluation.py external --workers 3
& $Py -B task_extention/tools/m9_evaluation.py main --workers 4
& $Py -B task_extention/tools/record_gate.py G09 --script task_extention/tools/m9_math.py --script task_extention/tools/m9_report.py all --pytest task_extention/tests
```

精确参考与保守主任务按各自协议汇报。评估前验证推理 checkpoint 的 SHA-256、维度、容差、认证器和 G08 验证任务库。分块的日志保留任务、重复次数、实际成本、未判定状态、证书和故障。报告先在每个任务上汇总随机策略的十次重复，再做配对差和边际 profile 聚类 bootstrap。外部任务逐来源报告描述性配对结果。
