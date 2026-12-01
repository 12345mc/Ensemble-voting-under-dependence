# task_RL

以仓库根目录为运行目录。R00 复用工作区已验证的本地 wheels，使用 Python 3.12 安装独立环境。

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$Python312 = (Get-Content task_extention/.venv/pyvenv.cfg | Where-Object { $_ -like 'executable = *' }) -replace '^executable = ', ''
& $Python312 -B -m venv task_RL/.venv
& task_RL/.venv/Scripts/python.exe -B -m pip install --no-index --find-links task_extention/.cache/wheels -r task_RL/requirements.lock
& task_RL/.venv/Scripts/python.exe -B task_RL/tools/audit_inputs.py --report '<third-version-pdf>'
```

资源审计将两个工作数据集和五份推理 checkpoint 拷贝进本轮产物，核对本地历史版本和全部输入哈希。旧目录只用作只读输入。R00 的资源清单和后续验收条件分别保存在 [资源清单](docs/source_manifest.json) 和 [实施计划](IMPLEMENTATION_PLAN.md)。

## R01 共同工作负载

先在同一组冻结训练任务上生成合法轨迹并比较 CPU worker。再依次运行数值检查、学习吞吐、固定轨迹队列、验证计时和测试。下列命令从仓库根目录执行。保留 `rollout.log` 的 UTC 起止时间和退出状态供门禁核对。

```powershell
$Py = 'task_RL/.venv/Scripts/python.exe'
$Log = 'task_RL/artifacts/verification/RG01/rollout.log'
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
"Started $([DateTimeOffset]::UtcNow.ToString('o'))" | Set-Content -Encoding utf8 $Log
& $Py -B -u task_RL/tools/profile_rollout.py --workers 1 2 4 8 2>&1 | ForEach-Object {
    "$_" | Add-Content -Encoding utf8 $Log
    "$_"
}
$Code = $LASTEXITCODE
"Finished $([DateTimeOffset]::UtcNow.ToString('o')) with exit $Code" | Add-Content -Encoding utf8 $Log
if ($Code -eq 0) { & $Py -B -u task_RL/tools/run_r01_profiles.py }
```

## R02 训练

R01 通过后，使用 `prepare_coverage.py` 导出只含任务 ID 和权重的验证索引。运行 `replay_old_n5.py` 和 `profile_r02_resources.py` 时，将带 UTC 起止时间和退出状态的日志分别保存为 `artifacts/verification/RG02/legacy-replay.log` 和 `resources.log`。R02 编排器校验这两份结果后按顺序运行四个试验。

```powershell
$Py = 'task_RL/.venv/Scripts/python.exe'
& $Py -B -u task_RL/tools/prepare_coverage.py
& $Py -B -u task_RL/tools/run_r02.py
```

单个试验可通过 `task_RL/tools/train_coverage.py --variant coverage --seed 11` 恢复。恢复要求同一代码、架构、数据和训练设置。运行目录的 `status.json` 提供已提交的波次计数；对应的 `last.pt` 绑定回合账本前缀。

## R03 混合经验

R02 通过后，`build_offline.py` 将已核验的训练路径构造成固定分片，`verify_offline.py` 复查数据并独立重放。将命令实际起止 UTC 和退出状态分别记入 `build-offline.log` 和 `verify-offline.log`。保持单 CUDA 学习器时，可由 `run_r03.py --resume` 顺序运行缺失试验并录入验收。已有独立批次运行时，待其写盘后用 `run_r03.py` 收集验收。

```powershell
$Py = 'task_RL/.venv/Scripts/python.exe'
& $Py -B -u task_RL/tools/run_r03.py
```

## R04 等预算消融

R03 通过后，从已经核验的训练分片构造连续轨迹。训练入口按预设的顺序完成两个种子的每个候选，随各组的完整验证更新选型。同一入口可恢复已有训练，恢复校验包含代码、预算、分片和候选配置的哈希。

```powershell
$Py = 'task_RL/.venv/Scripts/python.exe'
& $Py -B -u task_RL/tools/build_ablation_data.py
& $Py -B -m pytest -c task_RL/pyproject.toml -p no:cacheprovider task_RL/tests
& $Py -B -u task_RL/tools/train_ablation.py
& $Py -B -u task_RL/tools/verify_ablation.py
& $Py -B task_RL/tools/accept_ablation.py
```

依次执行并核对各条命令的退出状态。前四条分别保存为 `artifacts/verification/RG04` 下的 `build-data.log`、`tests.log`、`train.log`、`verify.log`，首行为 `Started <UTC>`，末行为 `Finished <UTC> with exit 0`。验收脚本校验日志及实测记录后写入门禁文件。候选预算、结果和性能采样分别见[配置](configs/n5/ablation.json)、[实验报告](docs/n5_report.md)和[性能记录](docs/gpu_profile.md)。

CUDA 计算空闲时可运行 `& $Py -B -u task_RL/tools/profile_r04_concurrency.py`，对已完成的 A3 两种子执行并发基准。它从原检查点恢复，基准结果另存于 `artifacts/verification/RG04/gpu-concurrency-profile.json`。

## R05 正式训练和独立评估

正式训练用 `task_RL/tools/train_n5_final.py`。`--smoke` 使用分开的运行目录和小预算。已有正式 checkpoint 时，可用 `task_RL/tools/run_n5_parallel.py` 在同一 CUDA 进程中恢复多个种子，训练与验证由隔离的 CPU 进程池执行。恢复时核对检查点身份并验证回合账本的已提交前缀。由调度状态记录各正式种子的累计预算。

五个种子全部正常结束后，运行 `powershell -NoProfile -ExecutionPolicy Bypass -File task_RL/tools/run_r05_checks.ps1`。它依次复核训练、运行验证集评估冒烟、冻结 10 个模型，随后且只在冻结成功后启动独立评估和统计。若评估中断，可从 `-From evaluate` 恢复，也可用 `-EvaluationWorkers` 调整 CPU 并发。填写实测报告后执行 `task_RL/tools/accept_n5.py` 写入 RG05。[预算和选型](configs/n5/formal.json) · [进展记录](docs/progress.md)

## R06–R08 结构训练与迁移

从仓库根目录运行以下命令。R07 需要 RG06 通过，R08 需要 RG07 通过。以相同参数重新运行会从本地 `task_RL/artifacts/runs/structural/` 中的检查点继续。CUDA 训练按模型数量分桶，正式评估在 CPU 上逐回合重跑。

```powershell
$Py = 'task_RL/.venv/Scripts/python.exe'
& $Py -B -u task_RL/tools/verify_structural.py
& $Py -B -u task_RL/tools/train_structural.py pretrain direct transfer --seeds 11 22 33 44 55
& $Py -B -u task_RL/tools/verify_structural_training.py r07
& $Py -B -u task_RL/tools/train_structural.py mixed --seeds 11 22 33 44 55
& $Py -B -u task_RL/tools/train_structural.py biased structural --seeds 11 22
& $Py -B -u task_RL/tools/verify_structural_training.py r08
& $Py -B -u task_RL/tools/probe_general7.py
```

各分组的初始化权重、查询与更新预算、逐位置结果和数学适用域见 [七模型报告](docs/n7_report.md)。

## R09 最终报告与复现

最终入口为 [项目报告](docs/project_report_RL2.md) 和 [机器可读结果](artifacts/evaluation/summary.json)。逐任务成本、训练曲线和模型／数据清单位于 `artifacts/verification/RG09/`。已冻权重、R05 证明数据库和轨迹账本使用清单所列的本地路径。

从仓库根目录运行以下命令可复做相应检查。A5-C 的逐回合主分析敏感性检查使用六个 CPU 进程，同批重放和结构重放核对原结果。整树复查只读扫描旧目录。

```powershell
$Py = 'task_RL/.venv/Scripts/python.exe'
& $Py -B -u task_RL/tools/audit_final_legacy.py
& $Py -B -u task_RL/tools/replay_final.py a5
& $Py -B -u task_RL/tools/replay_final.py a5-singleton
& $Py -B -u task_RL/tools/replay_final.py structural
& $Py -B -u task_RL/tools/profile_final_cuda.py
& $Py -B -m pytest -c task_RL/pyproject.toml -p no:cacheprovider task_RL/tests
& $Py -B -u task_RL/tools/summarize_final.py
```

如需重新签发门禁，将单元测试输出连同 `Started <UTC>` 和 `Finished <UTC> with exit 0` 保存为 `artifacts/verification/RG09/tests.log`，再执行 `& $Py -B -u task_RL/tools/accept_final.py`。
