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
