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
