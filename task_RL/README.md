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
