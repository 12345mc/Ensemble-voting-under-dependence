# 自适应成对查询 RL V1

通过查询既有分类器的成对正确性矩，尽量用少量查询获得可认证的稳健集成权重。本扩展的 [实施计划](IMPLEMENTATION_PLAN.md) 和 [架构](ARCHITECTURE.md) 记录算法与验收契约。当前阶段见 [实施进度](docs/progress.md)。

## 本地环境

从仓库根目录执行。使用 Python 3.12，在扩展目录创建隔离环境。已验证版本见 `requirements.lock`。

```powershell
py -3.12 -m venv task_extention/.venv
$env:PYTHONDONTWRITEBYTECODE = '1'
task_extention/.venv/Scripts/python.exe -m pip install -r task_extention/requirements.lock
task_extention/.venv/Scripts/python.exe -m pip install --no-deps -e ./task_extention
task_extention/.venv/Scripts/python.exe -m pytest task_extention/tests
```

锁文件面向本地 Windows x64 和 CUDA 13.2 PyTorch wheel。数学环境可使用 `pip install -e "./task_extention[dev]"`。
