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

## 内部基准

```powershell
$Py = 'task_extention/.venv/Scripts/python.exe'
& $Py -B -m rl_query.cli list-benchmarks
& $Py -B -m rl_query.cli list-policies
& $Py -B -m rl_query.cli generate --config task_extention/configs/general5_pilot.json
& $Py -B -m rl_query.cli benchmark --config task_extention/configs/r3.json --policies finite_dp,optimal_fixed
& $Py -B -m rl_query.cli benchmark --config task_extention/configs/hidden_triple.json --policies finite_dp,optimal_fixed
& $Py -B -m rl_query.cli verify-run --run <run_id>
```

基准命令为每次比较创建独立运行目录，保存逐任务成本、实际查询、公开规划开销、内容寻址证书和配置。有限先验对照还保存 Bellman 表和静态查询顺序表。理论基准的逐任务记录可从 [G04 证据](artifacts/verification/G04/reference.json) 找到。

## 外部基准

```powershell
$Py = 'task_extention/.venv/Scripts/python.exe'
& $Py -m pip install --no-deps -e ./task_extention/source/rl_benchmark_suite
& $Py -B -m rl_query.cli external fetch --config task_extention/configs/external_openml.json
& $Py -B -m rl_query.cli external verify --offline --config task_extention/configs/external_openml.json
& $Py -B -m rl_query.cli generate --config task_extention/configs/external_openml.json
& $Py -B -m rl_query.cli benchmark --config task_extention/configs/pairbench_hidden_fixture.json --policies random,strong3
```

真实数据的来源、版本、版权和冻结任务库见 [G05 证据](artifacts/verification/G05/reference.json)。正式外部比较使用 M8 冻结的 checkpoint，安排在 M9。

R3 与 Hidden Triple 的有限先验对照使用同一公开认证规则。普通基线使用公开历史和独立生成的预测样本。一般五模型的保守认证 smoke 单独记录，正式任务规模和认证吞吐在后续 pilot 验收。
