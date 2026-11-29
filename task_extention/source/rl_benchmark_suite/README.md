# PairBench External — 鲁棒集成投票外部 Benchmark Suite

**版本 1.0.0｜Python ≥ 3.10｜n = 5, 7**

这是面向 `task_extention/rl_query` 的外部任务包。含 B0–B8 及 B3+B4 混合任务，共 38 个可注册配置、252 个冻结样例、可复现动态生成器、精确有理数任务格式、数据分割工具、结构认证插件、离线评价函数及测试。它不实现或替换 RL 训练器、通用 A(Q) Solver、一般最优性认证器。接入契约依据 `ARCHITECTURE(1).md` §5–§11。

## 1. 快速使用（无需宿主项目）

解压 ZIP 后进入 `rl_benchmark_suite/`。核心仅使用 Python 标准库，无网络依赖。可直接在此目录执行：

```bash
python -m pairbench list
python -m unittest discover -s tests -v
python -m pairbench validate pairbench/fixtures/b3_hidden_7
python -m pairbench generate b3_hidden_7 --split fixture --config '{"static":true}' --out ./generated/hidden7_fixture
python -m pairbench generate b7_heterogeneous_5 --split train --seed 11 --config '{"count":16,"variant":"weak"}' --out ./generated/weak5
python -m pairbench mixed-suite --n 5 --out ./generated/mixed5
python -m pairbench mixed-suite --n 7 --out ./generated/mixed7
```

输出路径必须尚不存在；不会覆盖旧 bank。`mixed-suite` 默认运行小型六分割 smoke（每 split 16 个），加 `--full` 生成 V1 初始规模（256/1536/384/384/384/256）；正式全量生成后仍须用宿主 Solver 做 pilot 预检。Windows PowerShell/命令行的 JSON 引号转义可能不同，也可直接调用 Python API。可选安装：`python -m pip install -e .`（需要本地 setuptools ≥61；若无联网或未安装构建依赖，直接执行上述命令即可）。

## 2. 静态与动态实例

静态文件位于 `pairbench/fixtures/<benchmark_id>/manifest.json`、`tasks.jsonl`。每条任务包含 2^n 个精确 `law`、派生 p/q、私有诊断 metadata 与显式先验概率。fixture 是冻结诊断集合，不是独立训练/测试分割。`invalid_histories.json` 专用于 B0 非法公开状态测试，不是合法 TaskSpec。

```python
from pairbench import Benchmark, QueryOracle
b = Benchmark('b3_hidden_5')
print(b.spec())
static = b.build_bank('fixture', seed=0, config={'static': True})
dynamic = b.build_bank('train', seed=11, config={})
assert b.validate(dynamic).valid
# 仅 runner/env 内部持有 oracle，不传给 policy
oracle = QueryOracle(dynamic.tasks[0])
print(oracle.marginals(), oracle.query((0, 1)))
```

### 2.1 配置目录

`_5` / `_7` 后缀为规模；`b2_width7` 和 `b6_duplicate` 仅七模型。默认 epsilon=1/100，查询成本=1。完整检测目的、参考值与边界见 `docs/DESIGN.md`。

| ID 主干 | 动态配置（JSON） | 静态样例 |
|---|---|---|
| b0_validity | `count`, `shuffle`, `variant`=a0/perfect/random/nested, 可选 `p` | 四类合法任务；另附非法历史 |
| b1_synergy, b1_general | `count`, `shuffle` | product 主例；n7 受控/一般 |
| b2_decision | `count`, `shuffle` | 宽度最优与三角形对照 |
| b2_width7 | `count`, `shuffle`, `lambda` | 0.35 混合路径七模型 |
| b3_hidden, b3_biased, b3_shift | `{}` | 全部带编号位置、各自显式先验 |
| b3_near_miss | `count`, `shuffle`, `variant`=exact/near_miss | 同 p 同位置、仅一条边不同的一对 |
| b4_redundancy | `{}` | 同边际完全冗余（仅一个不同矩实例） |
| b4_heterogeneous | `count`, `shuffle`, `p` | 异质嵌套 |
| b5_threshold, b5_general | `count`, `shuffle`, `lambda` | 临界网格 / 一般扫描 |
| b5_local | `count`, `shuffle`, `p`, `k`, `lambda` | 混合路径加局部扰动 |
| b6_nonuniform, b6_duplicate, b6_perturbed | `count`, `shuffle` | Star、复制、混合扰动 |
| b7_heterogeneous | `count`, `shuffle`, `variant`=strong/weak/redundant/competing, `p`, `k` | 同边际四类结构 |
| b8_mixed | `profile_count`, `per_profile`, `base_seed`, `exclude_keys`, `shuffle` | 1 profile × F1–F4 |
| b34_mixed | `{}` | 隐藏三元组与同边际冗余各占总先验 1/2 |

通用 `count` 默认 8；`shuffle` 默认 true；精确参数 `p`、`lambda` 用有理数字符串，例如 `"1/31"`，不使用 JSON 浮点。原子生成器要求 p 落在 120 原子网格且互补组错误率和 ≤1。有限支持的任务生成器可能穷尽，例如固定编号且固定 λ 时只能得到一个同值实例；这时将 `count` 改为 1。`b3_hidden` 等动态构造枚举完整支持而非随机截取；先验由配置确定，seed 不改变均匀支持。`b3_shift` 在 train/validation 偏向节点 0,1，其余 split 偏向末两节点。两种先验共用完整位置支持，因此用于已知有限结构的先验偏移测试，不宣称未见实例泛化。

B8 使用 `mixed-suite` 统一生成/去重最方便。手工分割时同一 `base_seed` 固定 profile 池，`test-conditional` 需要传入已生成 train 等 bank 的 `canonical_key` 作为 `exclude_keys`，最终运行 `python -m pairbench audit <bank目录1> <bank目录2> ...`。有限理论任务和仅编号置换的 B1/B2/B6 fixture 不适用 B8 的跨 split 等价类去重；它们是回归/能力诊断，不能当作独立泛化数据。

## 3. 与宿主项目接入

### 3.1 放置与显式注册

可把完整外部包放在仓库 `task_extention/external/pairbench_suite/`，从宿主可导入的位置安装；不修改 `task_b2/`。架构文档给出的宿主 `rl_query` 模块是接口设计，不存在于所提供的旧项目 ZIP。因此以下接入示例需要宿主已实现该接口。

在 `rl_query.cli` 的 composition root（或宿主统一 registry 构造函数）添加：

```python
from rl_query.benchmarks.api import BenchmarkSpec, ReferenceSpec
from rl_query.tasks.schema import TaskSpec, TaskBank
from pairbench import HostTypes, register_external

# registry 是宿主现有 BenchmarkRegistry 对象
host = HostTypes(BenchmarkSpec, ReferenceSpec, TaskSpec, TaskBank)
register_external(registry, host, supported_n=(5,), benchmark_ids=[
    'b0_validity_5', 'b3_hidden_5', 'b8_mixed_5'
])
# 宿主实现并验证 7-model capability 后才能显式加入 n=7：
# register_external(registry, host, supported_n=(7,), benchmark_ids=['b3_hidden_7'])
```

`HostTypes` 使用宿主 dataclass 的已规定字段构造真实对象，避免宿主对外部同名 dataclass 的 `isinstance` 失败。宿主 `ValidationReport` 字段未在架构冻结；可传 `validation_factory=lambda report: ...` 转换。若宿主接受结构协议，不需转换即可 `pairbench.register_all(registry)`；默认优先使用 `register_external` 的 n guard。不要在策略模块注册或读取完整 bank。

### 3.2 Runner 接线

宿主用 `registry.get(benchmark_id)` → `spec()` → `build_bank(split, seed=..., config=...)` → `validate(bank)`。将 `TaskBank` 交给原 runner，按 `probabilities` 抽取/加权评价；创建宿主 `QueryOracle` 与 `PairQueryEnv`，策略只见 `PolicyInput`，不见 metadata、law、q_E、reference。有限 prior 专家仅获得经授权的候选 bank（不含当前实际抽中的 ID）。原 `rl_query.cli` 的 generate/benchmark/train 参数以宿主最终实现为准；本包不注册或冒充宿主 CLI 子命令。

建议宿主 config 显式记录 `benchmark_id`, `n`, `cert_epsilon`, `query_cost`, `certificate_profile`, `protocol`, `solver_scope`, `cert_mode`。例如 B3 n5 认证设为 `hidden_proof`, `exact`, epsilon `1/100`；B4 设 `redundancy_proof`；B3+B4 设 `structural_proof`；B1、B2、B5 的 budget 任务分别运行固定 B，不把达成增益当作认证 PASS。

### 3.3 结构认证插件

`pairbench.proofs.check(p, observed, verified_lower, epsilon, profile)` 只读公开信息，返回 PASS/CONTINUE/UNRESOLVED、可靠 U 界和可重放的数学见证。适用 `hidden_proof`、`redundancy_proof`、`structural_proof`；超适用域交给宿主 general certifier，不读取真值。它信任传入的可行公开状态及宿主对当前实际返回权重的已验证 lower，不能代替可行性检查或 RobustSolver。

`pairbench.adapter.StructuralCertifierBridge` 可装配宿主 `CertificationResult`、`SolverStats` 与 proof store：

```python
from pairbench.adapter import StructuralCertifierBridge
# fallback: 宿主 general certifier；persist: (state, robust, epsilon, profile, result)->proof_ref
certifier = StructuralCertifierBridge(
    'redundancy_proof', fallback, CertificationResult, persist, SolverStats
)
```

`SolverStats` 在宿主若要求构造参数，则传零计数工厂而非直接类。保存 proof evidence 后由宿主 verifier 调用 `pairbench.proofs.verify(...)`，同时验证实际权重 lower 的证据和 state feasibility。未判定走 fallback；禁止直接将 UNRESOLVED 当必要继续。在标准 B3 中终点三角等权必须由求解器返回并验证 lower=1；B4 可返回最佳单模型 lower=3/4。n7 的结构停止成本可独立精确验证，但 n7 每步的一般 V(Q) 和通用权重求解仍需宿主实现。精确 R 模式的 host guard 不能绕过。

### 3.4 离线评价接线

`pairbench.evaluation.TracePoint` 读取宿主已验证的 `lower`、可选精确 `V(Q)`、可靠 `u_upper`、cert status、查询边。首条为 reset（edge=None）；末条后不得再查询（认证协议）。`episode_metrics(task, points, status=..., protocol=..., full_value=..., full_odd_value=..., budget=...)` 提供首次增益、目标子图完成、成本、实际 gap、认证上界差距、完整信息增益恢复率等。`full_value/full_odd_value` 由离线 evaluator 计算，不进 policy；缺失精确值时不伪造。`aggregate(rows, bank.probabilities, reference=...)` 要求每个任务一个已汇总结果，认证失败时总体成功认证均值和 regret 为空。多 seed 先按任务汇总或由宿主报告；DP regret 仅同先验、同容差、同协议。B2 宽度值由宿主固定规则 LP / Two-copy LP 单独计算。

## 4. 验证与复现

```bash
python -m unittest discover -s tests -v
# g++ 可选：精确 DP 复算 n=5,7
# Linux/macOS shell
 g++ -O3 -std=c++17 tools/hidden_triple_benchmark_dp.cpp -o /tmp/htdp
 /tmp/htdp
# 可选 NumPy + SciPy + 原项目（目录或 ZIP）；只读复用旧 Solver
PYTHONPATH=. python tools/check_legacy.py /path/to/Ensemble-voting-under-dependence.zip
# 重生成全部静态样例到新目录
PYTHONPATH=. python tools/build_fixtures.py ./new_fixtures
```

预期 DP：`5 adaptive sum=51 over 10 fixed sum=76 over 10`，`7 adaptive sum=280 over 35 fixed sum=511 over 35`。原 Solver 回归：163/200、4/5、37/38、临界 4/5；宽度 7/15、1/2；七模型实际宽度 .525、.502333…、.381041666…。

## 5. 文件与实施边界

- `docs/DESIGN.md`：逐 benchmark 构造、检测、数学依据、接入与未完成边界。
- `docs/WORKLOG.md`：实施日志、实际测试与变更。`docs/SOURCES.json` 保存原材料 SHA-256。
- `pairbench/`：独立可运行外部包；fixtures 随包分发。
- `tests/` 与 `tools/`：数据、公开证据、接入模拟与原 Solver 回归工具。

已验证的数据及专用证明不等同于一般七模型全局 A(Q) Solver 或认证器已实现。原项目 ZIP 未提供新宿主 `task_extention/rl_query` 代码，所以实际宿主训练集成尚未执行；采用严格的结构接口转换和模拟验证。联网检索在本环境不可用，文献调查为离线核查；不宣称取得最新论文结论。正式训练前必须完成宿主 solver/certifier、全量 pilot、冻结数据集、策略对照及精确/保守协议隔离。
