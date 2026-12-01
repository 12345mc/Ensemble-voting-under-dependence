# 工作流与实施日志

本日志记录本次实际完成的阶段及验证边界；不将设计或预期结果写成实际实验。版本 1.0.0。

| 阶段 | 行动 | 实际结果 |
|---|---|---|
| P1 调查 | 读 ARCHITECTURE §5/7/8/11、V1 §5.3–5.4、两份报告、旧 ZIP 接口及既有 C++ DP | 明确外部 package 边界、精确 law、有限先验、注册协议、一般 n7 缺口。Web 工具禁用，未执行在线搜索 |
| P2 设计 | 逐项映射 B0–B8、n5/n7、静态及动态任务、指标 | 38 个配置；区分 budget/regression/certification；保留 controlled/general；增加 B3+B4 混合 |
| P3 实现 | 编写 core/laws/benchmarks/storage/adapter/proofs/evaluation/CLI | 精确概率、MSB、0-based、完整先验、结构认证三值、host types、外部文件校验均已编码 |
| P4 构造 | 生成全套 fixture；为 B3 near miss 对齐相同隐藏位置；B7 competing 构造真实双互补组；B5 local 用同边际混合扰动 | 38 bank，252 tasks；非法公开历史单列；动态生成器与 fixture 共用 law 实现 |
| P5 验证 | 执行 unittest、C++ DP、旧 Solver 精确与数值回归、混合分割 CLI | 8 组测试通过；51/10、76/10、280/35、511/35；旧证书及宽度与报告吻合 |
| P6 交付 | README、DESIGN、WORKLOG、源文件哈希、测试输出、ZIP | 完整外部生成/接入包，README 独立副本；不复制旧项目、不替换原结果 |

## 设计变更及原因

1. 旧架构 V1 只允许 n=3/5 完整求解，本次用户限定 n=5/7。外部生成器支持两种规模，host 注册默认 n=5，n7 必须显式开启并按 solver 能力选择基准。没有放宽精确认证要求。
2. 原 B2 七模型宽度对照仅有固定规则实际区间结果；分离 `b2_decision_7` 的受控五有效节点 D_Q 与 `b2_width7_7` 的七节点实际宽度，避免混用。原 B5 阈值仅适用于指定三角。B6 duplicate 只继承完整 V，不能直接继承最佳等权子集结论。
3. 受控恒错节点是原始题面允许的退化边际；不把无信息节点当作一般 n7 任务。所有复杂/扰动任务保留待求解标签。
4. F1–F4 使用标准库 RNG，精确分布生成不依赖宿主；同 seed 在本包版本下重放。有限先验任务动态枚举全部位置，不将编号变换错当新信息实例。一般任务分割通过完整矩共同置换键去重。
5. B3 biased 的权重、B5 local 的混合强度、B7 competing 的两组构造及 B8 profile 分配、CLI 小规模默认量属于新增工程选择。B8 OOD 初版只改变扰动强度，未声称覆盖全部 OOD 设定。
6. 认证适用域以公开历史检查，通用不可判定状态 fallback。旧架构没有冻结 ValidationReport/SolverStats 的完整构造字段，通过显式工厂注入；宿主接入未经过真实实现验证。

## 实际验证记录

- Python 3.13.5，NumPy 2.3.5、SciPy 1.17.0（只用于原 Solver 回归），C++17 g++ 编译通过。
- `python -m unittest discover -s tests -v`：8 tests, OK；每配置 static+dynamic 含子测试，约10秒。见 `UNIT_TEST_OUTPUT.txt`。
- `tools/build_fixtures.py`：全部38 bank，252 tasks；见 `FIXTURE_BUILD_OUTPUT.txt`。
- `g++ -O3 -std=c++17 tools/hidden_triple_benchmark_dp.cpp ...`：DP 输出见 `DP_OUTPUT.txt`。n5 平均自适应5.1、固定7.6；n7 平均自适应8、固定14.6。
- `tools/check_legacy.py <原ZIP>`：在临时目录读旧模块；81规则枚举，四项精确保证证书及宽度回归通过，见 `LEGACY_TEST_OUTPUT.txt`。宽度为 float 数值核对；精确权重保证检查旧 `all_lower_bounds_exactly_certified` 与 `exact_guarantee`。
- `python -m pairbench mixed-suite --n 7 --out <新临时目录>`：pilot/train/validation/test-id/test-conditional/test-ood 各16任务，audit 成功。五模型分割审计在 unittest 中通过。未运行 --full 或 256-task general solver pilot。

## 仍需宿主验证的事项

旧 ZIP 中无新增 `task_extention/rl_query` 实现，故未执行真实宿主 reset/step、策略、DQN、统一 general 认证、完整实验链。测试的是外部 API 与架构结构契约、公开证据与旧数学模块。宿主完成后须按 README 装配，核验 exact/conservative 语义及 proof verifier，运行 ARCHITECTURE §14 的真实集成和性能测试；一般 n7 权重优化/认证未交付。线上文献检索亦未执行。这些阻塞不影响静态样例、动态生成、manifest、外部注册桥、结构证明和独立测试的使用。
