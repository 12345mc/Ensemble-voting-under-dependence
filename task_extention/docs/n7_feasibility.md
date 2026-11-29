# 七模型适用性

当前主实验适用于五模型，R3 为单独的三模型精确基准。七模型 Hidden Triple 可独立复现。PairBench 的 `b3_hidden_7` 冻结任务库通过验证，含 35 个标号位置。仓库附带的 C++ 动态规划在两种规模下给出以下精确有限先验结果。

| 模型数 | 可能查询边 | 联合状态数 | 自适应均值 | 最优固定顺序均值 |
| --- | ---: | ---: | ---: | ---: |
| 5 | 10 | 32 | 51/10 | 38/5 |
| 7 | 21 | 128 | 8 | 73/5 |

这组结果适用于均匀 Hidden Triple 先验及其结构停止证明。七模型的一般 `A(Q)` 和通用证书仍缺少验收。宿主的 `EdgeIndex`、规则目录和 checkpoint schema 只接受现有尺寸。单独放开维度会缺失完整规则集合，无法保证求解器返回全体加权规则上的最优值，也无法验证停止上界。

B2 的固定多数规则 Moment LP 已在七模型上复跑通过。PairBench 的 B2 诊断样例在已知边数 0、6、21 时，准确率区间宽度分别约为 0.5250、0.5023 和 0.3810。该能力可以复用于七模型矩系统的回归验证。

将一般协议扩大到七模型需要实现并独立核验完整规则搜索或等价的外层优化。满查询的 Moment LP 从 32 列、16 个等式变为 128 列、29 个等式。仅边子集的数量便从 `2^10` 增至 `2^21`。还需分别核验端点和析取认证、外部任务适配、21 动作掩码与图网络等变性，最后测量独立七模型 pilot 的吞吐与未判定率。任何五模型 checkpoint 的跨尺寸推理都需要新的七模型观察与动作契约，并应作为单独协议评估。

复核命令从仓库根目录执行。

```powershell
$Py = 'task_extention/.venv/Scripts/python.exe'
& $Py -B -m pairbench validate task_extention/source/rl_benchmark_suite/pairbench/fixtures/b3_hidden_7
g++ -O3 -std=c++17 task_extention/source/rl_benchmark_suite/tools/hidden_triple_benchmark_dp.cpp -o task_extention/.cache/hidden-triple-n57.exe
& task_extention/.cache/hidden-triple-n57.exe
& $Py -B task_extention/source/rl_benchmark_suite/tools/check_legacy.py .
```
