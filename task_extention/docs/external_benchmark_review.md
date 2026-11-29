# 外部 Benchmark 调查

2026-11-29 · M0 元数据调查。候选按来源、许可、二元标签和能否在同一留出样本获得五个模型的正确性向量判断。正式获取、版本冻结、划分和评测属于后续阶段。

| 候选 | 公开来源和版本 | 接入判断 |
| --- | --- | --- |
| German Credit | UCI 144，1994 年捐赠版，DOI 10.24432/C5NC77，CC BY 4.0。OpenML 31 v1，ARFF 标签 `class`，元数据提供下载 URL 和 MD5 | X3 首选候选。1000 行，标签为 good/bad，混合类别和数值输入。采用 UCI 许可和出处，保留行 ID，预处理在训练折内拟合。原信用成本用于原数据任务，本项目采用 R 协议的单位查询成本。[UCI](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) · [OpenML 元数据](https://www.openml.org/api/v1/json/data/31) |
| Breast Cancer Wisconsin (Original) | UCI 15，1992 年捐赠，CC BY 4.0。OpenML 15 v1，ARFF 转换版移除了样本编号 | X3 可接入候选。699 行，良性或恶性，含缺失和时间分组。优先 UCI 原版，保留原编号用于分组隔离，并核验是否应采用时序划分。[UCI](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original) · [OpenML 元数据](https://www.openml.org/api/v1/json/data/15) |
| Pima Indians Diabetes | OpenML 37 v1，ARFF，原始来源于 OpenML 元数据列明 | X3 候选。768 行，二元标签，八项数值属性。原始许可及重复实体隔离待核实，选择待定。[OpenML 元数据](https://www.openml.org/api/v1/json/data/37) |

检索了成对矩查询、稳健集成及自适应投票。已阅候选采用意见轮询、众包投票或成对判断等任务，未核实到可直接复用的 X1 任务库。主动特征获取可作 X4 算法参考，任务的动作和代价定义不同。[自适应意见轮询](https://cs.uwaterloo.ca/~a23gao/papers/adaptivepolling-AIW12.pdf) · [主动特征获取论文](https://arxiv.org/abs/1711.07364)

接入时统一从共同留出预测和标签构造五列正确性表、计数法则及有理数边际和二阶矩。选择与预处理在查看策略成绩前冻结。当前取得的是公开元数据。

## M5 来源与工程验收

真实数据使用 UCI 发布的 German Credit 原始符号版及 Wisconsin Diagnostic 原版，均有 CC BY 4.0 授权。Diagnostic 数据集提供独立样本 ID、完整数值字段及二元诊断标签。采用 Diagnostic 版免除 Original 版的重复患者与时间分组不确定性。German Credit 原始文件无实体字段，使用行号并检查重复特征行。OpenML 37 已下载，MD5 匹配发布元数据，原始许可和实体隔离仍缺少可核验材料，因此排除在任务库之外。[German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) · [Wisconsin Diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) · [OpenML 37 元数据](https://www.openml.org/api/v1/json/data/37)

每源使用十个预先指定的分层 70/30 划分和五种固定分类器。样本 ID 和类别标签均排除在特征之外。所有预处理在训练行上拟合，五列正确性使用同一组留出行。每个任务从 32 项整数计数恢复有理数 law，并与直接行计数交叉验证。各源的重复矩任务按共同置换去重并保留权重。最终 20 个任务全部保留，按源各十个。外部统计以源为单位解释，证书适用于有限留出经验分布。[冻结配置](../configs/external_openml.json) · [来源与任务库清单](../artifacts/verification/G05/reference.json)

PairBench 的五模型 Hidden Triple 作为独立开发 fixture 接入。宿主根据 law 重建 Profile ID 和 TaskBank ID，并保留原 PairBench ID。理论参考沿用已验证的 Hidden Triple 认证协议，只适用于这个有标签位置的均匀先验。合成 fixture 的策略和证书可以在工程验收中运行。真实数据策略比较留到 M9。
