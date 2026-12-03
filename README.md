# Ensemble Voting under Dependence

DSAA2011 · Fall 2026 · Task B, Project 2 · Group 09

知道每个分类器的准确率，能给多数票的准确率怎样的保证？如果可以逐对查询两个分类器同时正确的概率，又要查多少对，才能让所选权重的准确率保证距查全所有模型对时的最优保证至多给定容差？

[已提交的课程 ZIP](submission/dist/09_taskB-project2.zip) · [英文论文](submission/dist/report_09_taskB-project2.pdf) · [中文论文](output/pdf/report_09_taskB-project2_zh.pdf) · [现场演示 PDF（43 页）](submission/dist/presentation_09_taskB-project2.pdf)

## From the paper to the experiments · 论文自引与实验

**Looking up a citation?** The [index for references 12–17](references/README.md#项目实验记录) pairs each source at the exact Git commit cited in the paper with the corresponding file in the course submission. References 12–13 cover development and pilot runs, 14 the frozen five-classifier evaluation, 15 the hidden-triple search, 16 the certification solver, and 17 the seven-classifier transfer study.

| To check a result | Open the evidence | Recompute it |
| --- | --- | --- |
| Five classifiers, fixed marginals: query strategies on familiar and held-out families | [Experiment protocol and saved inputs](task_b2/research_extension/heldout_queries/实验说明.txt) | `python submission/reproduce.py --mode queries` |
| Ref. 14: paired comparison of two Graph Double DQN policies on 384 five-classifier tasks | [Query costs by task and seed](task_b2/research_extension/graph_results/n5-costs.csv) | `python submission/reproduce.py --mode frozen-five` |
| Ref. 17: transfer from five to seven classifiers | [Learning curves](task_RL/artifacts/verification/RG09/learning-curves.csv) · [Episode traces](task_RL/artifacts/verification/RG09/structural-costs.csv) | `python submission/reproduce.py --mode transfer-seven` |

Run these commands from the repository root after installing the [Python dependencies](submission/dist/requirements_09_taskB-project2.txt). To inspect the results without running code, open the [executed notebook](submission/dist/project_09_taskB-project2.ipynb).

## 提交归档 · 2026-12-02

| 用途 | 文件 |
| --- | --- |
| 阅读正文（各 8 页） | [英文](output/pdf/report_09_taskB-project2_main_text_en.pdf) · [中文](output/pdf/report_09_taskB-project2_main_text_zh.pdf) |
| 编辑论文 | [中英文完整论文与 LaTeX 源稿](output/B2_Paper_and_LaTeX_EN_ZH.zip) |
| 演示与排练 | [43 页 PowerPoint](output/presentation/Group_09_Ensemble_Voting_under_Dependence_Combined.pptx) · [Part 1–2 独立稿及备用页](output/presentation/Group_09_Parts_1-2_Majority_Accuracy.pptx) · [三分钟讲稿](output/presentation/Group_09_Parts_1-2_Three_Minute_Script.docx) |
| 复现实验 | [已运行的 notebook](submission/dist/project_09_taskB-project2.ipynb) · [环境与复现说明](submission/README_SUBMISSION.txt) |
| 深入了解强化学习实验 | [查询建模与求解](task_extention/docs/project_report.md) · [五模型训练与七模型迁移](task_RL/docs/rl_query_training_study.md) |

正式演示第 1–24 页为主讲，第 25–43 页为答疑。课程提交 ZIP 的 SHA-256 为 `7fa6b0efa5f5e712e9e0936bd900e43fd3134512c5117f18c4691ec5419bfe8c`。[归档说明](archive/README.md)

## 按论文章节阅读

| 章节 | 问题与结果 | 对应代码或数据 |
| --- | --- | --- |
| §1 独立基线 | 当正确性指标相互独立、共同准确率超过一半时，奇数个分类器的多数票准确率趋于 1。 | [Independent baseline](task_b2/part1/) |
| §2 仅知边际 | 对相等和不等边际推导 sharp bounds，并构造达到边界的联合分布。 | [边际界与构造](task_b2/part2/) |
| §3 已知成对矩 | 三个模型均有 0.7 的准确率且两两独立时，多数票准确率仍可取遍 [0.73, 0.91]。一般情形用 moment LP 求界。 | [三模型区间](task_b2/part3/) · [一般 moment LP](task_b2/part4/) |
| §4 三模型的权重与停止条件 | 对任意三个边际，只要还缺一对信息，最优可保证准确率就是最佳单模型准确率。给定边际和容差，最坏情况下恰需零次或三次查询。 | [解析式与枚举核验](task_b2/research_extension/verify_three_model_queries.py) · [查询策略](task_b2/research_extension/learn_three_model_queries.py) |
| §4.4–4.5 五模型的查询代价 | 在隐藏三元组上求最优查询次数。在 64 个固定边际任务上比较选边策略，在独立的 384 个任务上比较新旧 Graph Double DQN。 | [隐藏三元组](task_b2/research_extension/hidden_triangle_queries.py) · [固定边际实验](task_b2/research_extension/heldout_queries/实验说明.txt) · [冻结测试记录](task_b2/research_extension/graph_results/n5-costs.csv) |
| §4.6 五模型到七模型的迁移 | 在全部 35 个隐藏位置上比较从头训练和微调，分别核算目标任务查询数和含预训练的总查询数。 | [逐回合记录](task_b2/research_extension/graph_results/training.json) · [统计复算](submission/graph_query_results.py) |

在第 4.5 节的固定边际实验中，四类任务等权，各集合的完整成对矩向量均去重。容差为 0.01 时，同类新实例上近邻策略相对训练集选出的最佳固定顺序平均少查 0.3125 次。整类留出后，两者分别需 8.92 和 8.86 次。

## 复算论文结果

在仓库根目录用 Python 3.12 环境执行以下命令。使用课程 ZIP 时先完整解压，将第一条命令中的依赖文件路径改为解压目录顶层的同名文件。

```sh
python -m pip install -r submission/dist/requirements_09_taskB-project2.txt
python submission/reproduce.py --mode smoke
python submission/reproduce.py --mode queries
python submission/reproduce.py --mode frozen-five
python submission/reproduce.py --mode transfer-seven
```

- `smoke` 运行独立基线、边际界和三模型公式的检验，复算三模型策略的平均代价，并核对附加实验的有理数证书。
- `queries` 使用已保存的五模型策略、成对矩和停止标签重算两个评估协议的主表，核对逐任务代价，并验证[第八问提前停止的权重与证据](task_b2/research_extension/heldout_queries/verify_neighbor_example.py)和[必须查全十对的实例](task_b2/research_extension/heldout_queries/verify_ten_query_witness.py)。重新训练策略或从头生成精确停止标签的步骤见[五模型实验说明](task_b2/research_extension/heldout_queries/实验说明.txt)。
- `frozen-five` 按任务和训练种子配对，复算新旧 Graph Double DQN 的平均查询数、按边际组合抽样的置信区间及分组结果。`transfer-seven` 从逐回合记录复算各训练预算下的查询数和首次达到目标时的训练成本。
- [课程 Notebook](submission/dist/project_09_taskB-project2.ipynb) 可直接浏览已执行结果。在本地运行时保留解压目录结构。

[课程公告](<DSAA2011-26fa-project-B_announce-L01 (Thur).pdf>) 第 1–3 页给出提交与评分要求，第 6 页为 B2 原题。[英文 LaTeX 源文件](submission/report.tex) · [中文 LaTeX 源文件](task_b2/paper/report_09_taskB-project2_zh.tex) · [主要参考论文](references/README.md) · [提交包与构建说明](submission/README_SUBMISSION.txt)

## 前期实验

[固定投票规则下的查询](task_b2/research_extension/independent_pair_query_research.ipynb)、[稳健加权](task_b2/part5/) 和 [batch 查询与依赖路径](task_b2/part6_joint_design/) 保留了形成研究问题时的实验。运行 `python submission/reproduce.py --mode full` 会重新生成这些模块及其验证结果。
