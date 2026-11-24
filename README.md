# Ensemble Voting under Dependence

DSAA2011 · Fall 2026 · Task B, Project 2

当每个分类器的准确率已知，但它们可能在同一批样本上出错时，多数投票能保证多高的准确率？本项目推导等权投票的 sharp bounds，再研究如何选择投票权重，以及查询哪些模型对可以缩窄准确率区间。

**[最新课程论文（PDF）](submission/dist/report_09_taskB-project2.pdf)** · [早期中文研究长稿](output/pdf/B2_Robust_Voting_and_Information_Acquisition.pdf) · [P1–4 阶段稿](output/pdf/B2_Majority_Voting_Parts1-4_Research_Report.pdf) · [课程公告](<DSAA2011-26fa-project-B_announce-L01 (Thur).pdf>) · [参考论文与全文](references/README.md)

## 课程要求与对应成果

公告第 1–3 页给出提交要求，第 6 页为 B2 原题。课程要求使用 NeurIPS 2026 模板，报告正文 6–8 页，并随 ZIP 提交报告和演示文稿 PDF。最新课程论文包含 Part 6 的查询预算和依赖路径结果。

**Group 09 课程材料** · [提交 ZIP](submission/dist/09_taskB-project2.zip) · [课程报告](submission/dist/report_09_taskB-project2.pdf) · [答辩 slides](submission/dist/presentation_09_taskB-project2.pdf)。ZIP 中含实验代码、结果、Notebook、版本依赖和复现说明。

[报告源文件](submission/report.tex)使用[官方 NeurIPS 2026 模板](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip)的非匿名审稿格式，首页注明课程和项目编号。[构建脚本](submission/build_submission_pack.py)生成课程材料。个人贡献声明留待组员确认。

| 研究问题 | 代码、Notebook 与结果 |
| --- | --- |
| 独立假设下，增加模型数如何改变投票准确率？ | [P1 · Independent baseline](task_b2/part1/) |
| 仅知边际准确率时，最坏情况能有多差？ | [P2 · 边际界与达到构造](task_b2/part2/) |
| 三个模型的共同边际与相关系数能确定什么？ | [P3 · 可行域与准确率区间](task_b2/part3/) |
| 如何在一般情形下计算界，并利用对称性降维？ | [P4 · Moment LP 与数值实验](task_b2/part4/) |
| 哪些权重能最大化最坏准确率？ | [P5 · 三模型与五模型的稳健加权](task_b2/part5/) · [独立验证](task_b2/part5_validation/) |
| 固定投票规则后，查询哪些 pair moments 最有价值？ | [信息查询实验](task_b2/research_extension/) |
| 查询目标与可重加权 maximin 是否一致？ | [P6 · Joint query–reweight](task_b2/part6_joint_design/) |

## 复现实验

从仓库根目录安装 `submission/dist/requirements_09_taskB-project2.txt` 中的依赖后，运行 `python submission/reproduce.py --mode full` 可重算整篇论文的实验。解压课程 ZIP 后，依赖文件位于解压目录的顶层。

在五模型主例中，查询四对时，210 个组合里有 7 个把保证准确率从 0.8 提高到 0.815。这 7 个组合都包含最强三模型构成的三角形。沿该三角形从乘积矩到最大可行二阶矩的线性路径，增益在 `λ = 1/31` 处消失。[实验设定与证书](task_b2/part6_joint_design/NOTES.md)

已执行的 Notebook 可在各模块直接浏览，`results/` 保存对应的表格、图和验证结果。在 Python 3.12 虚拟环境中，从仓库根目录运行以下命令可复现 P5 主实验。

```sh
python -m pip install -r task_b2/part5/requirements.txt
python task_b2/part5/run_experiments.py
```

可将输出与[场景比较表](task_b2/part5/results/design_comparison.csv)和[最优性证书](task_b2/part5/results/star_saddle_certificate.json)对照。五模型构造例中，最佳奇数等权子集的最坏准确率为 18/19，稳健加权达到 37/38。
