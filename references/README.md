# 参考文献与实验记录

编号与[最终英文论文](../submission/dist/report_09_taskB-project2.pdf)一致。下表列出外部文献，[项目实验记录](#项目实验记录)列出 Group 09 的原始材料。

| 编号 | 论文 | 与项目的关系 | 获取 |
| --- | --- | --- | --- |
| 1 | Rüger (1978), *Das maximale Signifikanzniveau des Tests* | 仅知边际时的经典排序界 | [DOI](https://doi.org/10.1007/BF02204362) |
| 2 | Ramachandra & Natarajan (2021), *Tight Probability Bounds with Pairwise Independence* | Part 2–4 的概率界与完整状态 LP。研究稿引用 v4 | [PDF](papers/02-ramachandra-natarajan.pdf) · [arXiv v4](https://arxiv.org/abs/2006.00516v4) |
| 3 | Hailperin (1965), *Best Possible Inequalities for the Probability of a Logical Function of Events* | 通过联合状态概率求事件概率的最优界 | [DOI](https://doi.org/10.1080/00029890.1965.11970533) |
| 4 | Di Cecco (2011), *A geometric approach to a class of optimization problems concerning exchangeable binary variables* | Exchangeability 与成功次数的分布 | [DOI](https://doi.org/10.1016/j.spl.2010.11.016) |
| 5 | Freixas, Freixas & Kurz (2017), *Characterization of threshold functions: state of the art, some new contributions and open problems* | 加权投票与 threshold functions 的关系 | [PDF](papers/05-freixas-freixas-kurz.pdf) · [arXiv v2](https://arxiv.org/abs/1603.00329v2) |
| 6 | Germain et al. (2015), *Risk Bounds for the Majority Vote: From a PAC-Bayesian Analysis to a Learning Algorithm* | 多数投票风险与模型间分歧 | [PDF](papers/06-germain-et-al.pdf) · [JMLR](https://www.jmlr.org/papers/v16/germain15a.html) |
| 7 | Masegosa et al. (2020), *Second Order PAC-Bayesian Bounds for the Weighted Majority Vote* | 加权多数投票中的二阶信息 | [PDF](papers/07-masegosa-et-al.pdf) · [NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/386854131f58a556343e056f03626e00-Abstract.html) |
| 8 | Delage & Ye (2010), *Distributionally Robust Optimization Under Moment Uncertainty with Application to Data-Driven Problems* | 矩不确定性下的稳健优化 | [PDF](papers/10-delage-ye.pdf) · [DOI](https://doi.org/10.1287/opre.1090.0741) |
| 9 | Mantel (1907), *Vraagstuk XXVIII* | 无三角形图的最大边数，用于隐藏三元组的查询下界 | *Wiskundige Opgaven* 10, 60–61 |
| 10 | Watkins & Dayan (1992), *Q-learning* | 三模型的表格型 Q-learning 基线 | [DOI](https://doi.org/10.1007/BF00992698) |
| 11 | van Hasselt, Guez & Silver (2016), *Deep Reinforcement Learning with Double Q-learning* | 图查询策略使用的 Double DQN 更新 | [arXiv](https://arxiv.org/abs/1509.06461) |

## 项目实验记录

原件链接固定到论文引用的 Git 提交。包内材料的链接指向本仓库中对应的文件；解压课程 ZIP 后可按相同路径找到。

| 编号 | 引用原件 | 课程提交包里的复算材料 |
| --- | --- | --- |
| 12 | [Graph DQN 早期开发记录](https://github.com/12345mc/Ensemble-voting-under-dependence/blob/b377641245ee04621ba5e65152210df8f9db91a8/task_extention/artifacts/verification/G06/reference.json) | [同一份 JSON](../task_b2/research_extension/results/graph_dqn_development.json) |
| 13 | [五模型试验与验证报告](https://github.com/12345mc/Ensemble-voting-under-dependence/blob/fbd7ae78de62f997fe0706ff8c42e3ae40686f47/task_extention/docs/project_report.md) | [256 个试验任务的数据](../task_b2/research_extension/results/five_model_pilot.csv) |
| 14 | [五模型 Graph DQN 训练与冻结评估](https://github.com/12345mc/Ensemble-voting-under-dependence/blob/801b3ee52cedd79b2efe8e63db1cc975f242710c/task_RL/docs/n5_rl_training_study.md) | [配对查询成本](../task_b2/research_extension/graph_results/n5-costs.csv)，使用 `--mode frozen-five` |
| 15 | [均匀隐藏三元组的动态规划记录](https://github.com/12345mc/Ensemble-voting-under-dependence/blob/801b3ee52cedd79b2efe8e63db1cc975f242710c/task_extention/source/rl_benchmark_suite/docs/DP_OUTPUT.txt) | [精确查询成本计算](../task_b2/research_extension/hidden_triangle_queries.py) |
| 16 | [认证求解器设计](https://github.com/12345mc/Ensemble-voting-under-dependence/blob/801b3ee52cedd79b2efe8e63db1cc975f242710c/task_extention/docs/RL_query_design_v1.md) | [求解器源代码](../task_b2/research_extension/heldout_queries/exrl_solver_source.zip) · [实验说明](../task_b2/research_extension/heldout_queries/实验说明.txt) |
| 17 | [七模型迁移报告](https://github.com/12345mc/Ensemble-voting-under-dependence/blob/801b3ee52cedd79b2efe8e63db1cc975f242710c/task_RL/docs/n7_report.md) · [学习曲线](https://github.com/12345mc/Ensemble-voting-under-dependence/blob/801b3ee52cedd79b2efe8e63db1cc975f242710c/task_RL/artifacts/verification/RG09/learning-curves.csv) · [逐回合成本](https://github.com/12345mc/Ensemble-voting-under-dependence/blob/801b3ee52cedd79b2efe8e63db1cc975f242710c/task_RL/artifacts/verification/RG09/structural-costs.csv) | [训练检查点与轨迹](../task_b2/research_extension/graph_results/training.json)，使用 `--mode transfer-seven` |

## 选题阶段的延伸阅读

- Attia, Alexanderian & Saibaba (2018) 用目标量的不确定性指导实验设计。[PDF](papers/08-attia-et-al.pdf) · [arXiv](https://arxiv.org/abs/1802.06517v2)
- Ben Abdallah, Destercke & Sallak (2017) 比较降低集合不确定性的 minimax 和 Bayesian 查询准则。[DOI](https://doi.org/10.1016/j.ejor.2016.06.038)
