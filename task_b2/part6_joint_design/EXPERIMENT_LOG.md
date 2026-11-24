# Part 6 实验过程日志

约定：每一步先写**动机 → 做法 → 命令 → 产物 → 结果 → 下一步**，再改代码/跑实验。  
索引：代码里 pair 从 0 起；本日志与代码一致。报告暂不更新。

---

## 2026-11-24 · 开题：为何做 Part 6

**动机**  
P5 固定信息集后优化权重；`research_extension`（VWQ）固定多数票后选 pair 查询。二者目标是否一致未知。

**做法**  
新建 `task_b2/part6_joint_design/`，先探单 pair / 三 pair batch，再做成可复现 pipeline。

**下一步**  
单 pair 不足性 + 三 pair 排序反转探针。

---

## Step 1 · 单 pair 探针（早期 `run_experiments.py`）

**动机**  
看「查一条 pair 再重加权」能否超过 best singleton。

**做法**  
对 `p=(0.6,0.65,0.7,0.75,0.8)`：  
- Frechet 对抗网格上的加权 maximin  
- 乘积矩 `q=p_i p_j` 响应下的加权 maximin  
- 对照 VWQ 剩余宽度

**命令**
```sh
python task_b2/part6_joint_design/run_experiments.py
```

**产物**  
`results/single_pair_insufficiency.csv`, `single_pair_claim.json`, `single_pair_objectives.png`

**结果**  
- 所有单 pair：对抗与乘积响应下加权保证均 = singleton `0.8`  
- K=3 `(0.6,0.7,0.8)`：VWQ 宽度仍分出 `0.2/0.3/0.4` → **缩宽度 ≠ 抬 maximin**

**下一步**  
枚举三 pair batch，找能否出现严格增益。

---

## Step 2 · 三 pair batch + top triangle 证书

**动机**  
单 pair 不够；找最小有增益的查询集合。

**做法**  
`C(10,3)=120` 全枚举，乘积矩；比较 VWQ 宽度排名 vs 加权保证排名；对增益 batch 做有理证书。

**结果**  
- 唯一增益 batch：top triangle `{2-3,2-4,3-4}`  
- 精确值 **163/200**，权重 `(0,0,1/3,1/3,1/3)`，singleton `4/5`  
- VWQ 最优是弱模型星 `{0-1,0-2,0-3}`，**排序反转**

**产物**  
`batch3_summary.json`, `top_triangle_certificate.json`, `batch3_objective_scatter.png`

**下一步**  
系统化 pipeline（预算扫描、λ 路径、回归）。

---

## Step 3 · Pipeline A–F（`pipeline.py`）

**动机**  
把探针变成可复现阶段，并回答「增益从哪个 budget 开始出现」「相关变强会怎样」。

**命令**
```sh
python task_b2/part6_joint_design/pipeline.py
```

| Stage | 内容 | 关键产物 |
| --- | --- | --- |
| A | 三场景单 pair 不足性 | `pipeline_A_*.csv/json` |
| B | budget 1–4 全枚举（het_linear） | `pipeline_B_budget_*.csv/json/png` |
| C | b=3/4 排序反转 | `pipeline_C_*` |
| D | top triangle λ 扫描 | `pipeline_D_*` |
| E | 增益 batch 精确证书 | `pipeline_E_gain_certs_*` |
| F | Part5 star 37/38 回归 | `pipeline_F_star.json` |

**结果（het_linear）**

| Budget | #batch | #严格增益 | 最佳增益 |
| ---: | ---: | ---: | ---: |
| 1 | 10 | 0 | 0 |
| 2 | 45 | 0 | 0 |
| 3 | 120 | 1 | 0.015（163/200−4/5） |
| 4 | 210 | 7 | 仍 0.015（triangle+一边） |

- λ=0（乘积）→ 163/200；λ=1（上 Frechet）→ 塌回 4/5  
- 仓库后续理论化：增益在路径上于 **λ=1/31** 消失（见群组仓 NOTES / certificates）  
- Star 回归：误差 ~4e-16，匹配 37/38  
- 总耗时约 **50s**（本机）

**Git**  
`34fdcf7` Expand Part 6 experimental pipeline…

**下一步**  
按计划依次：自适应 → 更多 p → b=5。

---

## Step 4 · 自适应策略（Stage G，`adaptive_policies.py` + `pipeline_next.py`）

**动机**  
非自适应最优 batch 已知；myopic 策略能否尽快解锁增益？

**做法**  
乘积矩 oracle；策略：`myopic_vwq` / `myopic_reweight` / `myopic_adv_reweight` / `random`。  
先 horizon=5，再全 horizon=10。

**命令**
```sh
python task_b2/part6_joint_design/pipeline_next.py
# 全 horizon 补跑写入 pipeline_G_fullhorizon_summary.json
```

**结果**  
- horizon=5：各策略均未出现正增益（未凑齐 triangle）  
- 全 horizon（het_linear）：**增益恰在 top triangle 凑齐时出现**  
  - 凑齐步数：`myopic_vwq=8`，`random=9`，`myopic_reweight=9`，`myopic_adv_reweight=10`  
- 含义：非自适应目标反转仍在，但 **VWQ-myopic 反而更快凑齐 triangle**

**产物**  
`pipeline_G_adaptive_*.png/csv`, `pipeline_G_fullhorizon_summary.json`

**下一步**  
扩展 p 向量。

---

## Step 5 · 更多 p 向量（Stage H）

**动机**  
检验「triangle 增益 / 反转」是否依赖单一 `het_linear`。

**做法**  
新增 `het_steep`, `mid_high`, `two_strong`, `k3_classic`；budget 1–4 枚举。

**结果**  
- `mid_high`：b=3 有 **2** 个增益 batch，证书 **173/200**、**353/400**（相对 17/20）  
- `het_steep` / `two_strong`：到 b=4 无增益，但常有排序反转  
- `k3_classic`：全 pair 仍无增益（与 singleton 理论一致）

**产物**  
`pipeline_H_summary.*`, `pipeline_H_mid_high_gain_certs.json`

**下一步**  
b=5 全枚举。

---

## Step 6 · b=5 全枚举（Stage I）

**动机**  
看增益 batch 是否都必须含 top triangle；反转是否持续。

**做法**  
`C(10,5)=252`；`het_linear` 与 `het_steep`。

**结果**  
- `het_linear`：21/252 有增益；**100% 含 top triangle**；排序反转仍在  
- `het_steep`：0 增益；宽度最优与重加权最优仍可不同（平局/并列意义下的反转记录）

**产物**  
`pipeline_I_b5_*.csv`, `pipeline_I_summary_*.json`, `pipeline_I_b5_scatter_*.png`

**Git**  
`4e1e1e2` Add Part 6 stages G-I…（rebase 合并远程 LaTeX/证书提交后推送）

---

## 过程规范（之后每一步照此追加本节）

模板：

```md
## Step N · 标题（日期）

**动机**  
**做法**  
**命令**  
**产物**  
**结果**  
**失败/坑**（若有）  
**Git**（若有）  
**下一步**  
```

跑完阶段后同时更新：
1. 本文件追加一节  
2. 对应 `results/pipeline_*_summary.json` / verification  
3. 需要时改 `NOTES.md` 结论摘要（仍不主动改课程报告）

一键复现：
```sh
python task_b2/part6_joint_design/pipeline.py
python task_b2/part6_joint_design/pipeline_next.py
```

---

## 待做（未开跑）

- [ ] 自适应：显式「冲着凑齐 triangle」的 oracle-free 启发式对照  
- [ ] 将 `mid_high` 的增益结构（哪些 triangle）系统分类  
- [ ] 与群组仓已有 `pipeline_certificates.py` / λ=1/31 证明脚本交叉核对本机产物  
- [ ] 用户点头后再更新课程报告 / ZIP

### 自动运行记录 · 2026-11-24 16:41:34 +0800 · `backfill_steps_1_6`

- 命令: `manual`
- 备注: Retrospective process log created in EXPERIMENT_LOG.md; future pipeline runs auto-append.
- 摘要: `{"steps": ["single_pair", "batch3_triangle", "pipeline_A_F", "adaptive_G", "extra_p_H", "b5_I"], "git_tip_expected": "4e1e1e2"}`

