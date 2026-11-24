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


---

## Step 7 · 文献检索：有哪些增益方式（2026-11-24）

**动机**  
当前乘积矩下 maximin 增益约 +1.5pt，想找文献里更强的增益机制，指导下一步实验（仍不改报告）。

**做法**  
对照仓库 `references/README.md`，并检索 majority vote / pairwise dependence / tandem loss / ensemble pruning / pattern of success。

**结论摘要（可做实验的方向）**  
1. Kuncheva pattern of success：负相关可大幅抬升多数票上界（相对独立与 singleton）。  
2. Masegosa tandem loss / Germain C-bound：用联合错误或分歧优化权重，无标签可估 disagreement。  
3. 剪枝/子集选择：丢掉冗余高相关模型，等价于选“强模型三角形”。  
4. 查询负相关对/低 Frechet 上端：与我们 λ↑ 增益消失一致。  
5. 限制：Kuncheva 多样性指标与真实准确率关系不稳；我们的是对抗 maximin，不是平均准确率。

**下一步候选实验**  
- 负相关 oracle（Q 或 ρ 低于独立）下重跑 budget / triangle  
- tandem-loss 启发的权重（非仅 threshold 枚举）对照  
- 强制“只查强模型团”的查询启发式 vs VWQ


### 自动运行记录 · 2026-11-24 16:52:01 +0800 · `literature_experiments_lit3_neg`

- 命令: `literature_experiments.py (lit3 rho=-0.25)`
- 备注: Finish lit-3 under neg rho after infeasibility fix
- 摘要: `{"strong_clique_first_gain": 3, "vwq_first_gain": 6, "reweight_first_gain": 3, "peak_gain_lit1": 0.1944509719154454, "peak_rho": -0.35}`


---

## Step 8 · 文献启发实验（负相关 / tandem / 强团查询）· 2026-11-24

**动机**  
文献提示负相关与强模型子集可能放大增益；试三条线。

**命令**
```sh
python task_b2/part6_joint_design/literature_experiments.py
```

**结果**
1. **负相关 oracle（Lit-1）**  
   - `rho=0` b=3：增益 0.015（旧）  
   - `rho=-0.25` b=3：增益 **0.154**  
   - `rho=-0.35` b=3：增益 **0.194**（保证约 0.994），最优仍是 top triangle  
   - `rho=+0.15`：到 b=4 增益全灭  

2. **Triangle ρ 扫描 + tandem 权重（Lit-2）**  
   - enum maximin 随 ρ↓ 单调升：0.815 → 1.0（ρ: 0 → -0.40）  
   - tandem QP 在强负相关时贴近 enum；接近独立时反而差于 singleton 保证  

3. **强团查询（Lit-3）**  
   - 乘积矩：strong_clique **第 3 步**解锁（VWQ 第 8 步）  
   - ρ=-0.25：strong_clique **第 3 步**到 0.954；VWQ 第 6 步  

**产物**  
`results/lit_*.csv|json|png`, `lit_verification.json`

**下一步**  
可继续：只在强团内查的预算最优；或 tandem 仅作初始化再投影到 threshold 规则。


### 自动运行记录 · 2026-11-24 17:09:13 +0800 · `literature_sweep`

- 命令: `python task_b2/part6_joint_design/literature_sweep.py`
- 备注: Multi-scenario neg-ρ, strong-k, seeds, fine tandem grid.
- 摘要: `{"elapsed": 581.22, "peak_b3": {"scenario": "near_equal", "rho": -0.4, "budget": 3, "n_batches": 120, "n_infeasible": 0, "n_strict_gain": 10, "best_gain": 0.24, "best_guarantee": 1.0, "best_batch": "1-3;1-4;3-4", "seconds": 4.75}, "rho0_b3": {"het_linear": 0.015000000000000013, "het_spread": 0.0, "mid_high": 0.03249999999999997, "het_steep": 0.0, "near_equal": 0.03759999999999997}, "rho_m02_b3": {"het_linear": 0.12598789137699307, "het_spread": 0.07415605972938166, "mid_high": 0.12663002205768126, "het_steep": 0.07415605972938166, "near_equal": 0.1528078845579327}}`


---

## Step 9 · 扩大扫描（多场景 / strong-k / 多种子）· 2026-11-24

**动机**  
负相关增益是否稳健？强团大小 k=2/3/4 谁更快？

**命令**
```sh
python task_b2/part6_joint_design/literature_sweep.py
```

**结果要点**
- 5 个场景 × ρ∈[-0.4,0.2] × budget 1–4：ρ↓ 增益↑；ρ≥0.1 普遍无增益。  
- 峰值：`near_equal` ρ=-0.4 b=3 增益 **0.24**（保证 1.0）。  
- `het_linear` ρ=-0.4 b=3：增益 **0.20**（triangle）。  
- strong_k：**k=3 通常最快**（乘积矩第 3 步）；k=2 更慢；VWQ 更慢。  
- tandem：ρ≤0 时约 14/19 点贴近 enum。

**产物** `results/sweep_*`

