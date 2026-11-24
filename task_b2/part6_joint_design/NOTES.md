# Part 6 · Pair queries and robust weights

**过程日志（逐步记录）：** [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) · 自动追加：`results/run_history.jsonl`

For fixed majority voting, a query design minimizes the largest remaining accuracy interval across feasible answers. With reweighting, the decision maker sees the answers, then chooses weights to maximize guaranteed accuracy. The budget experiment compares the first objective with the second evaluated at specified product moments. With arbitrary answers and only initial marginals, a common uniform random variable can couple all classifiers so that selecting the best singleton remains optimal at any budget.

Model indices in the source, CSVs and certificates start at zero. Indices in the report, notebook summary and slides start at one.

## Budget under product responses

For `het_linear`, the marginal accuracies are `(3/5, 13/20, 7/10, 3/4, 4/5)`. Each queried pair returns `q_ij = p_i p_j`. The other moments remain free.

| Number of pairs | Batches | Batches beating 4/5 | Highest weighted guarantee |
| ---: | ---: | ---: | ---: |
| 1 | 10 | 0 | 4/5 |
| 2 | 45 | 0 | 4/5 |
| 3 | 120 | 1 | 163/200 |
| 4 | 210 | 7 | 163/200 |

The best three-pair batch is the triangle on models 2, 3 and 4. Equal weights on those three models attain 163/200. Each improving four-pair batch contains the triangle plus one of the seven remaining edges. A compatible law for each batch provides a common upper bound for all 81 weighted rules.

The width objective for three pairs has a unique minimizer, the star with edges (0,1), (0,2) and (0,3). Its width is 7/15 and its weighted guarantee is 4/5. The triangle has width 1/2. For `het_spread`, the marginals are `(.55,.65,.70,.80,.90)`. All 120 three-pair batches attain 9/10 under product responses. Every width minimizer thus also maximizes the weighted guarantee. The ranking comparison uses the intersection of the complete sets of optimizers and preserves ties.

At budget four the minimum width for the main vector is 13/30. None of the seven batches achieving 163/200 attains that width. For the spread vector at budget three the minimum width is 23/60.

## Dependence along the triangle

Vary the three observed moments together as `q_ij(lambda) = (1-lambda)p_i p_j + lambda min(p_i,p_j)` for `0 <= lambda <= 1` on the main vector. The weighted guarantee is

```text
V(lambda) = max(4/5, (163 - 93*lambda)/200).
```

The strongest singleton gives the constant lower bound. For the three-model majority, nonnegativity of the probability that all three fail gives the affine lower bound. The saved feasible joint laws at 0, 1/31 and 1 cap all 81 rules at the corresponding values. Mixing adjacent laws preserves the prescribed moments and interpolates every rule's expected accuracy. This proves the matching upper bound over each entire segment. The strict gain disappears exactly at 1/31 on this path.

## Adaptive / extra-p / b=5 (stages G–I)

```sh
python task_b2/part6_joint_design/pipeline_next.py
```

- **Adaptive product oracle (het_linear, full horizon):** weighted gain appears exactly when the top triangle is completed. Steps to complete triangle: `myopic_vwq=8`, `random=9`, `myopic_reweight=9`, `myopic_adv_reweight=10`.
- **Extra vectors:** `mid_high` has two certified size-3 gains (`173/200`, `353/400` over singleton `17/20`). `het_steep` / `two_strong` show ranking reversals but no product-moment gain up to budget 4 (and no b=5 gain for steep).
- **b=5 (`het_linear`):** 21/252 batches gain; **all** contain the top triangle; ranking reversal persists.

Artifacts: `results/pipeline_G_*.csv|json|png`, `pipeline_H_*`, `pipeline_I_*`, `pipeline_next_verification.json`.

## Reproduction and evidence

From the repository root with Python 3.12:

```sh
python -m pip install -r task_b2/part6_joint_design/requirements.txt
python task_b2/part6_joint_design/run_experiments.py
python task_b2/part6_joint_design/pipeline.py
python task_b2/part6_joint_design/pipeline_next.py
python -S task_b2/part6_joint_design/verify_certificates.py
python -S task_b2/part6_joint_design/batch_certificates.py
python -S task_b2/part6_joint_design/pipeline_certificates.py
```

The first experiment writes the original three-budget comparison; the extended pipeline adds four-pair batches, additional marginals and the dependence path; `pipeline_next.py` adds adaptive policies, extra p-vectors and b=5 enumeration. The independent checkers validate rational witnesses against reconstructed moment constraints and rule payoffs. See the following files under `results/`.

| File | Contents |
| --- | --- |
| `batch_certificates.json` | 175 product-response upper witnesses and 120 three-pair width certificates for the main vector |
| `top_triangle_rule_certificates.json`, `star_rule_certificates.json` | All 81 rule-lower certificates for each designated example, with global values 163/200 and 37/38 respectively |
| `pipeline_exact_witnesses.json` | Extended batch certificates and the three path knots |
| `verification.json`, `pipeline_verification.json` | Checks for the original and extended experiments, respectively |
| `pipeline_next_verification.json` | Adaptive / extra-p / b=5 summary |

Single-pair response grids illustrate the theorem that a single feasible pair answer leaves the weighted guarantee at the best marginal. The formal results assume specified population moments. The earlier response curves, `ranking_summary.csv`, `single_pair_gain_certificate.json` and `monotone_add_model.json` are retained as historical exploratory outputs.

Product-moment and λ-path oracles are structured population models, not finite-sample estimates. Myopic policies are not claimed horizon-optimal.
