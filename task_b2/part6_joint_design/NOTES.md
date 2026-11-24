# Part 6 · Joint pair-query and adaptive reweighting

## Pipeline

```sh
python task_b2/part6_joint_design/pipeline.py
```

Stages A–F write under `results/pipeline_*.csv|json|png`. Summary: `results/pipeline_verification.json`.

## Current experimental facts (`het_linear` = p=(3/5,13/20,7/10,3/4,4/5))

| Budget (#pairs, product moments) | #batches | #with strict gain | Best gain |
| --- | ---: | ---: | ---: |
| 1 | 10 | 0 | 0 |
| 2 | 45 | 0 | 0 |
| 3 | 120 | 1 | 0.015 = 163/200 − 4/5 |
| 4 | 210 | 7 | 0.015 (same value) |

- The unique size-3 gaining batch is the **top triangle** `{2-3,2-4,3-4}`, certified **163/200** with weights `(0,0,1/3,1/3,1/3)`.
- All 7 size-4 gaining batches are exactly that triangle plus one extra edge; still certified **163/200**.
- **VWQ ranking ≠ reweight ranking** at budgets 3 and 4.
- **λ sweep** on the top triangle: λ=0 (product) → 163/200; λ=1 (upper Frechet / comonotone) → collapses to singleton 4/5. High correlation can destroy the redesignable free lunch.
- Across three scenarios, **every single pair** leaves adversarial and product-response weighted maximin at the singleton.
- Part 5 star regression still matches 37/38.

## Non-claims

Product-moment and λ-path oracles are structured population models, not finite-sample estimates.
