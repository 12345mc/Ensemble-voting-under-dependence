# Part 6 · Pair queries and reweighting

Part 5 chooses weights under fixed moments. The query extension fixes majority
voting and minimizes its worst remaining accuracy width. Part 6 compares that
width objective with the weighted maximin value after specified product responses.
These are distinct criteria; their disagreement does not solve an adaptive
decision tree or the joint adversarial query-and-reweight problem.

## Certified finite comparison

All indices are zero-based. The input vector is exactly
`p = (3/5, 13/20, 7/10, 3/4, 4/5)`.

- All 175 batches of one, two or three pairs (10 + 45 + 120) have rational common
  adversarial laws satisfying the selected product moments `q_ij = p_i p_j`.
  Each law bounds all 81 rules simultaneously. Except for the top triangle, the
  upper bound is `4/5`, attained by choosing the best singleton.
- The top triangle `{(2,3), (2,4), (3,4)}` has value `163/200`, attained by equal
  weights on models 2, 3 and 4. Its lower bound follows from the pointwise
  polynomial `2(z2+z3+z4)-2-z2z3-z2z4-z3z4 <= majority(z2,z3,z4)`; the common
  adversarial law proves the matching upper bound. Thus three is the minimum
  informative batch size for these product responses and this vector, and this
  is the unique three-pair batch with strict gain over `4/5`.
- All 120 three-pair batches have exact two-copy primal/dual certificates for
  worst-answer majority width. Its unique minimizing batch is
  `{(0,1), (0,2), (0,3)}`, with width `7/15` and product-response weighted value
  `4/5`. The top triangle instead has width `1/2` and weighted value `163/200`.
- The two designated examples additionally retain all 81 rule-lower certificates
  each: the top triangle (`163/200`) and the Part 5 star (`37/38`). Verification
  rebuilds the constraints from the original rational inputs and analytical rule
  catalog, without trusting stored pass flags or rerunning the optimizer.

`batch_certificates.json` stores the 175 common laws and 120 width certificates.
`top_triangle_rule_certificates.json` and `star_rule_certificates.json` store the
162 individual rule certificates. These are different checks, not independent
statistical samples. The older triangle and star JSON filenames now contain
compact summaries pointing to the complete certificates.

## Pipeline

```sh
python task_b2/part6_joint_design/pipeline.py
```

Stages A–F write under `results/pipeline_*.csv|json|png`. Summary: `results/pipeline_verification.json`.

## Budget sweep (`het_linear` = p=(3/5,13/20,7/10,3/4,4/5))

| Budget (#pairs, product moments) | #batches | #with strict gain | Best gain |
| --- | ---: | ---: | ---: |
| 1 | 10 | 0 | 0 |
| 2 | 45 | 0 | 0 |
| 3 | 120 | 1 | 0.015 = 163/200 − 4/5 |
| 4 | 210 | 7 | 0.015 (same value) |

- The unique size-3 gaining batch is the **top triangle** `{2-3,2-4,3-4}`, certified **163/200** with weights `(0,0,1/3,1/3,1/3)`.
- All 7 size-4 gaining batches are exactly that triangle plus one extra edge; still certified **163/200**.
The remote sweep also evaluates the spread scenario and interpolates between product and upper Fréchet moments.

## Numerical illustrations and boundaries

Single-pair response grids are numerical (13 Frechet points per K5 pair; 25 per
K3 pair). Their minima equal the singleton within tolerance. K5 single-pair
widths are tied. For the separate K3 vector `(0.6, 0.7, 0.8)`, widths are
`0.2, 0.3, 0.4`, while the grid minima for reweighting all equal `0.8`.

Product responses are specified population moments, not empirical estimates.
Worst-answer width and product-response maximin are different oracle criteria.
No finite-sample coverage, universal gain, or optimal adaptive policy is claimed.
With completely adversarial responses and only initial marginals, the common-U
distribution remains available and caps every rule by the best singleton;
choosing that singleton attains the cap without queries.

Three-pair ranks compare exact fractions. Exact ties receive the same competition
rank; lexicographic order selects a display representative. Other numerical
ranking utilities use `1e-9` tolerance ties instead of ranking solver noise.

## Reproduce

From the repository root, using Python 3.12:

```sh
python -m pip install -r task_b2/part6_joint_design/requirements.txt
python task_b2/part6_joint_design/run_experiments.py
python task_b2/part6_joint_design/verify_certificates.py
python task_b2/part6_joint_design/batch_certificates.py
```

Preserve sibling `part4`, `part5` and `research_extension` modules and Part 5's
`results/pair_moments.csv`. The entrypoint regenerates all certificates, tables
and figures used by its verification summary. Use `--output-dir PATH` for an
isolated run. The two certificate checkers require only Python's standard library
unless `batch_certificates.py --generate` is requested.

Overall `passed` requires every exact check and numerical regression to pass.
Certification failure produces a nonzero exit and failed status. A new run first
replaces any previous passed status with `running`.

Older exploratory files in `results/`, including response curves,
`ranking_summary.csv`, `single_pair_gain_certificate.json` and
`monotone_add_model.json`, are historical and not regenerated or used as evidence
by this entrypoint. Adding models cannot reduce the optimum when zero weights
retain every old rule.
