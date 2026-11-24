# Part 6 · Joint pair-query and adaptive reweighting

## Motivation

- **Part 5** designs weights for a fixed moment information set.
- **research_extension (VWQ)** chooses pair queries under a *fixed* majority rule.
- **Part 6** asks whether those objectives agree once weights may be redesigned after the oracle answers.

## Main findings (heterogeneous test vector \(p=(0.6,0.65,0.7,0.75,0.8)\))

1. **Single-pair insufficiency.** For every unordered pair, both
   - the Frechet-adversarial post-query weighted maximin, and
   - the product-moment (independence) response,
   remain equal to the best singleton \(0.8\). Meanwhile on \(K=3\) margins \((0.6,0.7,0.8)\), VWQ residual widths still separate pairs \((0.2,0.3,0.4)\). Width reduction ≠ maximin lift.

2. **Minimal informative batch + ranking reversal.** Among all \(\binom{10}{3}=120\) three-pair batches, under product moments:
   - exactly **one** batch strictly beats the singleton: the top triangle \(\{(2,3),(2,4),(3,4)\}\) with weighted guarantee \(0.815\) and weights \((0,0,1/3,1/3,1/3)\);
   - the VWQ-best batch is \(\{(0,1),(0,2),(0,3)\}\) (a star on the weakest model), which does **not** raise the weighted maximin.
   So the myopic batch that most shrinks majority width is not the batch that maximizes redesignable maximin.

3. **Regression.** Re-optimizing the Part 5 star construction recovers \(37/38\) (abs error \(<10^{-15}\)).

## Non-claims

- Product-moment responses are a structured oracle model, not estimated correlations.
- Adversarial single-pair grids are numerical proxies on Frechet intervals.
- No finite-sample coverage.

## Reproduce

```sh
python task_b2/part6_joint_design/run_experiments.py
```
