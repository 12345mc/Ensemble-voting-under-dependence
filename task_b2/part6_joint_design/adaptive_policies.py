"""Adaptive myopic pair-query policies under a product-moment oracle.

Policies choose the next unobserved pair; the oracle returns q_ij = p_i p_j.
After each answer, weights may be redesigned (Part 5 enumeration).

Policies
--------
- myopic_vwq: minimize two-copy worst remaining majority width
- myopic_reweight: maximize post-query weighted maximin under the *assumed*
  product response for the candidate edge (open-loop product forecast)
- myopic_adv_reweight: maximize Frechet-adversarial post-query weighted maximin
  (grid); usually flat at singleton early on
- random: fixed seeded order
- widest_pair: maximize |current majority width contribution| proxy via
  single-edge VWQ score (same as myopic_vwq for budget-1 greedy)

This is a one-step greedy experiment, not a claim of horizon optimality.
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np

from joint_design import adversarial_query_value, majority_payoff
from pair_query import moment_polytope, worst_remaining_width
from robust_weighted import enumerate_rules, fixed_rule_bounds, optimize_weights


def product_oracle(ps, edge):
    return float(ps[edge[0]] * ps[edge[1]])


def evaluate_known(ps, known, rules):
    base = float(max(ps))
    if not known:
        opt = optimize_weights(ps, pair_moments=None, rules=rules, certify=False)
        maj = fixed_rule_bounds(ps, majority_payoff(len(ps)), pair_moments=None, certify=False)
    else:
        opt = optimize_weights(ps, pair_moments=known, rules=rules, certify=False)
        maj = fixed_rule_bounds(ps, majority_payoff(len(ps)), pair_moments=known, certify=False)
    return {
        "guarantee": opt["guarantee"],
        "gain": opt["guarantee"] - base,
        "majority_lower": maj["minimum"],
        "majority_upper": maj["maximum"],
        "majority_width": maj["maximum"] - maj["minimum"],
        "weights": [str(w) for w in opt["best_rule"].weights],
        "rule_id": opt["best_rule"].rule_id,
    }


def score_myopic_vwq(ps, known, edge, rules=None):
    P = moment_polytope(ps, known=known)
    return -float(worst_remaining_width(P, query_pairs=(edge,))["width"])  # higher better


def score_myopic_reweight_product(ps, known, edge, rules):
    trial = dict(known)
    trial[edge] = product_oracle(ps, edge)
    opt = optimize_weights(ps, pair_moments=trial, rules=rules, certify=False)
    # tie-break: smaller majority width after the same product fill-in
    maj = fixed_rule_bounds(ps, majority_payoff(len(ps)), pair_moments=trial, certify=False)
    width = maj["maximum"] - maj["minimum"]
    return (opt["guarantee"], -width)


def score_myopic_adv_reweight(ps, known, edge, rules):
    # Only meaningful when known is empty or small; grid over Frechet of `edge`
    # with other pairs fixed. For speed, if known nonempty, freeze known and
    # adversarially vary only the new edge on a coarse Frechet grid.
    from joint_design import frechet_pair, grid_pair_values

    lo, hi = frechet_pair(ps[edge[0]], ps[edge[1]])
    grid = np.linspace(lo, hi, 9)
    worst = 1.0
    for q in grid:
        trial = dict(known)
        trial[edge] = float(q)
        opt = optimize_weights(ps, pair_moments=trial, rules=rules, certify=False)
        if opt["feasible"]:
            worst = min(worst, opt["guarantee"])
    return worst


def choose_edge(ps, known, remaining, rules, scorer: Callable):
    best = None
    best_score = None
    for edge in remaining:
        score = scorer(ps, known, edge, rules)
        if best_score is None or score > best_score:
            best_score = score
            best = edge
    return best, best_score


def run_policy(ps, horizon, policy: str, seed: int = 0):
    ps = tuple(float(x) for x in ps)
    rules = enumerate_rules(len(ps))
    remaining = list(combinations(range(len(ps)), 2))
    known = {}
    rng = np.random.default_rng(seed)
    random_order = list(remaining)
    rng.shuffle(random_order)

    scorers = {
        "myopic_vwq": score_myopic_vwq,
        "myopic_reweight": score_myopic_reweight_product,
        "myopic_adv_reweight": score_myopic_adv_reweight,
    }

    path = []
    state0 = evaluate_known(ps, known, rules)
    path.append({"step": 0, "edge": None, "policy": policy, **state0})

    for t in range(1, horizon + 1):
        if not remaining:
            break
        if policy == "random":
            edge = next(e for e in random_order if e in remaining)
        elif policy in scorers:
            edge, _ = choose_edge(ps, known, remaining, rules, scorers[policy])
        else:
            raise ValueError(policy)
        known[edge] = product_oracle(ps, edge)
        remaining = [e for e in remaining if e != edge]
        state = evaluate_known(ps, known, rules)
        path.append(
            {
                "step": t,
                "edge": f"{edge[0]}-{edge[1]}",
                "q": known[edge],
                "policy": policy,
                **state,
            }
        )
    return path


def compare_policies(ps, horizon=5, seed=0, policies=None):
    policies = policies or ("myopic_vwq", "myopic_reweight", "myopic_adv_reweight", "random")
    out = {}
    for name in policies:
        out[name] = run_policy(ps, horizon=horizon, policy=name, seed=seed)
    return out
