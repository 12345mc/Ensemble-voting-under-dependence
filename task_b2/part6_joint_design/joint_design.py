"""Part 6: joint pair-query + adaptive reweighting.

P5 designs weights under a fixed moment information set.
The research_extension module queries pairs under a FIXED majority rule.
This module studies the interaction: after a myopic pair oracle response,
may one re-optimize the voting weights?

Main objects
------------
1. Frechet interval for a single unobserved pair given only margins.
2. Post-query majority lower/upper bounds on a grid of oracle responses.
3. Post-query maximin weighted guarantee (enumerate K=3/5 tie-free rules).
4. Adversarial value of a query: min over responses of the redesigned guarantee.
5. Ranking reversal certificate: a pair that is best for majority-width reduction
   need not be best for post-query weighted maximin.

Numerical LPs use HiGHS with residual audits. Selected K=3 comparisons also
emit exact Fraction certificates via Part 5's certify path.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "part4"))
sys.path.insert(0, str(_ROOT / "part5"))
sys.path.insert(0, str(_ROOT / "research_extension"))

from ensemble_lp import state_table  # noqa: E402
from robust_weighted import (  # noqa: E402
    enumerate_rules,
    fixed_rule_bounds,
    optimize_weights,
    rational,
    weighted_payoff,
)
from pair_query import MomentPolytope, accuracy_range, moment_polytope, worst_remaining_width  # noqa: E402


def frechet_pair(pi: float, pj: float) -> tuple[float, float]:
    return max(0.0, pi + pj - 1.0), min(pi, pj)


def majority_payoff(k: int) -> tuple[int, ...]:
    thresh = (k + 1) // 2
    return tuple(int(row.sum() >= thresh) for row in state_table(k))


def grid_pair_values(pi: float, pj: float, n: int = 21) -> np.ndarray:
    lo, hi = frechet_pair(pi, pj)
    if hi - lo < 1e-12:
        return np.array([lo], dtype=float)
    return np.linspace(lo, hi, n)


def evaluate_response(ps, pair: tuple[int, int], q: float, rules=None, certify: bool = False):
    """Evaluate majority and optimal-weight guarantees after observing one pair moment."""
    known = {pair: q}
    maj = fixed_rule_bounds(ps, majority_payoff(len(ps)), pair_moments=known, certify=certify)
    opt = optimize_weights(ps, pair_moments=known, rules=rules, certify=certify)
    if not maj["feasible"] or not opt["feasible"]:
        return None
    return {
        "q": float(q),
        "majority_lower": maj["minimum"],
        "majority_upper": maj["maximum"],
        "majority_width": maj["maximum"] - maj["minimum"],
        "weighted_guarantee": opt["guarantee"],
        "best_rule_id": opt["best_rule"].rule_id,
        "best_weights": [str(w) for w in opt["best_rule"].weights],
        "exact_guarantee": opt.get("exact_guarantee"),
        "all_certified": opt.get("all_lower_bounds_exactly_certified", False),
    }


def adversarial_query_value(ps, pair: tuple[int, int], n_grid: int = 25, rules=None):
    """Worst oracle response for post-query weighted maximin (grid approximation)."""
    ps = tuple(float(x) for x in ps)
    rules = enumerate_rules(len(ps)) if rules is None else rules
    vals = grid_pair_values(ps[pair[0]], ps[pair[1]], n_grid)
    rows = []
    for q in vals:
        row = evaluate_response(ps, pair, q, rules=rules, certify=False)
        if row is not None:
            rows.append(row)
    if not rows:
        raise RuntimeError(f"no feasible responses for pair {pair}")
    worst = min(rows, key=lambda r: r["weighted_guarantee"])
    best = max(rows, key=lambda r: r["weighted_guarantee"])
    # Majority width under adversarial response for comparison (max width).
    widest = max(rows, key=lambda r: r["majority_width"])
    return {
        "pair": pair,
        "n_grid": len(rows),
        "adv_weighted_guarantee": worst["weighted_guarantee"],
        "adv_q": worst["q"],
        "adv_rule_id": worst["best_rule_id"],
        "adv_weights": worst["best_weights"],
        "best_response_weighted": best["weighted_guarantee"],
        "max_majority_width": widest["majority_width"],
        "mean_majority_width": float(np.mean([r["majority_width"] for r in rows])),
        "mean_weighted_guarantee": float(np.mean([r["weighted_guarantee"] for r in rows])),
        "curve": rows,
    }


def majority_query_width(ps, pair: tuple[int, int], epsilon: float = 0.0) -> float:
    """Numerically solve the exact two-copy formulation for one query."""
    P = moment_polytope(ps, known=None)
    return float(worst_remaining_width(P, query_pairs=(pair,), epsilon=epsilon)["width"])


def baseline_margins_only(ps, rules=None):
    opt = optimize_weights(ps, pair_moments=None, rules=rules, certify=True)
    maj = fixed_rule_bounds(ps, majority_payoff(len(ps)), pair_moments=None, certify=True)
    return {
        "best_single": float(max(ps)),
        "weighted_guarantee": opt["guarantee"],
        "exact_weighted": opt.get("exact_guarantee"),
        "majority_lower": maj["minimum"],
        "majority_upper": maj["maximum"],
        "certified": bool(opt.get("all_lower_bounds_exactly_certified")),
    }


RANK_TOLERANCE = 1e-9


def rank_objective(rows, objective, rank_field, identity="batch", maximize=False, exact_field=None):
    """Competition ranks with tolerance ties and a lexical display order.

    A group contains scores within RANK_TOLERANCE of its best score, avoiding
    chained near-equalities. Equal ranks express ties; lexical order only
    chooses a reproducible representative and does not claim extra precision.
    """
    value = (lambda r: Fraction(r[exact_field])) if exact_field else (lambda r: r[objective])
    tolerance = 0 if exact_field else RANK_TOLERANCE
    ordered = sorted(rows, key=lambda r: (-value(r) if maximize else value(r), r[identity]))
    result = []
    while ordered:
        anchor = value(ordered[0])
        count = 1
        while count < len(ordered) and abs(value(ordered[count]) - anchor) <= tolerance:
            count += 1
        group = sorted(ordered[:count], key=lambda r: r[identity])
        rank = len(result) + 1
        for row in group:
            row[rank_field] = rank
        result.extend(group)
        ordered = ordered[count:]
    return result


def compare_query_objectives(ps, n_grid: int = 21):
    """Rank every unordered pair by (i) VWQ width and (ii) adversarial reweight value."""
    ps = tuple(float(x) for x in ps)
    k = len(ps)
    rules = enumerate_rules(k)
    base = baseline_margins_only(ps, rules=rules)
    rows = []
    for pair in combinations(range(k), 2):
        width = majority_query_width(ps, pair)
        adv = adversarial_query_value(ps, pair, n_grid=n_grid, rules=rules)
        rows.append(
            {
                "pair": f"{pair[0]}-{pair[1]}",
                "i": pair[0],
                "j": pair[1],
                "vwq_worst_width": width,
                "adv_weighted_guarantee": adv["adv_weighted_guarantee"],
                "gain_vs_singleton": adv["adv_weighted_guarantee"] - base["best_single"],
                "gain_vs_margin_majority": adv["adv_weighted_guarantee"] - base["majority_lower"],
                "adv_q": adv["adv_q"],
                "adv_rule_id": adv["adv_rule_id"],
                "adv_weights": ";".join(adv["adv_weights"]),
                "max_majority_width_on_grid": adv["max_majority_width"],
            }
        )
    # Rankings: lower width better for VWQ; higher guarantee better for reweight.
    by_width = rank_objective(rows, "vwq_worst_width", "rank_vwq", identity="pair")
    by_weight = rank_objective(rows, "adv_weighted_guarantee", "rank_reweight", identity="pair", maximize=True)
    width_best = {r["pair"] for r in rows if r["rank_vwq"] == 1}
    weight_best = {r["pair"] for r in rows if r["rank_reweight"] == 1}
    reversal = width_best.isdisjoint(weight_best)
    return {
        "ps": ps,
        "baseline": base,
        "pairs": rows,
        "best_vwq_pair": by_width[0]["pair"],
        "best_reweight_pair": by_weight[0]["pair"],
        "ranking_reversal": reversal,
        "rank_tolerance": RANK_TOLERANCE,
    }


def certified_k3_single_pair_gain(ps=(0.6, 0.7, 0.8), pair=(0, 2), q=None):
    """Certify a specified single-pair result; a strict gain is not assumed.

    For K=3 the rule class is {dictators, majority}. With q = P(Z_i=Z_j=1) fixed,
    we certify each rule's lower bound and compare to max p_k.
    """
    ps = tuple(rational(x) for x in ps)
    i, j = pair
    lo, hi = max(Fraction(0), ps[i] + ps[j] - 1), min(ps[i], ps[j])
    if q is None:
        q = (2 * lo + hi) / 3
    else:
        q = rational(q)
    known = {pair: q}
    rules = enumerate_rules(3)
    opt = optimize_weights(ps, pair_moments=known, rules=rules, certify=True)
    maj = fixed_rule_bounds(ps, majority_payoff(3), pair_moments=known, certify=True)
    return {
        "ps": [str(x) for x in ps],
        "pair": list(pair),
        "q": str(q),
        "frechet": [str(lo), str(hi)],
        "best_single": str(max(ps)),
        "majority_lower_exact": maj["lower"]["certificate"]["primal_value"] if maj.get("lower", {}).get("certificate", {}).get("verified") else None,
        "weighted_exact": opt.get("exact_guarantee"),
        "weights": [str(w) for w in opt["best_rule"].weights],
        "rule_id": opt["best_rule"].rule_id,
        "all_certified": opt.get("all_lower_bounds_exactly_certified", False),
        "strict_gain_over_singleton": (
            opt.get("exact_guarantee") is not None
            and Fraction(opt["exact_guarantee"]) > max(ps)
        ),
    }


def monotone_add_model_counterexample():
    """Legacy diagnostic name: added models cannot hurt this allowed rule class.

    Compare K=3 on (p0,p1,p2) querying (0,1) vs K=5 padding two weak models
    and querying the same pair. Zero weights retain every old rule, so a
    genuine decrease is impossible. These differing grids are only a numerical
    diagnostic, not a counterexample to that monotonicity.
    """
    p3 = (0.72, 0.78, 0.85)
    p5 = (0.72, 0.78, 0.85, 0.55, 0.55)
    r3 = adversarial_query_value(p3, (0, 1), n_grid=21)
    r5 = adversarial_query_value(p5, (0, 1), n_grid=17)
    return {
        "K3_ps": p3,
        "K5_ps": p5,
        "K3_adv_guarantee": r3["adv_weighted_guarantee"],
        "K5_adv_guarantee": r5["adv_weighted_guarantee"],
        "hurt_by_adding_weak_models": r5["adv_weighted_guarantee"] + 1e-9 < r3["adv_weighted_guarantee"],
        "K3_adv_q": r3["adv_q"],
        "K5_adv_q": r5["adv_q"],
    }
