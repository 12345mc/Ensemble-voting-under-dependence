"""Sharp marginal-only majority bounds and explicit attaining distributions.

Run: python worst_case_dependence.py
Proofs and scope are documented in part2_worst_case_dependence.ipynb.
Closed forms use exact rational arithmetic. The independent cross-check solves
the full 2**K-state linear program using scipy.optimize.linprog.
"""

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import ceil, comb, floor, isfinite
from numbers import Integral, Real
from pathlib import Path
import csv
import json
import os
import random


def probability(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("probabilities must be finite real numbers in [0, 1]")
    q = value if isinstance(value, Fraction) else Fraction(str(value))
    if not 0 <= q <= 1:
        raise ValueError("probabilities must be in [0, 1]")
    return q


def marginals(values):
    ps = tuple(probability(v) for v in values)
    if not ps or len(ps) % 2 != 1:
        raise ValueError("the number of classifiers must be positive and odd")
    return ps


def equal_bound(k, p):
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 1 or k % 2 != 1:
        raise ValueError("k must be a positive odd integer")
    p = probability(p)
    m = (k + 1) // 2
    return max(Fraction(0), (k * p - m + 1) / (k - m + 1))


def sharp_bound(values):
    """Exact minimum majority accuracy given all marginal accuracies.

    Descending order is used: max(0, max_j (top_j_sum - m + 1)/(j-m+1)).
    Sorting costs O(K log K); the remaining scan is linear.
    """
    ps = sorted(marginals(values), reverse=True)
    m = (len(ps) + 1) // 2
    prefix = Fraction(0)
    best = Fraction(0)
    for j, p in enumerate(ps, 1):
        prefix += p
        if j >= m:
            best = max(best, (prefix - m + 1) / (j - m + 1))
    return best


def mean_only_bound(values):
    ps = marginals(values)
    return equal_bound(len(ps), sum(ps) / len(ps))


def independent_accuracy(values):
    """Poisson-binomial convolution, also valid for unequal independent p_i."""
    ps = marginals(values)
    pmf = [Fraction(1)]
    for p in ps:
        new = [Fraction(0)] * (len(pmf) + 1)
        for j, mass in enumerate(pmf):
            new[j] += mass * (1 - p)
            new[j + 1] += mass * p
        pmf = new
    return sum(pmf[(len(ps) + 1) // 2:], Fraction(0))


def equal_attaining_distribution(k, p):
    """Exchangeable attaining distribution; explicit enumeration for small K.

    Uses adjacent losing layers below the zero-bound threshold, or layers
    m-1 and K above it. Do not use this enumerator for large K.
    """
    p = probability(p)
    alpha = equal_bound(k, p)
    m = (k + 1) // 2
    if alpha > 0:
        layers = {m - 1: 1 - alpha, k: alpha}
    else:
        mu = k * p
        r, delta = floor(mu), mu - floor(mu)
        layers = {r: 1 - delta}
        if delta:
            layers[r + 1] = delta
    law = defaultdict(Fraction)
    for count, mass in layers.items():
        if not mass:
            continue
        for ones in combinations(range(k), count):
            z = tuple(int(i in ones) for i in range(k))
            law[z] += mass / comb(k, count)
    return dict(law)


def systematic_distribution(values):
    """Construct a law with marginals q and sum in {floor(sum q), ceil(sum q)}.

    Put adjacent intervals of lengths q_i on the real line and place the
    lattice U + Z through them, U uniform on [0,1). Interval lengths <= 1
    guarantee zero or one point per interval (up to measure-zero endpoints).
    Fractional interval endpoints partition U into finitely many outcomes.
    """
    qs = tuple(probability(v) for v in values)
    edges = [Fraction(0)]
    for q in qs:
        edges.append(edges[-1] + q)
    breaks = sorted({Fraction(0), Fraction(1)} | {x - floor(x) for x in edges})
    law = defaultdict(Fraction)
    for lo, hi in zip(breaks, breaks[1:]):
        u = (lo + hi) / 2
        z = tuple(ceil(b - u) - ceil(a - u) for a, b in zip(edges, edges[1:]))
        assert all(bit in (0, 1) for bit in z)
        law[z] += hi - lo
    return dict(law)


def attaining_distribution(values):
    """Construct an exact minimizer without invoking a numerical LP solver."""
    ps = marginals(values)
    alpha = sharp_bound(ps)
    if alpha in (0, 1):
        return systematic_distribution(ps)
    q_win = tuple(min(p, alpha) / alpha for p in ps)
    q_lose = tuple(max(p - alpha, 0) / (1 - alpha) for p in ps)
    m = (len(ps) + 1) // 2
    assert sum(q_win) >= m
    assert sum(q_lose) <= m - 1
    law = defaultdict(Fraction)
    for z, mass in systematic_distribution(q_win).items():
        assert sum(z) >= m
        law[z] += alpha * mass
    for z, mass in systematic_distribution(q_lose).items():
        assert sum(z) < m
        law[z] += (1 - alpha) * mass
    return dict(law)


def inspect_distribution(values, law):
    """Exact checks of normalization, nonnegativity, marginals, and objective."""
    ps = marginals(values)
    k, m = len(ps), (len(ps) + 1) // 2
    assert law and all(len(z) == k and all(b in (0, 1) for b in z) for z in law)
    assert all(mass >= 0 for mass in law.values())
    assert sum(law.values()) == 1
    for i, p in enumerate(ps):
        assert sum(mass * z[i] for z, mass in law.items()) == p
    accuracy = sum((mass for z, mass in law.items() if sum(z) >= m), Fraction(0))
    assert accuracy == sharp_bound(ps)
    return accuracy


@lru_cache(maxsize=None)
def _lp_arrays(k):
    import numpy as np
    states = np.array(list(product((0, 1), repeat=k)), dtype=float)
    constraints = np.vstack((np.ones(2**k), states.T))
    objective = (states.sum(axis=1) >= (k + 1) // 2).astype(float)
    return constraints, objective


def lp_minimum(values):
    """Independent full-joint LP check: normalization + marginal constraints."""
    import numpy as np
    from scipy.optimize import linprog
    ps = marginals(values)
    a_eq, c = _lp_arrays(len(ps))
    b_eq = np.array([1.0] + [float(p) for p in ps])
    result = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    residual = float(np.max(np.abs(a_eq @ result.x - b_eq)))
    assert residual < 1e-8 and float(result.x.min()) >= -1e-8
    return float(result.fun), residual


def example_cases():
    return {
        "equal_70_k3": (Fraction(7, 10),) * 3,
        "equal_70_k5": (Fraction(7, 10),) * 5,
        "unequal_same_mean_70": (Fraction(9, 10), Fraction(9, 10), Fraction(3, 10)),
        "equal_75": (Fraction(3, 4),) * 3,
        "unequal_same_mean_75": (Fraction(17, 20), Fraction(17, 20), Fraction(11, 20)),
        "zero_bound": (Fraction(1, 5), Fraction(3, 10), Fraction(2, 5)),
        "guaranteed_majority": (Fraction(1), Fraction(1), Fraction(1, 5)),
    }


def verify():
    """Deterministic grids, seeded rational cases, exact constructions, and LPs."""
    cases = set()
    equal_constructions = 0
    for k in (1, 3, 5, 7, 9):
        for j in range(21):
            p = Fraction(j, 20)
            ps = (p,) * k
            cases.add(ps)
            assert sharp_bound(ps) == equal_bound(k, p)
            inspect_distribution(ps, equal_attaining_distribution(k, p))
            equal_constructions += 1
    grid = [Fraction(j, 5) for j in range(6)]
    cases.update(product(grid, repeat=3))
    for k in (1, 3, 5, 7):
        cases.update(tuple(Fraction(v) for v in bits) for bits in product((0, 1), repeat=k))
    rng = random.Random(20261018)
    for k in (3, 5, 7, 9):
        for _ in range(50):
            cases.add(tuple(Fraction(rng.randrange(101), 100) for _ in range(k)))
    cases.update(example_cases().values())
    max_gap = max_residual = 0.0
    max_support = 0
    for ps in sorted(cases, key=lambda v: (len(v), v)):
        closed = sharp_bound(ps)
        law = attaining_distribution(ps)
        inspect_distribution(ps, law)
        assert closed >= mean_only_bound(ps)
        assert closed <= independent_accuracy(ps)
        lp, residual = lp_minimum(ps)
        gap = abs(lp - float(closed))
        assert gap < 1e-8
        max_gap, max_residual = max(max_gap, gap), max(max_residual, residual)
        max_support = max(max_support, len(law))
    monotonicity_cases = 0
    for k in range(1, 100, 2):
        for j in range(21):
            p = Fraction(j, 20)
            assert equal_bound(k + 2, p) <= equal_bound(k, p)
            if Fraction(1, 2) < p < 1:
                assert equal_bound(k + 2, p) - equal_bound(k, p) == -4 * (1 - p) / ((k + 1) * (k + 3))
            monotonicity_cases += 1
    return {
        "status": "passed",
        "exact_exchangeable_equal_constructions": equal_constructions,
        "exact_general_constructions_and_full_joint_lps": len(cases),
        "equal_bound_monotonicity_checks": monotonicity_cases,
        "max_lp_vs_closed_form_absolute_error": max_gap,
        "max_lp_equality_constraint_residual": max_residual,
        "largest_general_construction_support_in_checks": max_support,
        "seed_for_rational_test_vectors": 20261018,
        "lp_K_values": [1, 3, 5, 7, 9],
        "scope": "Finite exact checks and floating-point LP verification; proofs cover all odd K.",
    }


def generate_results(output_dir=None):
    cache = Path(__file__).resolve().parent / ".matplotlib"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir) if output_dir else Path(__file__).resolve().parent / "results"
    out.mkdir(parents=True, exist_ok=True)
    verification = verify()
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    with (out / "equal_accuracy_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["K", "p", "independent_accuracy", "sharp_worst_accuracy"])
        for p in (Fraction(3, 5), Fraction(7, 10), Fraction(9, 10)):
            for k in range(1, 52, 2):
                writer.writerow([k, float(p), float(independent_accuracy([p] * k)), float(equal_bound(k, p))])
    with (out / "unequal_accuracy_examples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "p_vector", "mean", "mean_only_bound", "sharp_bound", "independent_accuracy"])
        for name, ps in example_cases().items():
            writer.writerow([name, ";".join(str(p) for p in ps), float(sum(ps) / len(ps)),
                             float(mean_only_bound(ps)), float(sharp_bound(ps)), float(independent_accuracy(ps))])
    with (out / "attaining_distributions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "state", "probability_exact", "probability", "majority_correct"])
        for name, ps in example_cases().items():
            law = (equal_attaining_distribution(len(ps), ps[0]) if len(set(ps)) == 1
                   else attaining_distribution(ps))
            for z, mass in sorted(law.items()):
                writer.writerow([name, "".join(str(b) for b in z), str(mass), float(mass), int(sum(z) >= (len(ps) + 1) // 2)])

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    ks = list(range(1, 52, 2))
    p = Fraction(7, 10)
    axes[0].plot(ks, [float(independent_accuracy([p] * k)) for k in ks], color="#2864a4", lw=2.2, label="Independent")
    axes[0].plot(ks, [float(equal_bound(k, p)) for k in ks], color="#ba453d", lw=2.2, label="Worst dependence")
    axes[0].axhline(float(p), color="#777777", ls=":", label="Single classifier: 0.70")
    axes[0].axhline(0.4, color="#ba453d", ls="--", alpha=0.65, label="Worst-case limit: 0.40")
    axes[0].set(title="Same individual accuracy p = 0.70", xlabel="Number of classifiers K (odd)",
                ylabel="Majority accuracy", ylim=(0.35, 1.03), xlim=(1, 51))
    axes[0].legend(loc="center right", bbox_to_anchor=(1, 0.38), fontsize=9)
    ps = [Fraction(j, 200) for j in range(201)]
    for k, color in zip((1, 3, 5, 11), ("#777777", "#d5973c", "#299786", "#2864a4")):
        axes[1].plot([float(x) for x in ps], [float(equal_bound(k, x)) for x in ps],
                     color=color, lw=2, label=f"K = {k}")
    axes[1].set(title="Sharp guarantee with arbitrary dependence", xlabel="Individual accuracy p",
                ylabel="Worst-case majority accuracy", xlim=(0, 1), ylim=(-0.025, 1.025))
    axes[1].legend(loc="upper left", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.savefig(out / "worst_case_comparison.png")
    fig.savefig(out / "worst_case_comparison.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
    vectors = [(Fraction(3, 4),) * 3, (Fraction(17, 20), Fraction(17, 20), Fraction(11, 20))]
    labels = ["(0.75, 0.75, 0.75)", "(0.85, 0.85, 0.55)"]
    for offset, vals, label, color in [(-0.19, [float(mean_only_bound(x)) for x in vectors], "Mean-only lower bound", "#b1b6bf"),
                                      (0.19, [float(sharp_bound(x)) for x in vectors], "Sharp marginal bound", "#2864a4")]:
        bars = ax.bar([i + offset for i in range(2)], vals, width=0.36, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xticks([0, 1], labels)
    ax.set(title="Same mean accuracy 0.75, different guarantees", xlabel="Individual accuracies",
           ylabel="Worst-case accuracy / lower bound", ylim=(0, 0.87))
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    fig.savefig(out / "unequal_accuracy_comparison.png")
    fig.savefig(out / "unequal_accuracy_comparison.svg")
    plt.close(fig)
    return verification


if __name__ == "__main__":
    print(json.dumps(generate_results(), indent=2))
