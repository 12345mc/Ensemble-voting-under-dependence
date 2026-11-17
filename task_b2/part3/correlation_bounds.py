"""K=3 majority accuracy with equal marginals and equal pairwise moments.

The analytic calculation and attaining distributions use rational arithmetic.
The independent numerical check optimizes over all eight joint states, with
three individual marginal and three individual pair constraints. It does not
assume exchangeability or use the closed-form answer.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import isfinite
from numbers import Real
from pathlib import Path
import csv
import json
import os


def rational(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("expected a finite real number")
    return value if isinstance(value, Fraction) else Fraction(str(value))


def probability(value):
    value = rational(value)
    if not 0 <= value <= 1:
        raise ValueError("a marginal probability must be in [0, 1]")
    return value


def q_range(p):
    p = probability(p)
    return max(Fraction(0), p - Fraction(1, 3), 2 * p - 1), p


def rho_range(p):
    p = probability(p)
    if p in (0, 1):
        raise ValueError("correlation is undefined when the Bernoulli variance is zero")
    q_lo, q_hi = q_range(p)
    return (q_lo - p * p) / (p * (1 - p)), (q_hi - p * p) / (p * (1 - p))


def bounds_pq(p, q):
    """Return exact feasible t interval and majority bounds; flag empty sets.

    q is E[Z_i Z_j], not a correlation. Finite but impossible moments (including
    q outside [0,1]) are flagged infeasible rather than clipped or optimized.
    """
    p, q = probability(p), rational(q)
    lo = max(Fraction(0), 2 * q - p)
    hi = min(q, 1 - 3 * p + 3 * q)
    feasible = lo <= hi
    return {
        "p": p, "q": q, "feasible": feasible,
        "t_lower": lo, "t_upper": hi,
        "A_min": 3 * q - 2 * hi if feasible else None,
        "A_max": 3 * q - 2 * lo if feasible else None,
        "width": 2 * (hi - lo) if feasible else None,
    }


def bounds_prho(p, rho):
    p, rho = probability(p), rational(rho)
    if p in (0, 1):
        raise ValueError("use p,q moments at p=0 or 1; correlation is undefined")
    if not -1 <= rho <= 1:
        raise ValueError("a correlation coefficient must be in [-1, 1]")
    return bounds_pq(p, p * p + rho * p * (1 - p))


def distribution(p, q, t):
    """All eight joint atom probabilities, including zero-probability states."""
    data = bounds_pq(p, q)
    t = rational(t)
    if not data["feasible"] or not data["t_lower"] <= t <= data["t_upper"]:
        raise ValueError("incompatible p,q,t: there is no such joint distribution")
    p, q = data["p"], data["q"]
    per_atom = (1 - 3 * p + 3 * q - t, p - 2 * q + t, q - t, t)
    return {z: per_atom[sum(z)] for z in product((0, 1), repeat=3)}


def attaining_distributions(p, q):
    data = bounds_pq(p, q)
    if not data["feasible"]:
        raise ValueError("incompatible p,q: the feasible set is empty")
    return {
        "minimum": distribution(p, q, data["t_upper"]),
        "maximum": distribution(p, q, data["t_lower"]),
    }


def inspect_distribution(p, q, law):
    p, q = probability(p), rational(q)
    assert set(law) == set(product((0, 1), repeat=3))
    assert all(mass >= 0 for mass in law.values())
    assert sum(law.values()) == 1
    for i in range(3):
        assert sum(mass * z[i] for z, mass in law.items()) == p
    for i, j in combinations(range(3), 2):
        assert sum(mass * z[i] * z[j] for z, mass in law.items()) == q
    accuracy = sum(mass for z, mass in law.items() if sum(z) >= 2)
    assert accuracy == 3 * q - 2 * law[(1, 1, 1)]
    return accuracy


@lru_cache(maxsize=None)
def _lp_arrays(k):
    import numpy as np
    states = np.array(list(product((0, 1), repeat=k)), dtype=float)
    pairs = tuple(combinations(range(k), 2))
    rows = [np.ones(2**k), *states.T]
    rows.extend(states[:, i] * states[:, j] for i, j in pairs)
    objective = (states.sum(axis=1) >= (k + 1) // 2).astype(float)
    return np.array(rows), objective, pairs


def joint_lp_bounds(ps, pair_moments):
    """Full-joint LP for positive odd K and all specified pairwise moments.

    This general formulation has 2**K variables. Part 3 verifies it at K=3;
    larger-K computational experiments are left for Part 4.
    Pair keys must be exactly (i,j), i<j, using zero-based indices.
    """
    import numpy as np
    from scipy.optimize import linprog
    ps = tuple(probability(p) for p in ps)
    if not ps or len(ps) % 2 != 1:
        raise ValueError("K must be positive and odd")
    a_eq, objective, pairs = _lp_arrays(len(ps))
    if set(pair_moments) != set(pairs):
        raise ValueError("provide exactly one moment for each distinct unordered pair")
    qs = [rational(pair_moments[key]) for key in pairs]
    b_eq = np.array([1.0] + [float(p) for p in ps] + [float(q) for q in qs])
    lower = linprog(objective, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if lower.status == 2:
        return {"feasible": False, "A_min": None, "A_max": None, "max_residual": None}
    if not lower.success:
        raise RuntimeError(lower.message)
    upper = linprog(-objective, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not upper.success:
        raise RuntimeError(upper.message)
    residual = max(float(np.max(np.abs(a_eq @ result.x - b_eq))) for result in (lower, upper))
    assert residual < 1e-8
    assert min(float(result.x.min()) for result in (lower, upper)) >= -1e-8
    return {"feasible": True, "A_min": float(lower.fun), "A_max": -float(upper.fun),
            "max_residual": residual}


def symmetric_lp_bounds(p, q):
    return joint_lp_bounds([p] * 3, {(0, 1): q, (0, 2): q, (1, 2): q})


def example_cases():
    return {
        "p50_rho0": (Fraction(1, 2), Fraction(0)),
        "p70_rho0": (Fraction(7, 10), Fraction(0)),
        "p70_min_feasible_rho": (Fraction(7, 10), Fraction(-3, 7)),
        "p70_part2_worst_rho": (Fraction(7, 10), Fraction(2, 7)),
        "p70_rho1": (Fraction(7, 10), Fraction(1)),
        "p50_rho_minus_04_INFEASIBLE": (Fraction(1, 2), Fraction(-2, 5)),
    }


def verify():
    # Broad p,q grid, the exact feasible boundaries, and nearby infeasible points.
    cases = {(Fraction(i, 30), Fraction(j, 60)) for i in range(31) for j in range(61)}
    for i in range(61):
        p = Fraction(i, 60)
        q_lo, q_hi = q_range(p)
        for q in (q_lo, q_hi):
            cases.add((p, q))
            cases.add((p, q - Fraction(1, 1000)))
            cases.add((p, q + Fraction(1, 1000)))
    rho_grid_cases = 0
    for i in range(1, 20):
        for j in range(-20, 21):
            p, rho = Fraction(i, 20), Fraction(j, 20)
            data = bounds_prho(p, rho)
            rlo, rhi = rho_range(p)
            assert data["feasible"] == (rlo <= rho <= rhi)
            cases.add((p, data["q"]))
            rho_grid_cases += 1
    feasible = infeasible = 0
    max_gap = max_residual = 0.0
    for p, q in sorted(cases):
        data = bounds_pq(p, q)
        q_lo, q_hi = q_range(p)
        assert data["feasible"] == (q_lo <= q <= q_hi)
        lp = symmetric_lp_bounds(p, q)
        assert data["feasible"] == lp["feasible"], (p, q, data, lp)
        if not data["feasible"]:
            infeasible += 1
            continue
        feasible += 1
        assert 0 <= data["A_min"] <= data["A_max"] <= 1
        assert data["A_min"] == max(q, 6 * p - 3 * q - 2)
        assert data["A_max"] == min(3 * q, 2 * p - q)
        for label, law in attaining_distributions(p, q).items():
            objective = inspect_distribution(p, q, law)
            expected = data["A_min"] if label == "minimum" else data["A_max"]
            assert objective == expected
        mid = (data["t_lower"] + data["t_upper"]) / 2
        assert inspect_distribution(p, q, distribution(p, q, mid)) == (data["A_min"] + data["A_max"]) / 2
        flipped = bounds_pq(1 - p, 1 - 2 * p + q)
        assert flipped["feasible"]
        assert data["A_min"] == 1 - flipped["A_max"]
        assert data["A_max"] == 1 - flipped["A_min"]
        # The new information cannot weaken marginal-only guarantees.
        assert data["A_min"] >= max(Fraction(0), (3 * p - 1) / 2)
        assert data["A_max"] <= min(Fraction(1), 3 * p / 2)
        if q in (q_lo, q_hi):
            assert data["width"] == 0
        else:
            assert data["width"] > 0
        gap = max(abs(lp[key] - float(data[key])) for key in ("A_min", "A_max"))
        assert gap < 1e-8
        max_gap = max(max_gap, gap)
        max_residual = max(max_residual, lp["max_residual"])

    bridge_cases = 0
    for i in range(101):
        p = Fraction(i, 100)
        q = p * p
        independent = distribution(p, q, p**3)
        for state, mass in independent.items():
            s = sum(state)
            assert mass == p**s * (1 - p)**(3 - s)
        assert inspect_distribution(p, q, independent) == 3 * p * p - 2 * p**3
        q_lo, q_hi = q_range(p)
        # Recover Part 2 by minimizing the convex piecewise-linear A_min over q.
        candidates = {q_lo, q_hi}
        kink = (3 * p - 1) / 2
        if q_lo <= kink <= q_hi:
            candidates.add(kink)
        recovered = min(bounds_pq(p, v)["A_min"] for v in candidates)
        assert recovered == max(Fraction(0), (3 * p - 1) / 2)
        bridge_cases += 1

    # p=0 or 1 is handled in moments, never by assigning an artificial rho.
    for p in (0, 1):
        assert bounds_pq(p, p)["A_min"] == p
        try:
            bounds_prho(p, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("undefined correlation was accepted")
    assert (bounds_prho(Fraction(7, 10), 0)["A_min"], bounds_prho(Fraction(7, 10), 0)["A_max"]) == (Fraction(73, 100), Fraction(91, 100))
    assert (bounds_prho(Fraction(1, 2), 0)["A_min"], bounds_prho(Fraction(1, 2), 0)["A_max"]) == (Fraction(1, 4), Fraction(3, 4))
    assert not bounds_prho(Fraction(1, 2), Fraction(-2, 5))["feasible"]
    return {
        "status": "passed", "distinct_p_q_cases": len(cases),
        "feasible_cases_with_exact_constructions_and_two_LP_extrema": feasible,
        "infeasible_cases_confirmed_by_LP": infeasible,
        "exact_attaining_and_midpoint_distributions_checked": 3 * feasible,
        "p_rho_grid_checks": rho_grid_cases,
        "independence_and_Part2_recovery_checks": bridge_cases,
        "max_LP_vs_formula_absolute_error": max_gap,
        "max_LP_equality_constraint_residual": max_residual,
        "scope": "K=3 symmetric moments; full-joint LP has no symmetry constraint. Finite tests supplement the proofs.",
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
    with (out / "example_bounds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "p", "rho_exact", "rho", "q_exact", "feasible", "A_min", "A_max"])
        for name, (p, rho) in example_cases().items():
            data = bounds_prho(p, rho)
            writer.writerow([name, float(p), str(rho), float(rho), str(data["q"]), data["feasible"],
                             float(data["A_min"]) if data["feasible"] else "",
                             float(data["A_max"]) if data["feasible"] else ""])
    with (out / "attaining_distributions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "extremum", "state", "probability_exact", "probability", "majority_correct"])
        for name, (p, rho) in example_cases().items():
            data = bounds_prho(p, rho)
            if not data["feasible"]:
                continue
            for label, law in attaining_distributions(p, data["q"]).items():
                for z, mass in sorted(law.items()):
                    writer.writerow([name, label, "".join(str(b) for b in z), str(mass), float(mass), int(sum(z) >= 2)])
    with (out / "p70_correlation_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["p", "rho", "q", "A_min", "A_max", "width"])
        p = Fraction(7, 10)
        q_lo, q_hi = q_range(p)
        sweep = [bounds_pq(p, q_lo + (q_hi - q_lo) * Fraction(i, 300)) for i in range(301)]
        for row in sweep:
            writer.writerow([float(p), float((row["q"] - p*p)/(p*(1-p))),
                             *[float(row[key]) for key in ("q", "A_min", "A_max", "width")]])

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    fig, ax = plt.subplots(figsize=(8.3, 4.8), layout="constrained")
    p_values = [Fraction(i, 600) for i in range(1, 600)]
    xs = [float(p) for p in p_values]
    lows = [float(rho_range(p)[0]) for p in p_values]
    ax.fill_between(xs, lows, 1, color="#d9e9f5", label="Feasible Bernoulli moments")
    ax.plot(xs, lows, color="#2864a4", lw=2, label="Exact lower correlation boundary")
    ax.axhline(-0.5, ls="--", color="#999999", label="PSD-only lower bound: -0.5")
    ax.scatter([0.5], [-0.4], color="#ba453d", marker="x", s=60, zorder=5)
    ax.annotate("p = 0.5, rho = -0.4: infeasible", xy=(0.5, -0.4), xytext=(0.64, -0.19),
                fontsize=9, ha="center", arrowprops={"arrowstyle": "->", "color": "#ba453d"})
    ax.set(xlabel="Individual accuracy p (0 < p < 1)", ylabel="Common pairwise correlation rho",
           title="K = 3: valid pairwise inputs must admit a joint distribution",
           xlim=(0, 1), ylim=(-0.61, 1.04))
    ax.legend(loc="upper center", fontsize=9)
    ax.grid(alpha=0.16)
    fig.savefig(out / "correlation_feasibility.png")
    fig.savefig(out / "correlation_feasibility.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), layout="constrained")
    p = Fraction(7, 10)
    rhos = [float((row["q"] - p*p)/(p*(1-p))) for row in sweep]
    mins, maxs = ([float(row[key]) for row in sweep] for key in ("A_min", "A_max"))
    axes[0].fill_between(rhos, mins, maxs, color="#d9e9f5", label="Compatible accuracy interval")
    axes[0].plot(rhos, mins, color="#ba453d", lw=2, label="Sharp minimum")
    axes[0].plot(rhos, maxs, color="#2864a4", lw=2, label="Sharp maximum")
    axes[0].axvline(0, color="#999999", ls=":", lw=1)
    axes[0].axhline(0.55, color="#ba453d", ls="--", alpha=0.6, lw=1,
                    label="Marginal-only minimum: 0.55")
    axes[0].scatter([0], [0.784], marker="D", s=45, color="#1b715d", zorder=5)
    axes[0].annotate("Mutual independence: 0.784", xy=(0, 0.784), xytext=(0.23, 0.67),
                     fontsize=9, arrowprops={"arrowstyle": "->", "color": "#1b715d"})
    axes[0].set(title="p = 0.70: correlation constrains the range", xlabel="Common pairwise correlation rho",
                ylabel="Majority accuracy", xlim=(float(Fraction(-3, 7)), 1), ylim=(0.50, 1.025))
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.16)
    y_values = [2, 1, 0]
    intervals = [(0.55, 1.0), (0.73, 0.91), (0.784, 0.784)]
    colors = ["#777777", "#2864a4", "#1b715d"]
    for y, (lo, hi), color in zip(y_values, intervals, colors):
        axes[1].plot([lo, hi], [y, y], color=color, lw=5, solid_capstyle="round")
        axes[1].scatter([lo, hi], [y, y], color=color, s=45, zorder=3)
        if lo == hi:
            axes[1].text(lo, y + 0.17, f"{lo:.3f}", ha="center", fontsize=10)
        else:
            for value in (lo, hi):
                axes[1].text(value, y + 0.17, f"{value:.2f}", ha="center", fontsize=10)
    axes[1].set_yticks(y_values, ["Marginals only", "Marginals + rho = 0", "Mutual independence"])
    axes[1].set(title="More information narrows what is possible", xlabel="Majority accuracy",
                xlim=(0.51, 1.04), ylim=(-0.45, 2.55))
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    axes[1].grid(axis="x", alpha=0.16)
    fig.savefig(out / "correlation_accuracy_bounds.png")
    fig.savefig(out / "correlation_accuracy_bounds.svg")
    plt.close(fig)
    return verification


if __name__ == "__main__":
    print(json.dumps(generate_results(), indent=2))
