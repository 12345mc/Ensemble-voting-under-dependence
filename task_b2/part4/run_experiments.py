"""Reproduce the unified Part 4 checks, experiments, tables, and figures.

The sibling Part 1-3 Python files are used as independent reference formulas.
Keep the task_b2 folder structure when reproducing this notebook.
"""

from fractions import Fraction
from itertools import combinations
from pathlib import Path
import csv
import json
import os
import random
import sys

import numpy as np

from ensemble_lp import (
    all_pairs, correlations_to_moments, independent_accuracy, majority_bounds,
    reference_mixture, state_table, symmetric_bounds,
)

BASE = Path(__file__).resolve().parent
for name in ("part1", "part2", "part3"):
    sys.path.insert(0, str(BASE.parent / name))
from independent_baseline import majority_accuracy as part1_accuracy
from worst_case_dependence import sharp_bound, example_cases as part2_examples
from correlation_bounds import bounds_pq, q_range


class Audit:
    def __init__(self):
        self.counts = {}
        self.max_comparison_error = 0.0
        self.diagnostics = {"primal_equality_residual": 0.0, "negative_mass_violation": 0.0,
                            "dual_inequality_violation": 0.0, "primal_dual_gap": 0.0}
        self.feasible_optimizations = 0
        self.infeasible_optimizations = 0

    def count(self, name):
        self.counts[name] = self.counts.get(name, 0) + 1

    def observe(self, result):
        if result.feasible:
            self.feasible_optimizations += 1
            for name, value in result.diagnostics.items():
                self.diagnostics[name] = max(self.diagnostics[name], value)
        else:
            self.infeasible_optimizations += 1
        return result

    def close(self, left, right):
        error = abs(float(left) - float(right))
        self.max_comparison_error = max(self.max_comparison_error, error)
        assert error <= 1e-7, (left, right, error)


def _csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def regression_checks(audit):
    # Closed binomial tail versus convolution, including p=0,1 and p=1/2.
    for k in (1, 3, 5, 7, 11, 21, 51):
        for p in (0, .1, .3, .5, .7, .9, 1):
            audit.close(independent_accuracy([p] * k), part1_accuracy(k, p))
            audit.count("independent_baseline_comparisons")

    cases = set(part2_examples().values())
    for k in (1, 3, 5, 7, 9):
        for p in (Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(7, 10), Fraction(1)):
            cases.add((p,) * k)
    rng = random.Random(20261018)
    for k in (3, 5, 7):
        for _ in range(12):
            cases.add(tuple(Fraction(rng.randrange(21), 20) for _ in range(k)))
    for ps in sorted(cases, key=lambda x: (len(x), x)):
        result = audit.observe(majority_bounds(ps))
        assert result.feasible
        audit.close(result.minimum, sharp_bound(ps))
        audit.close(result.maximum, 1 - sharp_bound([1 - p for p in ps]))
        audit.count("marginal_only_closed_form_comparisons")

    cases = set()
    for p in (Fraction(0), Fraction(1, 10), Fraction(1, 3), Fraction(1, 2),
              Fraction(7, 10), Fraction(2, 3), Fraction(9, 10), Fraction(1)):
        lo, hi = q_range(p)
        for q in (lo, hi, (lo + hi) / 2, p*p, lo - Fraction(1, 100), hi + Fraction(1, 100)):
            cases.add((p, q))
    cases.add((Fraction(1, 2), Fraction(3, 20)))  # PSD but not jointly feasible.
    for p, q in sorted(cases):
        expected = bounds_pq(p, q)
        full = audit.observe(majority_bounds([p] * 3, all_pairs(3, q)))
        reduced = audit.observe(symmetric_bounds(3, p, q))
        assert full.feasible == reduced.feasible == expected["feasible"]
        if full.feasible:
            for result in (full, reduced):
                audit.close(result.minimum, expected["A_min"])
                audit.close(result.maximum, expected["A_max"])
        audit.count("K3_correlation_closed_form_comparisons")

    # Constant variables use pair moments, while their correlations are undefined.
    ps = [0, 1, 1]
    moments = {(i, j): ps[i]*ps[j] for i, j in combinations(range(3), 2)}
    result = audit.observe(majority_bounds(ps, moments))
    audit.close(result.minimum, 1)
    audit.close(result.maximum, 1)
    try:
        correlations_to_moments(ps, {(0, 1): 0})
    except ValueError:
        pass
    else:
        raise AssertionError("undefined correlation accepted")
    audit.count("degenerate_marginal_handling")


def scale_experiments(audit, out):
    comparison_rows = []
    for k in (3, 5, 7, 9, 11, 13):
        for rho in (None, 0.0, 0.2):
            q = None if rho is None else .7**2 + rho*.7*.3
            full = audit.observe(majority_bounds([.7] * k, None if q is None else all_pairs(k, q)))
            reduced = audit.observe(symmetric_bounds(k, .7, q))
            assert full.feasible and reduced.feasible
            audit.close(full.minimum, reduced.minimum)
            audit.close(full.maximum, reduced.maximum)
            audit.count("full_vs_symmetric_comparisons")
            comparison_rows.append({
                "K": k, "p": .7, "rho": "unknown" if rho is None else rho,
                "full_variables": full.variables, "reduced_variables": reduced.variables,
                "full_equalities": full.equalities, "reduced_equalities": reduced.equalities,
                "full_min": full.minimum, "reduced_min": reduced.minimum,
                "full_max": full.maximum, "reduced_max": reduced.maximum,
                "full_solve_seconds": full.elapsed_seconds,
                "reduced_solve_seconds": reduced.elapsed_seconds,
            })
    _csv(out / "full_vs_symmetric.csv", comparison_rows)

    rows, witnesses = [], []
    for k in range(3, 102, 2):
        marginal_min = float(sharp_bound([Fraction(7, 10)] * k))
        for rho in (0.0, 0.2):
            q = .7**2 + rho*.7*.3
            result = audit.observe(symmetric_bounds(k, .7, q))
            assert result.feasible and result.minimum >= marginal_min - 1e-7
            independent = independent_accuracy([.7] * k)
            if rho == 0:
                assert result.minimum - 1e-7 <= independent <= result.maximum + 1e-7
            rows.append({"K": k, "p": .7, "rho": rho, "q": q,
                         "marginal_min": marginal_min, "pair_min": result.minimum,
                         "pair_max": result.maximum, "pair_width": result.width,
                         "independent_reference": independent,
                         "independence_compatible": rho == 0,
                         "reduced_variables": result.variables})
            for label, weights in (("minimum", result.lower_weights), ("maximum", result.upper_weights)):
                for s, mass in enumerate(weights):
                    witnesses.append({"K": k, "p": .7, "rho": rho,
                                      "extremum": label, "S": s, "P_S": float(mass)})
    _csv(out / "larger_K_bounds.csv", rows)
    _csv(out / "symmetric_attaining_count_distributions.csv", witnesses)
    return rows


def unequal_experiments(audit, out):
    ps = [.55, .60, .65, .70, .75, .80, .85]
    rows, witness_rows, moment_rows = [], [], []
    reference_by_lambda = {}
    main = None
    for lam in (0.0, .35, .7):
        reference, moments, actual = reference_mixture(ps, lam)
        reference_by_lambda[lam] = actual
        expected_actual = (1 - lam)*independent_accuracy(ps) + lam*.7
        audit.close(actual, expected_actual)
        audit.count("reference_joint_distribution_checks")
        previous = None
        for level, known in (("marginals", {}),
                             ("chain_pairs", {(i, i+1): moments[(i, i+1)] for i in range(6)}),
                             ("all_pairs", moments)):
            result = audit.observe(majority_bounds(ps, known))
            assert result.feasible
            assert result.minimum - 1e-7 <= actual <= result.maximum + 1e-7
            if previous is not None:
                assert result.minimum >= previous.minimum - 1e-7
                assert result.maximum <= previous.maximum + 1e-7
                audit.count("nested_information_checks")
            rows.append({"lambda": lam, "K": 7, "p_vector": ";".join(str(p) for p in ps),
                         "information": level, "known_pair_count": len(known),
                         "minimum": result.minimum, "maximum": result.maximum,
                         "width": result.width, "reference_accuracy": actual})
            previous = result
            if lam == .35 and level == "all_pairs":
                main = (ps, reference, moments, actual, result)
            if lam == .35:
                for label, weights in (("minimum", result.lower_weights), ("maximum", result.upper_weights)):
                    for z, mass in zip(state_table(7), weights):
                        witness_rows.append({"information": level, "extremum": label,
                                             "state": "".join(str(int(bit)) for bit in z),
                                             "probability": float(mass)})
        for (i, j), q in sorted(moments.items()):
            rho = (q - ps[i]*ps[j]) / np.sqrt(ps[i]*(1-ps[i])*ps[j]*(1-ps[j]))
            moment_rows.append({"lambda": lam, "i": i, "j": j, "p_i": ps[i], "p_j": ps[j],
                                "q_ij": q, "rho_ij": float(rho)})
            converted = correlations_to_moments(ps, {(i, j): rho})
            audit.close(converted[(i, j)], q)
            audit.count("correlation_conversion_checks")
        if lam == .35:
            for z, mass in zip(state_table(7), reference):
                witness_rows.append({"information": "full_reference_law", "extremum": "reference",
                                     "state": "".join(str(int(bit)) for bit in z), "probability": float(mass)})

    # Same full-pair problem under a different classifier ordering.
    ps, _, moments, _, main_result = main
    perm = [6, 0, 5, 1, 4, 2, 3]
    perm_ps = [ps[i] for i in perm]
    perm_q = {(i, j): moments[tuple(sorted((perm[i], perm[j])))] for i, j in combinations(range(7), 2)}
    reordered = audit.observe(majority_bounds(perm_ps, perm_q))
    audit.close(reordered.minimum, main_result.minimum)
    audit.close(reordered.maximum, main_result.maximum)
    audit.count("classifier_permutation_check")
    _csv(out / "unequal_nested_information.csv", rows)
    _csv(out / "unequal_attaining_joint_distributions.csv", witness_rows)
    _csv(out / "unequal_pair_moments.csv", moment_rows)
    return rows, reference_by_lambda


def make_figures(out, scale_rows, unequal_rows):
    os.environ.setdefault("MPLCONFIGDIR", str(BASE / ".matplotlib"))
    (BASE / ".matplotlib").mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, rho in zip(axes, (0.0, 0.2)):
        rows = [row for row in scale_rows if row["rho"] == rho]
        ks = [row["K"] for row in rows]
        ax.fill_between(ks, [row["pair_min"] for row in rows], [row["pair_max"] for row in rows],
                        color="#d9e9f5", label="Pair-informed feasible interval")
        ax.plot(ks, [row["pair_min"] for row in rows], color="#2864a4", lw=2.2, label="Pair-informed minimum")
        ax.plot(ks, [row["pair_max"] for row in rows], color="#2864a4", lw=1.5, ls=":", label="Pair-informed maximum")
        ax.plot(ks, [row["marginal_min"] for row in rows], color="#ba453d", lw=2, label="Marginal-only minimum")
        if rho == 0:
            ax.plot(ks, [row["independent_reference"] for row in rows], color="#299786", lw=1.8,
                    ls="--", label="Mutual independence (rho = 0)")
        ax.set_xscale("log")
        ax.set_xticks([3, 5, 9, 25, 51, 101])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set(title=f"p = 0.70, all pair correlations = {rho:g}", xlabel="Number of classifiers K (log scale)",
               xlim=(3, 101), ylim=(0.35, 1.025))
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Majority accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(out / "larger_K_information_bounds.png")
    fig.savefig(out / "larger_K_information_bounds.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained")
    main = [row for row in unequal_rows if row["lambda"] == .35]
    colors = ["#777777", "#d5973c", "#2864a4"]
    for y, row, color in zip([2, 1, 0], main, colors):
        lo, hi = row["minimum"], row["maximum"]
        axes[0].plot([lo, hi], [y, y], color=color, lw=5, solid_capstyle="round")
        axes[0].scatter([lo, hi], [y, y], color=color, s=40)
        axes[0].scatter([row["reference_accuracy"]], [y], color="#1b715d", marker="D", s=40, zorder=4)
        for value in (lo, hi):
            axes[0].text(value, y + .16, f"{value:.3f}", ha="center", fontsize=10)
    axes[0].set_yticks([2, 1, 0], ["Marginals only", "+ 6 chain pairs", "+ all 21 pairs"])
    axes[0].set(title="Unequal accuracies: lambda = 0.35", xlabel="Majority accuracy",
                xlim=(.43, 1.04), ylim=(-.45, 2.5))
    axes[0].spines["left"].set_visible(False)
    axes[0].tick_params(axis="y", length=0)
    axes[0].grid(axis="x", alpha=.16)
    axes[0].text(.81717875, -.35, "Diamond: reference law = 0.81718", ha="center", fontsize=9, color="#1b715d")
    for lam, color in zip((0, .35, .7), ("#2864a4", "#d5973c", "#299786")):
        rows = [row for row in unequal_rows if row["lambda"] == lam]
        axes[1].plot([row["known_pair_count"] for row in rows], [row["width"] for row in rows],
                     color=color, marker="o", lw=2, label=f"lambda = {lam:g}")
    axes[1].set(title="Nested information shrinks each scenario's range", xlabel="Number of known pairs",
                ylabel="Accuracy interval width", ylim=(0, .58))
    axes[1].set_xticks([0, 6, 21])
    axes[1].legend(loc="lower left", fontsize=9)
    axes[1].grid(alpha=.18)
    fig.savefig(out / "unequal_information_bounds.png")
    fig.savefig(out / "unequal_information_bounds.svg")
    plt.close(fig)


def run_all(output_dir=None):
    out = Path(output_dir) if output_dir else BASE / "results"
    out.mkdir(parents=True, exist_ok=True)
    audit = Audit()
    regression_checks(audit)
    scale_rows = scale_experiments(audit, out)
    unequal_rows, _ = unequal_experiments(audit, out)
    make_figures(out, scale_rows, unequal_rows)
    summary = {
        "status": "passed", "checks_by_type": audit.counts,
        "feasible_LP_problem_instances": audit.feasible_optimizations,
        "infeasible_LP_problem_instances": audit.infeasible_optimizations,
        "max_formula_or_cross_solver_absolute_error": audit.max_comparison_error,
        "worst_numerical_diagnostics": audit.diagnostics,
        "largest_full_joint_K_tested": 13,
        "largest_symmetric_K_tested": 101,
        "seed_for_rational_regression_vectors": 20261018,
        "numerical_acceptance_tolerance": 1e-7,
        "scope": "Numerical LP validation, with exact prior formulas where available. Symmetric reduction is proved in the notebook.",
    }
    (out / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary, scale_rows, unequal_rows


if __name__ == "__main__":
    summary, _, _ = run_all()
    print(json.dumps(summary, indent=2))
