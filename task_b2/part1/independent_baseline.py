"""Independent, equal-accuracy majority voting; Python 3.12 or newer.

Run from any directory: python path/to/independent_baseline.py
Outputs are written beside this module, under results/.
"""

from fractions import Fraction
from itertools import product
from math import comb, fsum, isclose, isfinite
from numbers import Integral, Real
from pathlib import Path
import csv
import json
import os


def _validate(k, p):
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 1 or k % 2 == 0:
        raise ValueError("k must be a positive odd integer")
    if isinstance(p, bool) or not isinstance(p, Real) or not isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p must be a finite probability in [0, 1]")


def majority_accuracy(k, p):
    """Binomial-tail probability, evaluated directly for the small K used here.

    This implementation is intended for K <= 101 in these experiments, not
    extreme-size or extreme-tail computation. Fraction inputs give exact results.
    """
    _validate(k, p)
    terms = [comb(k, j) * p**j * (1 - p)**(k - j)
             for j in range((k + 1) // 2, k + 1)]
    return sum(terms, Fraction(0)) if isinstance(p, Fraction) else fsum(terms)


def increment(k, p):
    """Exact expression for A_(k+2)(p) - A_k(p), for odd k."""
    _validate(k, p)
    n = (k - 1) // 2
    return comb(k, n) * (p * (1 - p))**(n + 1) * (2 * p - 1)


def enumerate_accuracy(k, p):
    """Independent verification by enumerating all binary correctness vectors."""
    _validate(k, p)
    total = Fraction(0) if isinstance(p, Fraction) else 0.0
    for outcome in product((0, 1), repeat=k):
        if sum(outcome) >= (k + 1) // 2:
            mass = Fraction(1) if isinstance(p, Fraction) else 1.0
            for bit in outcome:
                mass *= p if bit else 1 - p
            total += mass
    return total


def verify():
    """Exact rational checks plus float checks over the plotting domain.

    These checks validate computation and finite examples; proofs are in the
    accompanying notebook and apply to every positive odd K.
    """
    enum_cases = 0
    for k in (1, 3, 5, 7, 9):
        for j in range(11):
            p = Fraction(j, 10)
            assert majority_accuracy(k, p) == enumerate_accuracy(k, p)
            enum_cases += 1
    exact_cases = 0
    for k in range(1, 32, 2):
        for j in range(21):
            p = Fraction(j, 20)
            a = majority_accuracy(k, p)
            b = majority_accuracy(k + 2, p)
            assert b - a == increment(k, p)
            assert a + majority_accuracy(k, 1 - p) == 1
            if 0 < p < Fraction(1, 2):
                assert b < a
            elif Fraction(1, 2) < p < 1:
                assert b > a
            else:
                assert b == a
            exact_cases += 1
    max_error = 0.0
    float_cases = 0
    for k in range(1, 100, 2):
        for j in range(101):
            p = j / 100
            a, b = majority_accuracy(k, p), majority_accuracy(k + 2, p)
            err = abs((b - a) - increment(k, p))
            max_error = max(max_error, err)
            assert isclose(b - a, increment(k, p), abs_tol=2e-13)
            assert -2e-13 <= a <= 1 + 2e-13
            assert isclose(a + majority_accuracy(k, 1 - p), 1, abs_tol=2e-13)
            float_cases += 1
    assert majority_accuracy(3, Fraction(7, 10)) == Fraction(784, 1000)
    assert majority_accuracy(5, Fraction(7, 10)) == Fraction(83692, 100000)
    return {
        "status": "passed",
        "exact_binary_enumeration_cases": enum_cases,
        "exact_increment_and_symmetry_cases": exact_cases,
        "floating_point_grid_cases": float_cases,
        "maximum_increment_absolute_error": max_error,
        "scope": "Finite computational checks; not a substitute for the proofs.",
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
    probabilities = (0.3, 0.49, 0.5, 0.51, 0.6, 0.7)
    counts = list(range(1, 102, 2))
    with (out / "accuracy_by_k.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["K", "p", "independent_majority_accuracy"])
        writer.writerows((k, p, majority_accuracy(k, p)) for p in probabilities for k in counts)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    colors = ["#ba453d", "#d5973c", "#6c7280", "#9972af", "#299786", "#2864a4"]
    for p, color in zip(probabilities, colors):
        axes[0].plot(counts, [majority_accuracy(k, p) for k in counts],
                     label=f"p = {p:g}", color=color, linewidth=2)
    axes[0].set(xlabel="Number of classifiers K (odd)", ylabel="Majority accuracy",
                title="More classifiers: improvement requires p > 0.5",
                ylim=(-0.025, 1.025), xlim=(1, 101))
    axes[0].legend(ncol=2, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.09))
    ps = [j / 200 for j in range(201)]
    for k, color in zip((1, 3, 11, 51), ("#6c7280", "#d5973c", "#299786", "#2864a4")):
        axes[1].plot(ps, [majority_accuracy(k, p) for p in ps], label=f"K = {k}", color=color, linewidth=2)
    axes[1].set(xlabel="Individual accuracy p", ylabel="Majority accuracy",
                title="The transition sharpens around p = 0.5",
                xlim=(0, 1), ylim=(-0.025, 1.025))
    axes[1].axvline(0.5, color="#b2b5bc", linestyle=":", linewidth=1)
    axes[1].legend(loc="upper left", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.18)
    fig.savefig(out / "independent_baseline.png")
    fig.savefig(out / "independent_baseline.svg")
    plt.close(fig)
    return verification


if __name__ == "__main__":
    print(json.dumps(generate_results(), indent=2))
