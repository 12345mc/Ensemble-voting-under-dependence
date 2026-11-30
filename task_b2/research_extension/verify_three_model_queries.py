"""Exact finite checks for the three-classifier bounds and query policies.

Run with Python 3 from any directory. Probabilities in the exhaustive check
are integer multiples of 1/10. The heterogeneous example uses units of 1/20.
"""

from fractions import Fraction
from itertools import combinations, permutations, product


# Three-input query tree, in units of 1/20. Pair coordinates are 12, 13, 23.
EXAMPLE_MARGINAL_ERRORS = (4, 8, 10)
EXAMPLE_PAIR_ERRORS = ((1, 3, 0), (3, 0, 1), (0, 0, 2))


def joint_laws(units):
    """Enumerate allocations to the empty, three single, three double and triple error sets."""
    for dividers in combinations(range(units + 7), 7):
        boundaries = (-1, *dividers, units + 7)
        yield tuple(b - a - 1 for a, b in zip(boundaries, boundaries[1:]))


def verify_grid(units=10):
    intervals = {}
    law_count = 0
    for empty, a, b, c, ab, ac, bc, abc in joint_laws(units):
        errors = (a + ab + ac + abc, b + ab + bc + abc, c + ac + bc + abc)
        pairs = (ab + abc, ac + abc, bc + abc)
        accuracy = empty + a + b + c
        lo, hi = intervals.get((errors, pairs), (accuracy, accuracy))
        intervals[errors, pairs] = (min(lo, accuracy), max(hi, accuracy))
        law_count += 1

    for (errors, pairs), (lo, hi) in intervals.items():
        ab, ac, bc = pairs
        base = units - sum(pairs)
        triple_min = max(0, ab + ac - errors[0], ab + bc - errors[1], ac + bc - errors[2])
        triple_max = min(*pairs, units - sum(errors) + sum(pairs))
        assert (lo, hi) == (base + 2 * triple_min, base + 2 * triple_max)
        best_single = units - min(errors)
        assert max(best_single, lo) == max(best_single, base)

    history_count = 0
    for size in (0, 1, 2):
        for observed in combinations(range(3), size):
            histories = {}
            for (errors, pairs), (lo, _) in intervals.items():
                answers = tuple(pairs[i] for i in observed)
                full_value = max(units - min(errors), lo)
                low, high = histories.get((errors, answers), (lo, full_value))
                histories[errors, answers] = (min(low, lo), max(high, full_value))
            for (errors, answers), (majority_low, full_high) in histories.items():
                best_single = units - min(errors)
                assert max(best_single, majority_low) == best_single
                gain = max(0, min(errors) - max(sum(answers), sum(errors) - units))
                assert full_high - best_single == gain
            history_count += len(histories)
    return law_count, len(intervals), history_count


def verify_mean_example():
    # Edges are ordered 12, 13, 23. Each row is a feasible input with probability 1/3.
    inputs = EXAMPLE_PAIR_ERRORS
    errors = EXAMPLE_MARGINAL_ERRORS
    for ab, ac, bc in inputs:
        doubles = ab + ac + bc
        singles = (errors[0] - ab - ac, errors[1] - ab - bc, errors[2] - ac - bc)
        empty = 20 - sum(errors) + doubles
        masses = (empty, *singles, ab, ac, bc, 0)
        assert min(masses) >= 0 and sum(masses) == 20

    def query_count(row, first, second):
        if row[first] >= min(errors):
            return 1
        return 2 if row[first] + row[second] >= min(errors) else 3

    fixed = min(sum(query_count(row, first, second) for row in inputs)
                for first, second in permutations(range(3), 2))
    adaptive_costs = []
    for first in range(3):
        replies = sorted({row[first] for row in inputs})
        remaining = [pair for pair in range(3) if pair != first]
        for choices in product(remaining, repeat=len(replies)):
            second = dict(zip(replies, choices))
            adaptive_costs.append(sum(query_count(row, first, second[row[first]]) for row in inputs))
    adaptive = min(adaptive_costs)
    assert (fixed, adaptive) == (8, 7)
    return Fraction(fixed, len(inputs)), Fraction(adaptive, len(inputs))


if __name__ == "__main__":
    laws, full, histories = verify_grid()
    fixed, adaptive = verify_mean_example()
    print(f"Three classifiers: {laws:,} joint laws, {full:,} complete moment inputs, "
          f"{histories:,} incomplete histories verified.")
    print(f"Heterogeneous example: optimal mean {fixed} (fixed), {adaptive} (adaptive).")
