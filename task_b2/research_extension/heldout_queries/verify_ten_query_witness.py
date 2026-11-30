"""Verify the paper's constructive ten-query lower bound with integer arithmetic."""

import json
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

COUNTS = (0, 3, 0, 6, 0, 7, 1, 5, 0, 3, 2, 0, 2, 1, 5, 37,
          1, 5, 1, 2, 0, 2, 3, 30, 5, 1, 7, 24, 6, 12, 3, 66)
STATES = tuple(product((0, 1), repeat=5))
EDGES = tuple(combinations(range(5), 2))
TRIPLES = ("125", "135", "145", "125", "235", "245", "245", "345", "235", "245")


def moments(counts):
    marginal = [sum(n * z[i] for n, z in zip(counts, STATES)) for i in range(5)]
    pair = {e: sum(n * z[e[0]] * z[e[1]] for n, z in zip(counts, STATES)) for e in EDGES}
    return marginal, pair


def verify():
    total = sum(COUNTS)
    marginal, original = moments(COUNTS)
    reference = json.loads(Path(__file__).with_name("worst_case.json").read_text(encoding="utf8"))
    assert total == 240 and min(COUNTS) >= 0
    assert [Fraction(n, total) for n in marginal] == list(map(Fraction, reference["p"]))
    assert [Fraction(n, total) for n in original.values()] == list(map(Fraction, reference["q"]))
    forced_errors = sum(min(COUNTS[k], COUNTS[31-k]) for k in range(16))
    assert forced_errors == 36 and total - forced_errors == max(marginal)

    transfers, gains = [], []
    for (i, j), triple in zip(EDGES, TRIPLES, strict=True):
        a, b = 1 << (4-i), 1 << (4-j)
        changed = list(COUNTS)
        for k, z in enumerate(STATES):
            if z[i] or z[j]:
                continue
            mass = min(COUNTS[k], COUNTS[k | a | b])
            changed[k] -= mass
            changed[k | a | b] -= mass
            changed[k | a] += mass
            changed[k | b] += mass
        assert min(changed) >= 0 and sum(changed) == total
        new_marginal, new = moments(changed)
        assert new_marginal == marginal
        assert all(new[e] == original[e] for e in EDGES if e != (i, j))
        transfers.append(original[i, j] - new[i, j])
        members = tuple(int(v)-1 for v in triple)
        joint_errors = sum(total - marginal[u] - marginal[v] + new[u, v]
                           for u, v in combinations(members, 2))
        gains.append(total - joint_errors - max(marginal))
    assert transfers == [20, 13, 15, 10, 16, 15, 6, 16, 16, 14]
    assert gains == [18, 9, 11, 8, 12, 13, 4, 4, 12, 12]
    gap = Fraction(min(gains), total)
    assert gap > Fraction(reference["epsilon"])
    return gap


if __name__ == "__main__":
    print(f"All ten omissions preserve the other nine pairs. Minimum certified gain: {verify()}.")
