"""Replay the paper's early stop on a test task and verify it with two integer laws."""

import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

from experiment import Bank, neighbor_actor
from verify_ten_query_witness import moments


TASK_ID = "7b766bc91818680cc64e15c7"
# Correctness states are indexed by their five-bit binary representation, model 1 first.
FULL_COUNTS = {11: 10, 13: 10, 15: 16, 19: 7, 21: 4, 23: 22, 24: 2,
               25: 4, 26: 4, 27: 3, 28: 4, 30: 8, 31: 26}
SEVEN_QUERY_COUNTS = {8: 6, 11: 4, 13: 4, 15: 22, 19: 7, 23: 26,
                      27: 13, 29: 14, 30: 12, 31: 12}


def verify():
    folder = Path(__file__).resolve().parent
    data = json.loads((folder / "tasks.json").read_text(encoding="utf8"))
    fit = json.loads((folder / "training.json").read_text(encoding="utf8"))
    train, test = Bank(data, "train"), Bank(data, "test")
    choose = neighbor_actor(train, fit["neighbor_temperature"], fit["train_order"])
    index = next(i for i, row in enumerate(test.rows) if row["task_id"] == TASK_ID)
    task = test.rows[index]
    edges = [tuple(e) for e in data["edges"]]
    total = data["denominator"]
    marginals = [total * Fraction(p) for p in data["p"]]
    q = dict(zip(edges, task["q"], strict=True))

    path = []
    mask = 0
    while not test.stop[index, mask]:
        features = test.features([index], np.array([mask]))
        edge_index = int(choose(features, [mask])[0])
        assert not mask & (1 << edge_index)
        path.append(edges[edge_index])
        mask |= 1 << edge_index
    names = [f"{i+1}{j+1}" for i, j in path]
    errors = {e: total - marginals[e[0]] - marginals[e[1]] + q[e] for e in path}
    assert names == ["14", "34", "45", "23", "13", "12", "25", "15"]
    assert list(errors.values()) == [10, 6, 6, 7, 10, 0, 0, 0]

    for law, known in ((FULL_COUNTS, edges), (SEVEN_QUERY_COUNTS, path[:-1])):
        assert sum(law.values()) == total and min(law.values()) > 0
        counts = [law.get(state, 0) for state in range(32)]
        p_law, q_law = moments(counts)
        assert p_law == marginals and all(q_law[e] == q[e] for e in known)

    # The full law is a feasible completion of every prefix. Its three zero pairs
    # force majority on models 1, 2, 5 to win, so U=1 throughout and V=1 at query 8.
    assert all(errors[pair] == 0 for pair in combinations((0, 1, 4), 2))
    # Under the other law the complementary states 01000 and 10111 cannot both win.
    # Thus V <= 1-6/120 at query 7 and at every earlier prefix.
    forced_failure = Fraction(min(SEVEN_QUERY_COUNTS[8], SEVEN_QUERY_COUNTS[31-8]), total)
    assert forced_failure == Fraction(1, 20) > Fraction(data["epsilon"])
    print(f"Test task {TASK_ID}, neighbor path {' '.join(names)}. "
          "At query 7 the gap is at least 1/20. At query 8 equal weights on "
          "1, 2, 5 certify V=U=1.")


if __name__ == "__main__":
    verify()
