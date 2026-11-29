"""Independently enumerate three-model feasible vertices for the G02 audit."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

from rl_query.core import EdgeIndex, InformationState
from rl_query.solver.certification import Certifier, verify_certificate
from rl_query.solver.robust import RobustSolver


EXTENSION = Path(__file__).resolve().parents[1]
STATES = tuple(product((0, 1), repeat=3))
EDGES = EdgeIndex(3).edges


def inverse(matrix):
    n = len(matrix)
    work = [[*map(F, row), *(F(i == j) for j in range(n))] for i, row in enumerate(matrix)]
    for column in range(n):
        pivot = next((i for i in range(column, n) if work[i][column]), None)
        if pivot is None:
            return None
        work[pivot], work[column] = work[column], work[pivot]
        scale = work[column][column]
        work[column] = [value / scale for value in work[column]]
        for index, row in enumerate(work):
            if index != column and row[column]:
                scale = row[column]
                work[index] = [a - scale * b for a, b in zip(row, work[column])]
    return tuple(tuple(row[n:]) for row in work)


@cache
def bases(known):
    rows = ((1,) * 8, *zip(*STATES), *(tuple(z[i] * z[j] for z in STATES) for i, j in known))
    output = []
    for support in combinations(range(8), len(rows)):
        basis = inverse(tuple(tuple(row[k] for k in support) for row in rows))
        if basis is not None:
            output.append((support, basis))
    return output


def vertices(state):
    rhs = (F(1), *state.p, *(value for _, value in state.observed))
    known = tuple(edge for edge, _ in state.observed)
    for support, basis in bases(known):
        masses = [sum(coefficient * value for coefficient, value in zip(row, rhs) if coefficient)
                  for row in basis]
        if all(value >= 0 for value in masses):
            values = dict(zip(support, masses))
            yield tuple(values.get(index, F(0)) for index in range(8))


def complete_value(p, law):
    # Derive the lower endpoint of the triple-error mass from the full law.
    errors = [1 - value for value in p]
    d = [sum(prob for row, prob in zip(STATES, law) if row[i] == row[j] == 0) for i, j in EDGES]
    lower = max(0, *(sum(x for edge, x in zip(EDGES, d) if i in edge) - errors[i] for i in range(3)))
    return max(max(p), 1 - sum(d) + 2 * lower)


def reference(state):
    choices = tuple(vertices(state))
    assert choices
    vote = min(sum(prob for z, prob in zip(STATES, law) if sum(z) >= 2) for law in choices)
    return max(max(state.p), vote), max(complete_value(state.p, law) for law in choices)


def main(output=None):
    rng = Random(20261129)
    solver = RobustSolver()
    certifier = Certifier(solver)
    seen = set()
    checks = []
    coverage = Counter()
    while len(checks) < 216:
        p_counts = [rng.randrange(12) for _ in STATES]
        if not sum(p_counts):
            continue
        law = [F(value, sum(p_counts)) for value in p_counts]
        p = tuple(sum(prob for row, prob in zip(STATES, law) if row[i]) for i in range(3))
        size = len(checks) % 4
        edges = rng.sample(EDGES, size)
        state = InformationState(p, tuple((edge, sum(prob for row, prob in zip(STATES, law)
                                                    if row[edge[0]] and row[edge[1]])) for edge in edges))
        if state in seen:
            continue
        seen.add(state)
        value, upper = reference(state)
        gap = upper - value
        epsilon = max(F(0), gap + ((len(checks) // 4) % 3 - 1) * F(1, 10**5))
        robust = solver.solve(state)
        result = certifier.assess(state, epsilon)
        assert robust.exact_value == value and result.u_upper == upper
        assert result.status == ("PASS" if gap <= epsilon else "CONTINUE")
        assert verify_certificate(state, robust, epsilon, result, solver.moments)
        coverage[(size, result.status)] += 1
        checks.append({"p": p, "history": state.observed, "epsilon": epsilon,
                       "v": value, "u": upper, "status": result.status})

    directory = output if output is not None else EXTENSION / "artifacts/verification/G02"
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"seed": 20261129, "cross_checked_public_histories": len(checks), "wrong_pass": 0,
               "strata": {f"{size}:{status}": count for (size, status), count in sorted(coverage.items())}}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (directory / "reference.json").write_text(
        json.dumps(checks, default=str, separators=(",", ":")) + "\n", encoding="utf-8",
    )
    print("216 distinct R3 public histories independently cross-checked against exact vertex enumeration")


if __name__ == "__main__":
    main()
