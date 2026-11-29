"""Exact stop conditions from the three-model and Hidden Triple reports."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product

from ...core import EdgeIndex, InformationState
from ..proofs import dot, feasible_law
from ..rules import rules_for


def common_error(state, edge, q):
    i, j = edge
    return 1 - state.p[i] - state.p[j] + q


def three_model_bounds(state):
    if len(state.p) != 3:
        raise ValueError("The analytic formula requires three models")
    best = max(state.p)
    errors = tuple(1 - p for p in state.p)
    known_sum = sum(common_error(state, edge, q) for edge, q in state.observed)
    if not state.missing:
        value = max(best, 1 - known_sum)
        return value, value
    return best, max(best, 1 - max(known_sum, sum(errors) - 1))


@lru_cache(maxsize=10)
def hidden_state(triple):
    internal = set(combinations(triple, 2))
    return InformationState((F(3, 4),) * 5, tuple(
        (edge, F(1, 2) if edge in internal else F(7, 12)) for edge in EdgeIndex(5).edges
    ))


def compatible_triple(state):
    if state.p != (F(3, 4),) * 5:
        return None
    for triple in combinations(range(5), 3):
        possible = dict(hidden_state(triple).observed)
        if all(possible[edge] == q for edge, q in state.observed):
            return triple
    return None


@lru_cache(maxsize=40)
def hidden_law(triple, omitted=None):
    """Report (2), Appendix A. With omitted set, construct the adversary."""
    outsiders = tuple(i for i in range(5) if i not in triple)
    branches = ((F(1, 4), F(0)), (F(3, 4), F(1, 3))) if omitted is None else (
        (F(1, 4), F(1, 2)), (F(3, 4), F(1, 6)),
    )
    law = [F(0)] * 32
    for branch_mass, u in branches:
        if omitted is None:
            patterns = [((), 1 - 3 * u), *(((i,), u) for i in triple)]
        else:
            single, = set(triple).difference(omitted)
            patterns = [((), 1 - 2 * u), ((single,), u), (omitted, u)]
        for inside, mass in patterns:
            for first, last in product((False, True), repeat=2):
                outside = [node for node, fails in zip(outsiders, (first, last)) if fails]
                code = 31 - sum(1 << (4 - node) for node in (*inside, *outside))
                law[code] += branch_mass * mass * u**len(outside) * (1 - u)**(2 - len(outside))
    return tuple(law)


def verify_hidden_bound(state, triple, omitted, moments):
    if (triple not in tuple(combinations(range(5), 3))
            or state.p != (F(3, 4),) * 5 or omitted not in state.missing):
        return False
    full = hidden_state(triple)
    internal = set(combinations(triple, 2))
    if omitted not in internal or not set(state.observed).issubset(full.observed):
        return False
    return _verify_hidden_witnesses(triple, omitted, moments)


@lru_cache(maxsize=64)
def _verify_hidden_witnesses(triple, omitted, moments):
    full = hidden_state(triple)
    internal = set(combinations(triple, 2))
    truth = hidden_law(triple)
    alternative = hidden_law(triple, omitted)
    remaining = InformationState(full.p, tuple(pair for pair in full.observed if pair[0] != omitted))
    return (feasible_law(moments.build(full).problem(), truth)
            and all(common_error(full, edge, dict(full.observed)[edge]) == 0 for edge in internal)
            and feasible_law(moments.build(remaining).problem(), alternative)
            and max(dot(rule.payoff, alternative) for rule in rules_for(5)) <= F(7, 8))


def hidden_stop_decision(state, epsilon, moments):
    """The stopping theorem, using only the visible zero edges and witnesses."""
    if not 0 <= epsilon < F(1, 8):
        return None
    triple = compatible_triple(state)
    if triple is None:
        return None
    omitted = next((edge for edge in combinations(triple, 2) if edge in state.missing), None)
    if omitted is None:
        return "PASS", (triple, None)
    if verify_hidden_bound(state, triple, omitted, moments):
        return "CONTINUE", (triple, omitted)
    return None
