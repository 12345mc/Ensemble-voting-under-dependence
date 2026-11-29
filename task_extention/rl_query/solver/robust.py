"""Maximum certified worst-case accuracy over the complete voting catalogue."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from ..core import InformationState
from .lp import solve_standard
from .moments import BoundResult, InfeasibleMoments, MomentService
from .proofs import LinearProof, verify_linear
from .rules import rule_index, rules_for, singleton


@dataclass(frozen=True)
class RobustProof:
    state_key: str
    method: str
    rules: tuple[tuple[int, LinearProof], ...]


@dataclass(frozen=True)
class RobustResult:
    weights: tuple[Fraction, ...]
    rule_id: int
    lower: Fraction
    upper: Fraction
    exact_value: Fraction | None
    optimal_rule_ids: tuple[int, ...] | None
    proof: RobustProof
    lp_calls: int


class RobustSolver:
    def __init__(self, moments: MomentService | None = None):
        self.moments = moments if moments is not None else MomentService()

    @lru_cache(maxsize=32768)
    def minimum(self, state: InformationState, rule_id: int) -> LinearProof:
        rule = rule_index(len(state.p))[rule_id]
        return solve_standard(self.moments.build(state).problem(rule.payoff))

    def fixed_rule(self, state: InformationState, rule_id: int) -> BoundResult:
        rule = rule_index(len(state.p))[rule_id]
        return self.moments.bounds(state, rule.payoff)

    @lru_cache(maxsize=8192)
    def solve(self, state: InformationState) -> RobustResult:
        n = len(state.p)
        if not state.observed:
            best = singleton(n, state.p.index(max(state.p)))
            value = max(state.p)
            return RobustResult(best.weights, best.rule_id, value, value, value, None,
                                RobustProof(state.key(), "marginals", ()), 0)

        system = self.moments.build(state)
        records = []
        best = None
        best_value = Fraction(-1)
        tied = []
        for rule in rules_for(n):
            proof = self.minimum(state, rule.rule_id)
            if proof.primal is None:
                raise InfeasibleMoments(proof)
            value = proof.lower(system.problem(rule.payoff))
            records.append((rule.rule_id, proof))
            if value > best_value:
                best, best_value, tied = rule, value, []
            if value == best_value:
                tied.append(rule.rule_id)
        return RobustResult(best.weights, best.rule_id, best_value, best_value, best_value, tuple(tied),
                            RobustProof(state.key(), "enumeration", tuple(records)), len(records))


def verify_robust(state: InformationState, result: RobustResult, moments: MomentService | None = None) -> bool:
    n = len(state.p)
    rule = rule_index(n).get(result.rule_id)
    if (rule is None or result.weights != rule.weights or result.proof.state_key != state.key()
            or not 0 <= result.lower == result.exact_value == result.upper <= 1):
        return False
    if result.proof.method == "marginals":
        best = singleton(n, state.p.index(max(state.p)))
        return (not state.observed and not result.proof.rules and result.rule_id == best.rule_id
                and result.lower == max(state.p) and result.optimal_rule_ids is None)
    if result.proof.method != "enumeration":
        return False
    system = (moments if moments is not None else MomentService()).build(state)
    if tuple(rule_id for rule_id, _ in result.proof.rules) != tuple(rule_index(n)):
        return False
    values = {}
    for rule_id, proof in result.proof.rules:
        problem = system.problem(rule_index(n)[rule_id].payoff)
        if proof.primal is None or not verify_linear(problem, proof):
            return False
        values[rule_id] = proof.lower(problem)
    maximum = max(values.values())
    tied = tuple(rule_id for rule_id, value in values.items() if value == maximum)
    return result.lower == maximum and result.rule_id == tied[0] and result.optimal_rule_ids == tied
