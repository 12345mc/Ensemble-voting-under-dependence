"""Certify the returned robust rule using only visible moment constraints."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from typing import Literal

from ...core import Edge, InformationState, probability
from ..moments import BoundResult, InfeasibleMoments, MomentService
from ..proofs import LinearProof, verify_linear
from ..robust import RobustResult, RobustSolver, verify_robust
from ..rules import rule_index, rules_for
from .analytic import hidden_stop_decision, three_model_bounds, verify_hidden_bound
from .branch_bound import (
    Leaf, Pending, SearchBudget, Split, Witness, has_pending, primal_problem, replay_tree, search_rule, witness_value,
)


type Status = Literal["PASS", "CONTINUE", "UNRESOLVED"]


@dataclass(frozen=True)
class CertificateProof:
    intervals: tuple[tuple[Edge, BoundResult], ...] = ()
    completions: tuple[RobustResult, ...] = ()
    tree_by_rule: tuple[tuple[int, Leaf | Split | Pending], ...] = ()
    witness: Witness | None = None
    hidden: tuple[tuple[int, int, int], Edge] | None = None


@dataclass(frozen=True)
class CertificationResult:
    status: Status
    method: str
    u_lower: F | None
    u_upper: F
    threshold: F
    proof: CertificateProof = CertificateProof()
    nodes: int = 0
    lp_calls: int = 0


def _exact(method, upper, threshold, proof=CertificateProof()):
    return CertificationResult("PASS" if upper <= threshold else "CONTINUE", method,
                               upper, upper, threshold, proof)


def _endpoint_states(state, intervals):
    unique = [(edge, (bound.lower,) if bound.lower == bound.upper else (bound.lower, bound.upper))
              for edge, bound in intervals]
    return tuple(InformationState(state.p, (*state.observed, *zip((edge for edge, _ in unique), values)))
                 for values in product(*(values for _, values in unique)))


class Certifier:
    def __init__(self, solver=None, *, node_budget=2000, profile="general", witness_budget=8):
        if type(node_budget) is not int or node_budget < 0 or type(witness_budget) is not int or witness_budget < 0:
            raise ValueError("Certification budgets must be non-negative integers")
        if profile not in {"general", "r3_analytic", "hidden_proof", "disjunctive"}:
            raise ValueError(f"Unknown certification profile {profile}")
        self.solver = solver if solver is not None else RobustSolver()
        self.moments = self.solver.moments
        self.profile = profile
        self.node_budget = node_budget
        self.witness_budget = witness_budget

    def check(self, state: InformationState, robust: RobustResult, epsilon: F) -> CertificationResult:
        epsilon = probability(epsilon)
        if robust is not self.solver.solve(state) and not verify_robust(state, robust, self.moments):
            raise ValueError("Certification requires a verified robust result for this state")
        return self.assess(state, epsilon)

    @lru_cache(maxsize=16384)
    def stop_decision(self, state, epsilon):
        """Exact stop-only query for planning; preserve the active certifier profile."""
        epsilon = probability(epsilon)
        if self.profile == "hidden_proof":
            answer = hidden_stop_decision(state, epsilon, self.moments)
            if answer is not None:
                status, proof = answer
                return status, "hidden_triple", proof
        result = self.assess(state, epsilon)
        return result.status, result.method, result

    @lru_cache(maxsize=8192)
    def assess(self, state: InformationState, epsilon: F) -> CertificationResult:
        epsilon = probability(epsilon)
        robust = self.solver.solve(state)
        threshold = robust.lower + epsilon
        if not state.missing:
            return _exact("complete", robust.exact_value, threshold)
        if len(state.p) == 3 and self.profile != "disjunctive":
            value, upper = three_model_bounds(state)
            if value != robust.exact_value:
                raise ArithmeticError("Three-model formula disagrees with robust LP")
            return _exact("three_model", upper, threshold)
        if threshold >= 1:
            return CertificationResult("PASS", "unit_bound", robust.lower, F(1), threshold)
        if self.profile == "hidden_proof":
            hidden = hidden_stop_decision(state, epsilon, self.moments)
            if hidden is not None and hidden[0] == "CONTINUE":
                return _exact("hidden_triple", F(1), threshold, CertificateProof(hidden=hidden[1]))

        if self.profile != "disjunctive":
            intervals = self._endpoint_intervals(state)
            if intervals:
                completions = tuple(self.solver.solve(full) for full in _endpoint_states(state, intervals))
                upper = max(result.exact_value for result in completions)
                return _exact("completion_endpoints", upper, threshold, CertificateProof(intervals, completions))
        return self._general(state, robust, threshold)

    def _endpoint_intervals(self, state):
        intervals = []
        variable = 0
        for edge in state.missing:
            bounds = self.moments.interval(state, edge)
            variable += bounds.lower != bounds.upper
            if variable > 1:
                return ()
            intervals.append((edge, bounds))
        return tuple(intervals)

    def _general(self, state, robust, threshold):
        system = self.moments.build(state)
        budget = SearchBudget(self.node_budget)
        possible = []
        trees = {}
        upper = F(0)
        for rule in rules_for(len(state.p)):
            _, problem = primal_problem(system, rule, frozenset())
            proof = budget.solve(problem)
            if proof.primal is None:
                raise InfeasibleMoments(proof)
            optimistic = -proof.lower(problem)
            upper = max(upper, optimistic)
            if optimistic > threshold:
                possible.append((optimistic, rule, proof))
            else:
                trees[rule.rule_id] = Leaf("primal", proof)
        possible.sort(key=lambda item: (-item[0], item[1].rule_id))

        def continuation(witness):
            value = witness_value(system, rule_index(len(state.p))[witness.rule_id], witness)
            if value is None or value <= threshold:
                raise ArithmeticError("Failed strict completion witness")
            return CertificationResult("CONTINUE", "completion_witness", value, F(1), threshold,
                                       CertificateProof(witness=witness), budget.nodes, budget.lp_calls)

        for _, rule, proof in possible[:self.witness_budget]:
            full = system.complete(proof.primal)
            budget.lp_calls += 1
            minimum = self.solver.minimum(full, rule.rule_id)
            candidate = Witness(rule.rule_id, proof.primal, minimum.dual)
            value = minimum.lower(self.moments.build(full).problem(rule.payoff))
            if value > threshold:
                return continuation(candidate)
        for _, rule, proof in possible:
            tree = search_rule(system, rule, threshold, budget, proof)
            if isinstance(tree, Witness):
                return continuation(tree)
            trees[rule.rule_id] = tree

        ordered_trees = tuple(sorted(trees.items()))
        certificate = CertificateProof(tree_by_rule=ordered_trees)
        if any(has_pending(tree) for tree in trees.values()):
            return CertificationResult("UNRESOLVED", "disjunctive", robust.lower, F(1), threshold,
                                       certificate, budget.nodes, budget.lp_calls)
        method = "disjunctive" if possible else "optimistic"
        ceiling = min(threshold, F(1)) if possible else upper
        return CertificationResult("PASS", method, robust.lower, ceiling, threshold, certificate,
                                   budget.nodes, budget.lp_calls)


def verify_certificate(state, robust, epsilon, result, moments=None):
    """Verify the logically relevant evidence without invoking an LP solver."""
    moments = moments if moments is not None else MomentService()
    epsilon = probability(epsilon)
    threshold = robust.lower + epsilon
    if not verify_robust(state, robust, moments) or threshold != result.threshold:
        return False
    if result.status == "PASS" and result.u_upper > threshold:
        return False
    proof = result.proof

    def exact_match(value):
        return (result.u_lower == value == result.u_upper
                and result.status == ("PASS" if value <= threshold else "CONTINUE"))

    if result.method == "complete":
        return not state.missing and exact_match(robust.exact_value)
    if result.method == "three_model":
        return len(state.p) == 3 and exact_match(three_model_bounds(state)[1])
    if result.method == "unit_bound":
        return result.status == "PASS" and result.u_lower == robust.lower and result.u_upper == 1 <= threshold
    if result.method == "hidden_triple":
        return (proof.hidden is not None and epsilon < F(1, 8) and robust.upper <= F(7, 8)
                and verify_hidden_bound(state, *proof.hidden, moments) and exact_match(F(1)))

    system = moments.build(state)
    if result.method == "completion_endpoints":
        if tuple(edge for edge, _ in proof.intervals) != state.missing:
            return False
        if sum(bound.lower != bound.upper for _, bound in proof.intervals) > 1:
            return False
        for edge, bound in proof.intervals:
            cost = system.edge_row(edge)
            low, high = system.problem(cost), system.problem(-value for value in cost)
            if not (bound.lower_proof.primal is not None and bound.upper_proof.primal is not None
                    and verify_linear(low, bound.lower_proof) and verify_linear(high, bound.upper_proof)
                    and bound.lower_proof.lower(low) == bound.lower
                    and -bound.upper_proof.lower(high) == bound.upper):
                return False
        full_states = _endpoint_states(state, proof.intervals)
        return (len(full_states) == len(proof.completions)
                and all(verify_robust(full, solved, moments) for full, solved in zip(full_states, proof.completions))
                and exact_match(max(solved.exact_value for solved in proof.completions)))

    catalog = rule_index(len(state.p))
    if result.method == "completion_witness":
        if proof.witness is None or proof.witness.rule_id not in catalog:
            return False
        value = witness_value(system, catalog[proof.witness.rule_id], proof.witness)
        return (result.status == "CONTINUE" and value is not None and threshold < value == result.u_lower
                and result.u_upper == 1)

    if result.method not in {"optimistic", "disjunctive"} or tuple(i for i, _ in proof.tree_by_rule) != tuple(catalog):
        return False
    if result.status == "UNRESOLVED":
        return (result.method == "disjunctive" and result.u_lower == robust.lower and result.u_upper == 1
                and any(has_pending(tree) for _, tree in proof.tree_by_rule))
    return (result.status == "PASS" and robust.lower == result.u_lower <= result.u_upper <= threshold
            and all(replay_tree(system, catalog[rule_id], result.u_upper, tree)
                    for rule_id, tree in proof.tree_by_rule))
