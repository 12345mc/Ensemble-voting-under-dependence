from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations

import pytest

from rl_query.core import EdgeIndex, InformationState
from rl_query.solver.certification import Certifier, verify_certificate
from rl_query.solver.certification.analytic import hidden_law, hidden_state
from rl_query.solver.certification.branch_bound import Leaf, Pending, Split, dual_problem, replay_tree
from rl_query.solver.proofs import verify_linear
from rl_query.solver.robust import RobustSolver
from rl_query.solver.rules import rule_index


P = tuple(map(F, ("3/5", "13/20", "7/10", "3/4", "4/5")))


@pytest.fixture(scope="module")
def solver():
    return RobustSolver()


@pytest.mark.parametrize("edge,current,upper,interval", [
    ((0, 1), F(163, 200), F(17, 20), (F(1, 4), F(3, 5))),
    ((3, 4), F(4, 5), F(173, 200), (F(11, 20), F(3, 4))),
])
def test_five_model_endpoint_values_and_threshold(solver, edge, current, upper, interval):
    state = InformationState(P, tuple((pair, P[pair[0]] * P[pair[1]])
                                     for pair in EdgeIndex(5).edges if pair != edge))
    certifier = Certifier(solver)
    robust = solver.solve(state)
    epsilon = upper - current
    at = certifier.assess(state, epsilon)
    below = certifier.assess(state, epsilon - F(1, 10**6))
    assert robust.exact_value == current
    assert at.method == "completion_endpoints" and at.u_upper == at.u_lower == upper
    assert at.status == "PASS" and below.status == "CONTINUE"
    (_, bounds), = at.proof.intervals
    assert (bounds.lower, bounds.upper) == interval
    assert verify_certificate(state, robust, epsilon, at, solver.moments)
    assert verify_certificate(state, robust, epsilon - F(1, 10**6), below, solver.moments)
    forged_bounds = replace(bounds, upper=bounds.upper - F(1, 100))
    forged = replace(at, proof=replace(at.proof, intervals=((edge, forged_bounds),)))
    assert not verify_certificate(state, robust, epsilon, forged, solver.moments)


def test_logical_completion_without_query(solver):
    state = InformationState((F(0),) * 5)
    cert = Certifier(solver).assess(state, F(0))
    assert cert.method == "completion_endpoints" and cert.status == "PASS"
    assert len(cert.proof.intervals) == 10 and len(cert.proof.completions) == 1
    assert verify_certificate(state, solver.solve(state), F(0), cert, solver.moments)


def test_closed_disjunctive_tree_and_farkas(solver):
    state = InformationState((F(1, 2),) * 3)
    result = Certifier(solver, profile="disjunctive", witness_budget=0).assess(state, F(0))
    assert result.status == "PASS" and result.method == "disjunctive" and result.nodes > 1
    assert verify_certificate(state, solver.solve(state), F(0), result, solver.moments)
    system = solver.moments.build(state)
    catalogue = rule_index(3)
    rule_id, tree = next((rid, tree) for rid, tree in result.proof.tree_by_rule if isinstance(tree, Split))
    assert not replay_tree(system, catalogue[rule_id], F(1, 2), replace(tree, tight=Pending()))

    def has_dual_farkas(tree, tights=frozenset()):
        if isinstance(tree, Split):
            return has_dual_farkas(tree.zero, tights) or has_dual_farkas(tree.tight, tights | {tree.state_code})
        return (isinstance(tree, Leaf) and tree.problem == "dual" and tree.proof.primal is None
                and verify_linear(dual_problem(system, catalogue[rule_id], tights), tree.proof))

    assert has_dual_farkas(tree)
    missing_rule = replace(result, proof=replace(result.proof, tree_by_rule=result.proof.tree_by_rule[1:]))
    assert not verify_certificate(state, solver.solve(state), F(0), missing_rule, solver.moments)
    empty = Certifier(solver, profile="disjunctive", node_budget=0, witness_budget=0).assess(state, F(0))
    assert empty.status == "UNRESOLVED" and empty.nodes == 0
    assert verify_certificate(state, solver.solve(state), F(0), empty, solver.moments)
    assert not verify_certificate(state, solver.solve(state), F(0), replace(empty, status="PASS"), solver.moments)


def test_completion_witness_is_public_and_strict(solver):
    state = InformationState((F(3, 4),) * 3)
    result = Certifier(solver, profile="disjunctive", witness_budget=0).assess(state, F(0))
    assert result.status == "CONTINUE" and result.proof.witness is not None
    assert verify_certificate(state, solver.solve(state), F(0), result, solver.moments)
    eta = result.proof.witness.eta
    forged = replace(result.proof.witness, eta=(eta[0] + F(2), *eta[1:]))
    assert not verify_certificate(state, solver.solve(state), F(0),
                                  replace(result, proof=replace(result.proof, witness=forged)), solver.moments)


def test_hidden_triple_matches_general_endpoints(solver):
    triple = (0, 2, 3)
    full = hidden_state(triple)
    environment = solver.moments
    assert environment.build(full).complete(hidden_law(triple)) == full
    special = Certifier(solver, profile="hidden_proof")
    general = Certifier(solver)
    epsilon = F(1, 100)
    for missing in combinations(triple, 2):
        masked = InformationState(full.p, tuple(pair for pair in full.observed if pair[0] != missing))
        analytic = special.assess(masked, epsilon)
        generic = general.assess(masked, epsilon)
        assert analytic.status == generic.status == "CONTINUE"
        assert analytic.u_upper == generic.u_upper == 1
        assert solver.solve(masked).exact_value <= F(7, 8)
        assert verify_certificate(masked, solver.solve(masked), epsilon, analytic, environment)
    zero_edges = InformationState(full.p, tuple(pair for pair in full.observed if pair[1] == F(1, 2)))
    assert special.assess(zero_edges, epsilon).status == "PASS"
    assert special.assess(full, epsilon).status == "PASS"


def test_same_history_with_two_hidden_laws_has_same_result(solver):
    heads = hidden_state((0, 1, 2))
    tails = hidden_state((0, 1, 3))
    left = tuple(pair for pair in heads.observed if pair[0] in ((0, 1), (0, 4)))
    right = tuple(pair for pair in tails.observed if pair[0] in ((0, 1), (0, 4)))
    assert left == right and heads != tails
    for profile in ("hidden_proof", "general"):
        a = Certifier(solver, profile=profile, node_budget=8).assess(InformationState(heads.p, left), F(1, 100))
        b = Certifier(solver, profile=profile, node_budget=8).assess(InformationState(tails.p, right), F(1, 100))
        assert a == b
