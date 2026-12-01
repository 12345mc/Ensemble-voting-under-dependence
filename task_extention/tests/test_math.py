from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import pytest

from rl_query.core import EdgeIndex, InformationState
from rl_query.solver.lp import solve_standard
from rl_query.solver.moments import InfeasibleMoments, MomentService
from rl_query.solver.proofs import LinearProgram, verify_linear
from rl_query.solver.robust import RobustSolver, verify_robust
from rl_query.solver.rules import rules_for


ROOT = Path(__file__).resolve().parents[2]
B2 = ROOT / "task_b2"
P = tuple(map(F, ("3/5", "13/20", "7/10", "3/4", "4/5")))


@pytest.mark.parametrize("n,count", [(3, 4), (5, 81)])
def test_rule_catalog_against_independent_enumerator(tmp_path, n, count):
    source = B2 / "part5_validation" / "independent_verification.py"
    isolated = tmp_path / source.name
    shutil.copyfile(source, isolated)
    independent = runpy.run_path(str(isolated))
    audited = independent["enumerate_monotone_selfdual"](n)
    catalogue = rules_for(n)
    assert len(catalogue) == count
    assert {rule.payoff for rule in catalogue} == {
        tuple(rule["payoff"]) for rule in audited["rules"]
    }
    states = MomentService().build(InformationState((F(1, 2),) * n)).states
    assert states == tuple(tuple(map(int, f"{number:0{n}b}")) for number in range(2**n))
    for rule in catalogue:
        assert sum(rule.weights) == 1 and min(rule.weights) >= 0
        signed = tuple(sum(w * z for w, z in zip(rule.weights, row)) - F(1, 2) for row in states)
        assert all(signed)
        assert tuple(int(delta > 0) for delta in signed) == rule.payoff
        assert rule.rule_id == sum(value << bit for bit, value in enumerate(rule.payoff))


def test_history_exactness_and_action_round_trip():
    index = EdgeIndex(5)
    assert all(index.to_action(index.to_edge(i)) == i for i in range(10))
    assert index.edges[:4] == ((0, 1), (0, 2), (0, 3), (0, 4))
    known = (((3, 4), F(3, 5)), ((0, 1), "2/5"))
    state = InformationState(P, known)
    assert state.key() == InformationState(P, known[::-1]).key()
    with pytest.raises(ValueError, match="Duplicate"):
        state.reveal((3, 4), F(3, 5))
    with pytest.raises(ValueError, match="Expected"):
        InformationState((.5,) * 3)
    with pytest.raises(ValueError, match="Fréchet"):
        state.reveal((2, 3), F(1, 4))


@pytest.mark.parametrize("p", [(0, 0, 0), (0, 1, F(1, 2)), P, (F(4, 5),) * 5])
def test_a0_analytic(p):
    state = InformationState(p)
    result = RobustSolver().solve(state)
    assert result.exact_value == max(state.p)
    assert verify_robust(state, result)
    assert not verify_robust(state, replace(result, lower=F(0)) if result.lower else replace(result, upper=F(1)))


def test_one_pair_is_insufficient_and_moment_bounds_are_exact():
    solver = RobustSolver()
    baseline = InformationState(P)
    edge = (2, 4)
    interval = solver.moments.interval(baseline, edge)
    assert (interval.lower, interval.upper) == (F(1, 2), F(7, 10))
    for q in (interval.lower, P[2] * P[4], interval.upper):
        state = baseline.reveal(edge, q)
        result = solver.solve(state)
        assert result.exact_value == F(4, 5)
        assert verify_robust(state, result, solver.moments)


def test_reject_globally_inconsistent_frechet_valid_history():
    state = InformationState((F(1, 2),) * 3,
                             (((0, 1), F(1, 2)), ((0, 2), F(1, 2)), ((1, 2), F(0))))
    solver = RobustSolver()
    feasibility = solver.moments.feasible(state)
    assert feasibility.primal is None
    assert verify_linear(solver.moments.build(state).problem(), feasibility)
    with pytest.raises(InfeasibleMoments):
        solver.solve(state)


def test_exact_fallback_with_redundancy_and_large_denominator():
    target = F(1, 10**15 + 37)
    inputs = LinearProgram(((1, 1), (1, 0), (-2, 0)), (F(1), target, -2 * target), (1, 0))
    proof = solve_standard(inputs)
    assert proof.primal == (target, 1 - target)
    assert verify_linear(inputs, proof)
    assert not verify_linear(replace(inputs, rhs=(F(1), 2 * target, -2 * target)), proof)
    assert not verify_linear(replace(inputs, objective=(2, 0)), proof)
    assert not verify_linear(inputs, replace(proof, primal=(target + 1, 1 - target)))
    assert not verify_linear(inputs, replace(proof, dual=(F(9), *proof.dual[1:])))


def independent_bounds(tmp_path):
    source = B2 / "part5_validation" / "independent_verification.py"
    isolated = tmp_path / source.name
    shutil.copyfile(source, isolated)
    return runpy.run_path(str(isolated))["direct_bounds"]


def test_star_and_triangle_reproduce_independently(tmp_path):
    solver = RobustSolver()
    direct = independent_bounds(tmp_path)
    counts = json.loads((B2 / "part5" / "search_example.json").read_text(encoding="utf-8"))["counts"]
    star = solver.moments.build(InformationState(P)).complete(tuple(F(x, sum(counts)) for x in counts))
    result = solver.solve(star)
    assert result.exact_value == F(37, 38)
    assert verify_robust(star, result, solver.moments)
    states = solver.moments.build(star).states
    odd_subset = [
        (len(members), tuple(int(2 * sum(row[i] for i in members) > len(members)) for row in states))
        for size in (1, 3, 5) for members in combinations(range(5), size)
    ]
    values = {rule.payoff: proof.lower(solver.moments.build(star).problem(rule.payoff))
              for rule, (_, proof) in zip(rules_for(5), result.proof.rules, strict=True)}
    assert max(values[payoff] for _, payoff in odd_subset) == F(18, 19)
    assert values[odd_subset[-1][1]] == F(15, 19)
    assert max(direct(star.p, rule.payoff, dict(star.observed))[0][0] for rule in rules_for(5)) == pytest.approx(37 / 38)

    def path(parameter, edges):
        return InformationState(P, tuple((edge, (1 - parameter) * P[edge[0]] * P[edge[1]]
                                         + parameter * min(P[edge[0]], P[edge[1]])) for edge in edges))

    edges = ((2, 3), (2, 4), (3, 4))
    triangle = path(F(0), edges)
    for parameter, value in [(F(0), F(163, 200)), (F(1, 62), F(323, 400)),
                             (F(1, 31), F(4, 5)), (F(2, 31), F(4, 5))]:
        current = path(parameter, edges)
        assert solver.solve(current).exact_value == value
        assert verify_robust(current, solver.solve(current), solver.moments)
    assert all(solver.solve(path(F(0), pair)).exact_value == F(4, 5) for pair in combinations(edges, 2))
    assert max(direct(P, rule.payoff, dict(triangle.observed))[0][0] for rule in rules_for(5)) == pytest.approx(163 / 200)


def test_archived_triangle_path_certificate_replays():
    script = B2 / "part6_joint_design" / "pipeline_certificates.py"
    run = subprocess.run([sys.executable, "-B", str(script)], check=True, capture_output=True, text=True)
    assert "1/31" in run.stdout
