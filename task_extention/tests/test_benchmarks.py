from fractions import Fraction as F
from itertools import permutations

import pytest

from rl_query.benchmarks.general import default_registry
from rl_query.core import EdgeIndex, InformationState
from rl_query.core.observation import PolicyInput, make_observation
from rl_query.env import PublicPlanningService
from rl_query.experiments.benchmark import execute, verify_run
from rl_query.experiments.runner import EpisodeRunner
from rl_query.policies.baselines import ProductMyopic
from rl_query.policies.conditioning import ConditionalAnswers
from rl_query.policies.dp import FinitePriorDP, optimize_fixed
from rl_query.solver.certification import Certifier
from rl_query.tasks import TaskBank


def test_registered_reference_banks_and_prior_scope():
    registry = default_registry()
    assert set(registry.names()) == {
        "r3_table1", "r3_random", "hidden_triple5", "general5",
        "finite_prior5", "solver_regression", "historical_part6", "b3_hidden_5", "external_openml5",
    }
    for name, expected in (("r3_table1", 3), ("hidden_triple5", 10), ("finite_prior5", 8)):
        benchmark = registry.get(name)
        bank = benchmark.build_bank("development", seed=10, config={})
        assert benchmark.validate(bank).task_count == expected
        assert len({task.public_marginals() for task in bank.tasks}) == 1
    hist = registry.get("historical_part6")
    data = hist.build_bank("development", seed=10, config={})
    with pytest.raises(ValueError, match="outside R cost"):
        execute(hist, data, ("random",), seed=0)


def test_weighted_bellman_matches_independent_complete_r3_tree():
    benchmark = default_registry().get("r3_table1")
    equal = benchmark.build_bank("development", seed=10, config={})
    weights = (F(1, 2), F(1, 3), F(1, 6))
    bank = TaskBank.create("development", equal.tasks, weights)
    planning = PublicPlanningService(Certifier(profile="r3_analytic"), F(0))
    dp = FinitePriorDP(bank, planning)
    p = bank.tasks[0].public_marginals()
    edges = EdgeIndex(3).edges
    joint_errors = tuple(tuple(1 - p[i] - p[j] + q for (i, j), q in task.full_state().observed)
                         for task in bank.tasks)

    def exhaustive(actions, live):
        first = live[0]
        if len(actions) == 3 or sum(joint_errors[first][action] for action in actions) >= F(1, 5):
            return F(0)
        futures = []
        prior = sum(weights[i] for i in live)
        for action in range(3):
            if action in actions:
                continue
            groups = [[i for i in live if joint_errors[i][action] == d]
                      for d in set(joint_errors[i][action] for i in live)]
            futures.append(sum(sum(weights[i] for i in group) * exhaustive((*actions, action), group)
                               for group in groups) / prior)
        return 1 + min(futures)

    def count(order, row):
        return next(i for i in (1, 2, 3) if i == 3 or sum(row[action] for action in order[:i]) >= F(1, 5))

    expected = exhaustive((), [0, 1, 2])
    assert dp.solve().mean == expected
    fixed, order, _ = optimize_fixed(bank, planning)
    assert fixed.mean == min(sum(weight * count(order, row) for weight, row in zip(weights, joint_errors))
                             for order in permutations(range(3)))
    assert set(order) == {0, 1, 2}
    unique = InformationState(p).reveal(edges[0], bank.tasks[2].full_moments()[0])
    assert dp.solve(unique).mean == 2 and dp.entries[unique].matched_hypotheses == 1 and not dp.entries[unique].stopped


def test_prediction_feasibility_and_candidate_scope():
    planning = PublicPlanningService(Certifier(profile="r3_analytic"), F(0))
    state = InformationState((F(1, 2),) * 3, (((0, 1), F(1, 2)), ((0, 2), F(1, 2))))
    conditional = ConditionalAnswers(planning.view(), 5)
    assert conditional.predict(state, (1, 2)) == ((F(1, 2), F(1)),)
    policy = ProductMyopic(planning.view())
    public = PolicyInput(state, make_observation(state, F(1, 2), F(0)), F(0), F(1, 2), "CONTINUE")
    policy.reset(public, seed=5)
    assert policy.act(public) == 2 and policy.fallbacks == 1 and planning.hypothetical_calls == 0

    five = InformationState(tuple(map(F, ("7/10", "29/40", "3/4", "4/5", "17/20"))))
    model = ConditionalAnswers(planning.view(), 91)
    bounds = planning.query_interval(five, (0, 1))
    options = model.predict(five, (0, 1))
    assert 1 <= len(options) <= 8 and sum(weight for _, weight in options) == 1
    assert all(bounds.lower <= value <= bounds.upper and weight > 0 for value, weight in options)
    assert options == ConditionalAnswers(planning.view(), 91).predict(five, (0, 1))


def test_budget_curve_repeats_verified_terminal_value():
    from rl_query.experiments.evaluation import budget_curve
    from rl_query.policies.baselines import FixedOrder

    benchmark = default_registry().get("r3_table1")
    bank = benchmark.build_bank("development", seed=10, config={})
    planning = PublicPlanningService(Certifier(profile="r3_analytic"), F(0))
    actual = EpisodeRunner(planning).run(bank.tasks[0], FixedOrder((0, 1, 2)))
    assert actual.cost == 2 and len(actual.transitions) == 2
    curve = budget_curve(actual, 3)
    assert curve[2] == curve[3] == actual.final.robust.lower
    assert all(previous <= current for previous, current in zip(curve, curve[1:]))


def test_saved_run_replays_and_keeps_conservative_protocol_separate():
    benchmark = default_registry().get("r3_table1")
    bank = benchmark.build_bank("development", seed=10, config={})
    result = execute(benchmark, bank, ("fixed",), seed=10, mode="conservative")
    assert result.summary["cert_mode"] == "conservative" and result.summary["all_certified"]
    assert result.summary["metrics"]["fixed"]["mean_cost"] == F(8, 3)
    assert verify_run(result.run_id) > 0
    with pytest.raises(ValueError, match="require exact"):
        execute(benchmark, bank, ("finite_dp",), seed=10, mode="conservative")
