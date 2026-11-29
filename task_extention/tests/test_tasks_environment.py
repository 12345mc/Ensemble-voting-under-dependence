from dataclasses import fields
from fractions import Fraction as F
from itertools import combinations, product
from random import Random

import numpy as np
import pytest

from rl_query.benchmarks import BenchmarkRegistry, BenchmarkSpec
from rl_query.benchmarks.api import validate_bank
from rl_query.core import EdgeIndex, InformationState
from rl_query.core.observation import PolicyInput
from rl_query.env import InvalidActionError, PairQueryEnv, PublicPlanningService
from rl_query.env.planning import InfeasiblePrediction
from rl_query.experiments.runner import EpisodeRunner
from rl_query.solver.certification import Certifier, verify_certificate
from rl_query.solver.certification.analytic import hidden_law
from rl_query.solver.robust import RobustSolver
from rl_query.tasks import QueryOracle, TaskBank, TaskSpec
from rl_query.tasks.generators import BASE_SEED, TaskGenerator, build_splits
from rl_query.tasks.store import read_bank, write_bank


class First:
    def reset(self, public, *, seed):
        self.rng = Random(seed)

    def act(self, public):
        return int(self.rng.choice(np.flatnonzero(public.observation.action_mask).tolist()))


class Never:
    def reset(self, public, *, seed):
        pytest.fail("T=0 or a truncated reset must not call the policy")

    def act(self, public):
        pytest.fail("T=0 or a truncated reset must not call the policy")


def r3_law(code_mass):
    return tuple(F(code_mass.get(code, 0)) for code in range(8))


def test_fixed_marginal_f1_and_f3_extremes():
    p = tuple(map(F, ("7/10", "29/40", "3/4", "4/5", "17/20")))
    generator = TaskGenerator()
    rng = np.random.default_rng(BASE_SEED)
    nested = generator.generate(p, family="F1", perturbations=0, rng=rng)
    complement = generator.generate(p, family="F3", perturbations=0, rng=rng)
    assert nested.public_marginals() == complement.public_marginals() == p
    assert all(q == min(p[i], p[j]) for (i, j), q in nested.full_state().observed)
    members = complement.metadata["hidden_triple"]
    assert all(dict(complement.full_state().observed)[i, j] == p[i] + p[j] - 1
               for i, j in combinations(members, 2))
    solver = RobustSolver()
    assert solver.solve(nested.full_state()).exact_value == max(p)
    assert solver.solve(complement.full_state()).exact_value == 1


def test_split_isolation_and_joint_permutation_key():
    kwargs = dict(train_profiles=3, held_profiles=2, tasks_per_profile=8, ood_size=8, pilot_size=16)
    banks = build_splits(BASE_SEED, **kwargs)
    assert banks == build_splits(BASE_SEED, **kwargs)
    keys = set()
    profiles = {}
    for name, bank in banks.items():
        new = {task.equivalence_key for task in bank.tasks}
        assert len(new) == len(bank.tasks) and not keys.intersection(new)
        keys.update(new)
        profiles[name] = {task.profile_id for task in bank.tasks}
    assert profiles["test-conditional"] <= profiles["train"]
    assert not profiles["train"].intersection(profiles["validation"] | profiles["test-id"] | profiles["test-ood"])
    assert not profiles["test-id"].intersection(profiles["validation"])
    sample = banks["train"].tasks[0]
    bits = tuple(product((0, 1), repeat=5))
    law = tuple(sample.law[sum(value << j for j, value in enumerate(row))] for row in bits)
    permuted = TaskSpec.from_law(law, 5, sample.family)
    assert permuted.equivalence_key == sample.equivalence_key


def test_store_hashes_and_training_access(tmp_path):
    task = TaskSpec.from_law(r3_law({0: "1/4", 7: "3/4"}), 3, "fixture")
    train = TaskBank.create("train", [task])
    test = TaskBank.create("test-id", [task])
    for bank in (train, test):
        write_bank(bank, benchmark_id="fixture", seed=9, root=tmp_path)
        assert read_bank(bank.dataset_id, root=tmp_path) == bank
    assert read_bank(train.dataset_id, root=tmp_path, training=True).training_tasks() == (task,)
    with pytest.raises(ValueError, match="train split"):
        read_bank(test.dataset_id, root=tmp_path, training=True)
    with pytest.raises(ValueError, match="Dataset ID|Invalid dataset ID"):
        read_bank("../outside", root=tmp_path)
    target = tmp_path / train.dataset_id / "tasks.jsonl"
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="hash"):
        read_bank(train.dataset_id, root=tmp_path)


def test_zero_cost_and_exact_vs_conservative():
    half = TaskSpec.from_law(r3_law({0: "1/2", 7: "1/2"}), 3, "fixture")
    normal = PublicPlanningService(Certifier(), F(0))
    zero = EpisodeRunner(normal).run(half, Never())
    assert zero.status == "certified" and zero.cost == zero.reward == 0
    assert not zero.initial.observation.action_mask.any()
    assert not zero.transitions

    bounded = PublicPlanningService(Certifier(profile="disjunctive", node_budget=0, witness_budget=0), F(0))
    stopped = EpisodeRunner(bounded).run(half, Never())
    assert stopped.status == "unresolved_exact" and stopped.unresolved_count == 1
    assert stopped.cost == 0 and not stopped.transitions
    continued = EpisodeRunner(bounded, mode="conservative").run(half, First(), seed=4)
    assert continued.status == "certified" and 0 < continued.cost <= 3
    assert continued.reward == -continued.cost and continued.unresolved_count >= 1
    assert continued.final.certification.status == "PASS"


def test_actual_and_hypothetical_transitions_are_isolated():
    task = TaskSpec.from_law(r3_law({0: "1/4", 7: "3/4"}), 3, "fixture")
    oracle = QueryOracle(task)
    planning = PublicPlanningService(Certifier(), F(0))
    env = PairQueryEnv(oracle, planning, epsilon=F(0), mode="exact")
    observation, info = env.reset()
    assert observation.node.shape == (3, 1) and observation.edge.shape == (3, 4)
    assert observation.global_features.dtype == np.float32
    assert observation.action_mask.dtype == np.bool_ and not info["terminated_at_reset"]
    with pytest.raises(ValueError):
        observation.node.setflags(write=True)
    with pytest.raises(InvalidActionError):
        env.step(True)
    with pytest.raises(InvalidActionError):
        env.step(3)
    public = env.state
    answer = planning.hypothetical(public, (0, 1), F(1, 2))
    assert answer.state != env.state and planning.hypothetical_calls == 1
    assert answer.observation.edge[0, :2].tolist() == [1.0, 0.0]
    with pytest.raises(InfeasiblePrediction):
        planning.hypothetical(public, (0, 1), F(0))
    assert env.query_count == oracle.calls == 0 and env.state == public
    _, reward, passed, truncated, step = env.step(0)
    assert (reward, passed, truncated, step["q"], step["cost"]) == (-1, True, False, F(3, 4), 1)
    assert env.query_count == oracle.calls == 1 and not env.observation.action_mask.any()
    assert verify_certificate(env.state, env.assessed.robust, F(0), env.assessed.certification)
    with pytest.raises(InvalidActionError):
        env.step(0)


def test_same_public_input_and_action_with_different_unqueried_truth():
    first = TaskSpec.from_law(hidden_law((0, 1, 2)), 5, "first")
    second = TaskSpec.from_law(hidden_law((0, 1, 3)), 5, "second")
    planning = PublicPlanningService(Certifier(profile="hidden_proof"), F(1, 100))
    before, after = [], []
    for task in (first, second):
        env = PairQueryEnv(QueryOracle(task), planning, epsilon=F(1, 100), mode="exact")
        env.reset()
        before.append(env.public_input())
        env.step(0)
        after.append(env.public_input())
        with pytest.raises(InvalidActionError, match="already"):
            env.step(0)
    assert first.full_moments() != second.full_moments()
    assert {field.name for field in fields(PolicyInput)} == {
        "state", "observation", "epsilon", "robust_lower", "certificate_status",
    }
    for left, right in (before, after):
        assert left.state == right.state
        assert left.robust_lower == right.robust_lower and left.certificate_status == right.certificate_status
        for name in ("node", "edge", "global_features", "action_mask"):
            np.testing.assert_array_equal(getattr(left.observation, name), getattr(right.observation, name))
        a, b = First(), First()
        a.reset(left, seed=42)
        b.reset(right, seed=42)
        assert a.act(left) == b.act(right)


def test_external_fixture_contract_uses_same_runner():
    class FixtureBenchmark:
        def spec(self):
            return BenchmarkSpec("fixture_r3", "1", 3, F(0), F(1), "r3_analytic")

        def build_bank(self, split, *, seed, config):
            return TaskBank.create(split, [TaskSpec.from_law(
                r3_law({0: "1/4", 7: "3/4"}), 3, "fixture",
            )])

        def validate(self, bank):
            return validate_bank(self.spec(), bank)

    registry = BenchmarkRegistry()
    registry.register("fixture_r3", FixtureBenchmark)
    benchmark = registry.get("fixture_r3")
    bank = benchmark.build_bank("development", seed=0, config={})
    assert benchmark.validate(bank).task_count == 1
    planning = PublicPlanningService(Certifier(profile=benchmark.spec().certificate_profile), benchmark.spec().epsilon)
    episode = EpisodeRunner(planning).run(bank.tasks[0], First())
    assert episode.status == "certified" and episode.cost == 1 and episode.reward == -1
