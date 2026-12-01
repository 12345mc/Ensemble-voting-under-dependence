from fractions import Fraction

import numpy as np
import pytest
import torch

from rl_stage2.adapters.legacy import activate_legacy, load_old_policy, local_path, read_json
from rl_stage2.env.workers import RolloutWaves
from rl_stage2.learning.batches import BatchGather, ColumnReplay
from rl_stage2.learning.learner import Learner, double_targets

activate_legacy()
from rl_query.core import InformationState
from rl_query.core.observation import make_observation
from rl_query.learning.replay import Transition
from rl_query.learning.trainer import double_dqn_targets


def fixture_rows():
    p = tuple(map(Fraction, ("7/10", "3/4", "4/5", "3/4", "7/10")))
    start = InformationState(p)
    after = start.reveal((0, 1), Fraction(1, 2))
    obs = make_observation(start, max(p), Fraction(1, 100))
    next_obs = make_observation(after, max(p), Fraction(1, 100))
    terminal = make_observation(after, max(p), Fraction(1, 100), done=True)
    return Transition(obs, 0, -1.0, next_obs, False), Transition(obs, 0, -1.0, terminal, True)


def test_column_ring_restore_and_gather():
    replay = ColumnReplay(3)
    for row in fixture_rows() * 3:
        replay.extend([row])
    recovered = ColumnReplay.from_state_dict(replay.state_dict())
    for key in replay.columns:
        torch.testing.assert_close(replay.columns[key], recovered.columns[key])
    batch = BatchGather(recovered, 2, "cpu").gather(np.array([0, 2]))
    assert batch["terminal"].tolist() == [True, True]


def test_illegal_action_and_terminal_bootstrap():
    rows = fixture_rows()
    replay = ColumnReplay(2)
    replay.extend(list(rows))
    bad = Transition(rows[0].next_observation, 0, -1.0, rows[0].next_observation, False)
    with pytest.raises(ValueError):
        replay.extend([bad])
    tensors = BatchGather(replay, 2, "cpu").gather([0, 1])
    learner = Learner(None, "cpu")
    inputs = tensors["next_node"], tensors["next_edge"], tensors["next_global"]
    new = double_targets(learner.online, learner.target, inputs, tensors["next_mask"], tensors["rewards"],
                         tensors["terminal"])
    old = double_dqn_targets(learner.online, learner.target, inputs, tensors["next_mask"], tensors["rewards"],
                             tensors["terminal"])
    torch.testing.assert_close(new, old)
    assert new[-1].item() == -1
    terminal_only = tensors["terminal"]
    terminal_targets = double_targets(None, None, tuple(x[terminal_only] for x in inputs),
                                      tensors["next_mask"][terminal_only], tensors["rewards"][terminal_only],
                                      torch.ones(1, dtype=torch.bool))
    assert terminal_targets.tolist() == [-1.0]


def test_spawned_rollout_keeps_policy_versions_and_public_transitions():
    old = read_json(local_path("artifacts/imports/manifest.json"))["checkpoints"][0]
    policy, _ = load_old_policy(old["path"], old["sha256"], seed=old["seed"])
    with RolloutWaves(1, tasks_per_worker=1) as workers:
        first, = workers.run(policy.network, "train", [(0, 11)], version=0)
        successor, = workers.run(policy.network, "train", [(0, 11)], version=1)
        with pytest.raises(ValueError):
            workers.run(policy.network, "train", [(0, 11)], version=1)
    assert (first.policy_version, successor.policy_version) == (0, 1)
    assert first.task == successor.task and first.queries == successor.queries
    for row in successor.transitions:
        row.validate()


def test_validation_workers_have_a_fixed_cost_only_interface():
    old = read_json(local_path("artifacts/imports/manifest.json"))["checkpoints"][0]
    policy, _ = load_old_policy(old["path"], old["sha256"], seed=old["seed"])
    with RolloutWaves(1, tasks_per_worker=1, split="validation") as workers:
        with pytest.raises(ValueError):
            workers.run(policy.network, "train", [(0, 9181)], version=0)
        record, = workers.run(policy.network, "validation", [(0, 9181)], version=0)
    assert 0 <= record.cost <= 10 and len(record.proof_ref) == 64
    assert not hasattr(record, "transitions")
