from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from rl_query.core import EdgeIndex, InformationState
from rl_query.core.observation import make_observation
from rl_query.learning.networks import MLPQNetwork, QNetwork, tensor_batch
from rl_query.learning.replay import ReplayBuffer, Transition
from rl_query.learning.trainer import DoubleDQNTrainer, TrainingOptions, double_dqn_targets, load_policy


EXTENSION = Path(__file__).resolve().parents[1]


def test_graph_scores_are_equivariant_and_mlp_shape_matches():
    torch.manual_seed(8)
    n = 5
    index = EdgeIndex(n)
    graph = QNetwork(n)
    node, edge, context = torch.rand(2, n, 1), torch.rand(2, len(index.edges), 4), torch.rand(2, 4)
    order = (3, 1, 4, 0, 2)
    permutation = [index.to_action(tuple(sorted((order[i], order[j])))) for i, j in index.edges]
    original = graph(node, edge, context)
    actual = graph(node[:, order], edge[:, permutation], context)
    assert actual.shape == MLPQNetwork(n)(node, edge, context).shape == (2, 10)
    torch.testing.assert_close(actual, original[:, permutation])
    actual.sum().backward()
    assert all(parameter.grad is not None and parameter.grad.isfinite().all() for parameter in graph.parameters())


def test_masked_double_targets_skip_terminal_and_use_online_action():
    features = torch.tensor([[1.0], [2.0]])
    mask = torch.tensor([[False, True, True], [False, False, False]])
    online = lambda x: x * torch.tensor([100.0, 3.0, 4.0])
    target = lambda x: x * torch.tensor([99.0, 9.0, 2.0])
    actual = double_dqn_targets(online, target, (features,), mask, torch.tensor([-1.0, -1.0]),
                                torch.tensor([False, True]))
    torch.testing.assert_close(actual, torch.tensor([1.0, -1.0]))


def test_exploration_uses_public_mask_and_failed_trajectory_never_enters_replay():
    state = InformationState((F(3, 4),) * 3).reveal((0, 1), F(1, 2))
    public = SimpleNamespace(observation=make_observation(state, F(3, 4), F(0)))
    options = TrainingOptions(batch=1, warmup=1)
    trainer = DoubleDQNTrainer(3, options, seed=4, device="cpu", provenance={})
    policy = trainer.policy(training=True)
    policy.reset(public, seed=81)
    assert {policy.act(public) for _ in range(20)} == {1, 2}
    assert trainer.observe_episode(SimpleNamespace(status="unresolved_exact", cost=1, transitions=(None,))) == []
    assert trainer.interactions == len(trainer.replay) == 0 and trainer.attempted_queries == 1
    with pytest.raises(ValueError, match="normal episode"):
        ReplayBuffer(1).add(Transition(public.observation, 0, -1, public.observation, False))


def test_checkpoint_restores_network_target_optimizer_replay_and_rng():
    torch.set_num_threads(1)
    options = TrainingOptions(batch=2, warmup=2, capacity=3, target_sync=2)
    provenance = {"training_bank": "fixed-test-bank"}
    trainer = DoubleDQNTrainer(3, options, seed=21, device="cpu", provenance=provenance)
    state = InformationState((F(3, 4),) * 3)
    start = make_observation(state, F(3, 4), F(0))
    terminal = make_observation(state, F(3, 4), F(0), done=True)
    for action in range(3):
        trainer.replay.add(Transition(start, action, -1, terminal, True))
    assert trainer.update() > 0
    with TemporaryDirectory(dir=EXTENSION / ".venv" if (EXTENSION / ".venv").is_dir() else EXTENSION) as temp:
        checkpoint = Path(temp) / "test.pt"
        trainer.save(checkpoint)
        expected_loss = trainer.update()
        resumed = DoubleDQNTrainer(3, options, seed=21, device="cpu", provenance=provenance)
        resumed.restore(checkpoint)
        assert resumed.update() == expected_loss
        assert trainer.gradient_steps == resumed.gradient_steps == 2
        for actual, expected in zip(resumed.online.parameters(), trainer.online.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for actual, expected in zip(resumed.target.parameters(), trainer.target.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        *features, _ = tensor_batch([start], "cpu")
        torch.testing.assert_close(resumed.online(*features), trainer.online(*features))
        inference = Path(temp) / "policy.pt"
        resumed.best = {"mean_cost": F(5, 2)}
        resumed.save_policy(inference)
        policy, metadata = load_policy(inference)
        assert metadata == resumed.provenance
        torch.testing.assert_close(policy.network(*features), trainer.online(*features))
        mismatched = DoubleDQNTrainer(3, options, seed=21, device="cpu", provenance={"training_bank": "other"})
        with pytest.raises(ValueError, match="Incompatible"):
            mismatched.restore(checkpoint)
