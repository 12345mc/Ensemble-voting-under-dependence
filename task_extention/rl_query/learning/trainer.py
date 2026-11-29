"""Masked Double DQN and a restorable episode-boundary training state."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from ..core import EdgeIndex
from .networks import MLPQNetwork, QNetwork, masked_argmax, tensor_batch
from .replay import ReplayBuffer, Transition


EXTENSION = Path(__file__).resolve().parents[2]
CHECKPOINT_SCHEMA = 1
OBSERVATION_SCHEMA = "public-node1-edge4-global4-msb-lexicographic-v1"


@dataclass(frozen=True)
class TrainingOptions:
    model: str = "graph"
    hidden: int = 64
    lr: float = 0.0003
    weight_decay: float = 0.00001
    capacity: int = 50000
    warmup: int = 1000
    batch: int = 128
    update_every: int = 4
    updates: int = 4
    target_sync: int = 500
    exploration_steps: int = 12000
    grad_norm: float = 10.0

    def __post_init__(self):
        integers = (self.hidden, self.capacity, self.warmup, self.batch, self.update_every,
                    self.updates, self.target_sync, self.exploration_steps)
        if self.model not in {"graph", "mlp"} or any(type(value) is not int or value <= 0 for value in integers):
            raise ValueError("Invalid network or positive training settings")
        if not self.batch <= self.warmup <= self.capacity or not (
            np.isfinite((self.lr, self.weight_decay, self.grad_norm)).all()
            and self.lr > 0 and self.weight_decay >= 0 and self.grad_norm > 0
        ):
            raise ValueError("Invalid replay or optimizer settings")


@torch.no_grad()
def double_dqn_targets(online, target, successors, mask, rewards, terminated):
    values = rewards.clone()
    active = ~terminated
    if active.any():
        inputs = tuple(tensor[active] for tensor in successors)
        actions = masked_argmax(online(*inputs), mask[active])
        values[active] += target(*inputs).gather(1, actions[:, None]).squeeze(1)
    return values


class DQNPolicy:
    def __init__(self, network, device, exploration=0.0):
        self.network, self.device, self.exploration = network, device, exploration

    def reset(self, public, *, seed):
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, public):
        observation = public.observation
        legal = np.flatnonzero(observation.action_mask)
        if not len(legal):
            raise ValueError("A policy action requires a legal edge")
        if self.exploration and self.rng.random() < self.exploration:
            return int(self.rng.choice(legal))
        *features, mask = tensor_batch([observation], self.device)
        self.network.eval()
        values = self.network(*features)
        if not torch.isfinite(values).all():
            raise ArithmeticError("Policy produced a non-finite action score")
        return int(masked_argmax(values, mask).item())


def load_policy(path, *, device="cpu"):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(EXTENSION):
        raise ValueError("Policy checkpoint must be inside task_extention")
    state = torch.load(path, map_location="cpu", weights_only=True)
    provenance = state["provenance"]
    n = provenance["n"]
    if (state["kind"] != "inference" or provenance["schema"] != CHECKPOINT_SCHEMA
            or provenance["observation"] != OBSERVATION_SCHEMA or provenance["edge_index"] != EdgeIndex(n).edges):
        raise ValueError("Incompatible inference checkpoint")
    options = TrainingOptions(**provenance["options"])
    model = QNetwork if options.model == "graph" else MLPQNetwork
    network = model(n, options.hidden).to(device).eval()
    network.load_state_dict(state["online"])
    return DQNPolicy(network, device), provenance


class DoubleDQNTrainer:
    def __init__(self, n, options, *, seed, device, provenance):
        self.n, self.options, self.device, self.seed = n, options, torch.device(device), seed
        self.provenance = {
            **provenance, "schema": CHECKPOINT_SCHEMA, "observation": OBSERVATION_SCHEMA, "n": n,
            "edge_index": EdgeIndex(n).edges, "options": asdict(options), "seed": seed, "device": str(self.device),
            "torch": str(torch.__version__),
        }
        torch.manual_seed(seed)
        network = QNetwork if options.model == "graph" else MLPQNetwork
        self.online = network(n, options.hidden).to(device)
        self.target = deepcopy(self.online).eval()
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=options.lr, weight_decay=options.weight_decay)
        self.rng = np.random.default_rng(seed)
        self.replay = ReplayBuffer(options.capacity)
        self.interactions = 0
        self.gradient_steps = 0
        self.episodes = 0
        self.attempted_queries = 0
        self.best = None
        self.next_validation = 0

    @property
    def exploration(self):
        return 1.0 - 0.95 * min(1.0, self.interactions / self.options.exploration_steps)

    def policy(self, *, training=False):
        return DQNPolicy(self.online, self.device, self.exploration if training else 0.0)

    def update(self):
        rows = self.replay.sample(self.options.batch, self.rng)
        *current, _ = tensor_batch([row.observation for row in rows], self.device)
        *successors, masks = tensor_batch([row.next_observation for row in rows], self.device)
        actions = torch.tensor([row.action for row in rows], device=self.device)
        rewards = torch.tensor([row.reward for row in rows], dtype=torch.float32, device=self.device)
        terminal = torch.tensor([row.terminated for row in rows], device=self.device)
        self.online.train()
        current_values = self.online(*current).gather(1, actions[:, None]).squeeze(1)
        targets = double_dqn_targets(self.online, self.target, successors, masks, rewards, terminal)
        loss = nn.functional.smooth_l1_loss(current_values, targets)
        if not torch.isfinite(loss):
            raise ArithmeticError("DQN loss is not finite")
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.options.grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        self.gradient_steps += 1
        if self.gradient_steps % self.options.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def observe_episode(self, episode):
        self.episodes += 1
        self.attempted_queries += episode.cost
        if episode.status != "certified" or not episode.transitions:
            return []
        before = episode.initial.observation
        rows = []
        for step in episode.transitions:
            if step.assessment is None:
                raise ValueError("Certified episode is missing a public observation")
            after = step.assessment.observation
            row = Transition(before, step.action, step.reward, after, step.terminated, step.truncated)
            row.validate()
            rows.append(row)
            before = after
        if not rows[-1].terminated or any(row.terminated for row in rows[:-1]):
            raise ValueError("A certified episode must terminate on its final query")
        losses = []
        for row in rows:
            self.replay.add(row)
            self.interactions += 1
            if len(self.replay) >= self.options.warmup and self.interactions % self.options.update_every == 0:
                losses.extend(self.update() for _ in range(self.options.updates))
        return losses

    def _save(self, path, data):
        path = Path(path).resolve()
        if not path.is_relative_to(EXTENSION):
            raise ValueError("Checkpoint must be inside task_extention")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            staging = Path(directory) / "checkpoint.pt"
            torch.save(data, staging)
            staging.replace(path)

    def save_policy(self, path):
        validation = None if self.best is None else {**self.best, "mean_cost": str(self.best["mean_cost"])}
        self._save(path, {"kind": "inference", "provenance": self.provenance,
                          "online": self.online.state_dict(), "validation": validation})

    def save(self, path):
        self._save(path, {
            "kind": "training", "provenance": self.provenance, "online": self.online.state_dict(),
            "target": self.target.state_dict(), "optimizer": self.optimizer.state_dict(),
            "replay": self.replay.state_dict(), "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "interactions": self.interactions, "gradient_steps": self.gradient_steps, "episodes": self.episodes,
            "attempted_queries": self.attempted_queries, "best": self.best, "next_validation": self.next_validation,
        })

    def restore(self, path):
        path = Path(path).resolve(strict=True)
        if not path.is_relative_to(EXTENSION):
            raise ValueError("Checkpoint must be inside task_extention")
        # Full replay checkpoints contain Python observations. Load only trusted local runs.
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["kind"] != "training" or state["provenance"] != self.provenance:
            raise ValueError("Incompatible training checkpoint")
        self.replay.load_state_dict(state["replay"])
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        for name in ("interactions", "gradient_steps", "episodes", "attempted_queries", "best", "next_validation"):
            setattr(self, name, state[name])
