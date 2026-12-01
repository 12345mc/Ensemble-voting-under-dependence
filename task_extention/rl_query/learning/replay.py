"""Replay stores only public observations from complete normal episodes."""

from dataclasses import dataclass

from ..core.observation import Observation


@dataclass(frozen=True)
class Transition:
    observation: Observation
    action: int
    reward: float
    next_observation: Observation
    terminated: bool
    truncated: bool = False

    def validate(self):
        mask = self.observation.action_mask
        if self.truncated or not 0 <= self.action < len(mask) or not mask[self.action]:
            raise ValueError("Replay requires a legal action from a normal episode")
        if self.reward != -1 or self.terminated == bool(self.next_observation.action_mask.any()):
            raise ValueError("Replay reward or successor action mask disagrees with termination")


class ReplayBuffer:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.rows = []
        self.cursor = 0

    def __len__(self):
        return len(self.rows)

    def add(self, transition):
        transition.validate()
        if len(self.rows) == self.capacity:
            self.rows[self.cursor] = transition
        else:
            self.rows.append(transition)
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, batch_size, rng):
        return [self.rows[index] for index in rng.choice(len(self), batch_size, replace=False)]

    def state_dict(self):
        return {"capacity": self.capacity, "rows": self.rows.copy(), "cursor": self.cursor}

    def load_state_dict(self, state):
        if state["capacity"] != self.capacity or not 0 <= state["cursor"] < self.capacity:
            raise ValueError("Checkpoint replay capacity or cursor is incompatible")
        rows = state["rows"]
        if len(rows) > self.capacity or (len(rows) < self.capacity and state["cursor"] != len(rows)):
            raise ValueError("Checkpoint replay size is incompatible")
        for row in rows:
            row.validate()
        self.rows, self.cursor = rows.copy(), state["cursor"]
