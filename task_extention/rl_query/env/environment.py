"""Gymnasium-style episode semantics with exact unit query cost."""

from fractions import Fraction as F
from typing import Protocol

from ..core import EdgeIndex, InformationState, probability
from ..core.observation import PolicyInput, make_observation
from ..solver.moments import InfeasibleMoments
from ..tasks import QueryOracle
from .planning import PublicPlanningService


class InvalidActionError(ValueError):
    """Action is out of range, masked, or attempted outside a running episode."""


class RewardFunction(Protocol):
    def compute(self, before, action, after, cost, terminated) -> float: ...


class UnitReward:
    def compute(self, before, action, after, cost, terminated):
        return -float(cost)


class PairQueryEnv:
    def __init__(self, oracle: QueryOracle, planning: PublicPlanningService,
                 *, epsilon: F, mode: str, reward: RewardFunction | None = None):
        if mode not in {"exact", "conservative"}:
            raise ValueError("Expected exact or conservative certification mode")
        self.epsilon = probability(epsilon)
        if self.epsilon != planning.epsilon:
            raise ValueError("Environment tolerance differs from public planning")
        self._oracle = oracle
        self._planning = planning
        self._reward = UnitReward() if reward is None else reward
        self.mode = mode
        self._initialized = False

    def reset(self, *, seed=None):
        self._initialized = True
        self.query_count = 0
        self.unresolved_count = 0
        self.state = InformationState(self._oracle.marginals())
        self._assess()
        return self.observation, self._info(terminated_at_reset=self.terminated)

    def _assess(self):
        self.failure = None
        self.failure_detail = None
        self.assessed = None
        self.terminated = False
        try:
            self.assessed = self._planning.assess(self.state)
            self.cert_status = self.assessed.certification.status
            self.terminated = self.cert_status == "PASS"
            if self.cert_status == "UNRESOLVED":
                self.unresolved_count += 1
                if self.mode == "exact":
                    self.failure = "unresolved_exact"
            if not self.terminated and not self.state.missing:
                self.failure = self.failure or "solver_failed"
        except (ArithmeticError, InfeasibleMoments, RuntimeError) as error:
            self.cert_status = "UNRESOLVED"
            self.failure = "solver_failed"
            self.failure_detail = str(error)
        self.truncated = self.failure is not None
        self.observation = (self.assessed.observation if self.assessed and not self.truncated else
                            make_observation(self.state, self.lower, self.epsilon, self.truncated))

    @property
    def lower(self):
        return self.assessed.robust.lower if self.assessed else max(self.state.p)

    def _info(self, **extras):
        return {"query_count": self.query_count, "cert_status": self.cert_status,
                "robust_lower": self.lower, "robust_upper": self.assessed.robust.upper if self.assessed else F(1),
                "failure": self.failure, **extras}

    def public_input(self):
        if not self._initialized:
            raise RuntimeError("Reset the environment before requesting an observation")
        return PolicyInput(self.state, self.observation, self.epsilon, self.lower, self.cert_status)

    def step(self, action):
        if not self._initialized or self.terminated or self.truncated:
            raise InvalidActionError("There is no running episode")
        index = EdgeIndex(len(self.state.p))
        try:
            edge = index.to_edge(action)
        except ValueError as error:
            raise InvalidActionError(str(error)) from error
        if not self.observation.action_mask[action]:
            raise InvalidActionError(f"Edge {edge} has already been queried")
        before = self.assessed
        answer = self._oracle.query(edge)
        self.state = self.state.reveal(edge, answer)
        self.query_count += 1
        self._assess()
        reward = self._reward.compute(before, action, self.assessed, 1, self.terminated)
        return self.observation, reward, self.terminated, self.truncated, self._info(edge=edge, q=answer, cost=1)
