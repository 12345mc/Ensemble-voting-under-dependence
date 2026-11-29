"""Plan over hypothetical public constraints without a task or oracle."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

from ..core import Edge, InformationState, probability
from ..core.observation import Observation, make_observation
from ..solver.certification import CertificationResult, Certifier
from ..solver.moments import BoundResult
from ..solver.robust import RobustResult


class InfeasiblePrediction(ValueError):
    """The proposed answer lies outside the public feasible interval."""


@dataclass(frozen=True)
class AssessedState:
    state: InformationState
    robust: RobustResult
    certification: CertificationResult
    observation: Observation


@dataclass(frozen=True)
class PlanningView:
    assess: Callable[[InformationState], AssessedState]
    query_interval: Callable[[InformationState, Edge], BoundResult]
    hypothetical: Callable[[InformationState, Edge, F], AssessedState]


class PublicPlanningService:
    def __init__(self, certifier: Certifier, epsilon: F):
        self.certifier = certifier
        self.epsilon = probability(epsilon)
        self.hypothetical_calls = 0
        self.interval_calls = 0

    @lru_cache(maxsize=8192)
    def assess(self, state: InformationState) -> AssessedState:
        robust = self.certifier.solver.solve(state)
        certification = self.certifier.check(state, robust, self.epsilon)
        observation = make_observation(state, robust.lower, self.epsilon, certification.status == "PASS")
        return AssessedState(state, robust, certification, observation)

    def query_interval(self, state: InformationState, edge: Edge) -> BoundResult:
        if edge not in state.missing:
            raise ValueError("Planning intervals are for unqueried edges")
        self.interval_calls += 1
        return self.certifier.moments.interval(state, edge)

    def hypothetical(self, state: InformationState, edge: Edge, q: F) -> AssessedState:
        answer = probability(q)
        bounds = self.query_interval(state, edge)
        if not bounds.lower <= answer <= bounds.upper:
            raise InfeasiblePrediction(f"Answer {answer} is outside [{bounds.lower}, {bounds.upper}]")
        self.hypothetical_calls += 1
        return self.assess(state.reveal(edge, answer))

    def view(self):
        return PlanningView(self.assess, self.query_interval, self.hypothetical)
