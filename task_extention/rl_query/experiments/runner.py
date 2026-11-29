"""Expose only PolicyInput to policies, and retain all attempted episodes."""

from dataclasses import dataclass
from fractions import Fraction as F
from time import perf_counter

from ..core import Edge, InformationState
from ..env import InvalidActionError, PairQueryEnv, PublicPlanningService
from ..env.planning import AssessedState
from ..tasks import QueryOracle, TaskSpec


@dataclass(frozen=True)
class Transition:
    before: InformationState
    after: InformationState
    action: int
    edge: Edge
    answer: F
    cost: int
    reward: float
    terminated: bool
    truncated: bool
    assessment: AssessedState | None


@dataclass(frozen=True)
class EpisodeResult:
    task_id: str
    seed: int
    status: str
    initial: AssessedState | None
    final: AssessedState | None
    transitions: tuple[Transition, ...]
    unresolved_count: int
    failure_detail: str | None
    hypothetical_calls: int
    interval_calls: int
    seconds: float

    @property
    def cost(self):
        return sum(step.cost for step in self.transitions)

    @property
    def reward(self):
        return sum(step.reward for step in self.transitions)


class EpisodeRunner:
    def __init__(self, planning: PublicPlanningService, *, mode="exact"):
        self.planning = planning
        self.mode = mode

    def run(self, task: TaskSpec, policy, *, seed=0):
        start = perf_counter()
        start_hypothetical = self.planning.hypothetical_calls
        start_intervals = self.planning.interval_calls
        oracle = QueryOracle(task)
        env = PairQueryEnv(oracle, self.planning, epsilon=self.planning.epsilon, mode=self.mode)
        env.reset(seed=seed)
        initial = env.assessed
        transitions = []
        status, detail = env.failure, env.failure_detail
        if not env.terminated and not env.truncated:
            try:
                policy.reset(env.public_input(), seed=seed)
                while not env.terminated and not env.truncated:
                    before = env.state
                    action = policy.act(env.public_input())
                    _, reward, passed, truncated, info = env.step(action)
                    transitions.append(Transition(before, env.state, action, info["edge"], info["q"],
                                                  info["cost"], reward, passed, truncated, env.assessed))
                status, detail = env.failure, env.failure_detail
            except InvalidActionError as error:
                status, detail = "invalid_action", str(error)
            except (ArithmeticError, ValueError, RuntimeError) as error:
                status, detail = "policy_failed", str(error)
        if env.terminated:
            status = "certified"
        if oracle.calls != len(transitions):
            raise ArithmeticError("Query accounting missed an oracle call")
        return EpisodeResult(task.task_id, seed, status, initial, env.assessed, tuple(transitions),
                             env.unresolved_count, detail, self.planning.hypothetical_calls - start_hypothetical,
                             self.planning.interval_calls - start_intervals, perf_counter() - start)
