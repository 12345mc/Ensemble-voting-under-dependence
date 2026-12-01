"""Public moment constraints and certified pair intervals."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from ..core import Edge, EdgeIndex, InformationState
from ..legacy import LegacyBackend
from .lp import solve_standard
from .proofs import LinearProgram, LinearProof, dot


class InfeasibleMoments(ValueError):
    """The complete set of public constraints admits no joint law."""

    def __init__(self, proof: LinearProof):
        super().__init__("Observed moments admit no joint distribution")
        self.proof = proof


@dataclass(frozen=True)
class MomentSystem:
    states: tuple[tuple[int, ...], ...]
    rows: tuple[tuple[int, ...], ...]
    rhs: tuple[Fraction, ...]
    full_rows: tuple[tuple[int, ...], ...]
    edges: tuple[Edge, ...]

    def problem(self, objective=None):
        objective = (0,) * len(self.states) if objective is None else tuple(objective)
        return LinearProgram(self.rows, self.rhs, objective)

    def edge_row(self, edge):
        index = EdgeIndex(len(self.states[0]))
        return self.full_rows[1 + index.n + index.to_action(edge)]

    def complete(self, law):
        moments = tuple(dot(row, law) for row in self.full_rows)
        end = 1 + len(self.states[0])
        return InformationState(moments[1:end], tuple(zip(self.edges, moments[end:], strict=True)))


@dataclass(frozen=True)
class BoundResult:
    lower: Fraction
    upper: Fraction
    lower_proof: LinearProof
    upper_proof: LinearProof
    status: str = "OPTIMAL_VERIFIED"
    exact: bool = True


class MomentService:
    def __init__(self, backend: LegacyBackend | None = None):
        self.backend = backend if backend is not None else LegacyBackend()

    @lru_cache(maxsize=2)
    def _catalog(self, n):
        states = tuple(tuple(map(int, row)) for row in self.backend.state_table(n))
        edges = EdgeIndex(n).edges
        rows = ((1,) * len(states), *zip(*states),
                *(tuple(row[i] * row[j] for row in states) for i, j in edges))
        return states, rows, edges

    @lru_cache(maxsize=8192)
    def build(self, state: InformationState) -> MomentSystem:
        n = len(state.p)
        states, rows, edges = self._catalog(n)
        index = EdgeIndex(n)
        observed_rows = tuple(rows[1 + n + index.to_action(edge)] for edge, _ in state.observed)
        return MomentSystem(states, (*rows[:1 + n], *observed_rows),
                            (Fraction(1), *state.p, *(q for _, q in state.observed)), rows, edges)

    @lru_cache(maxsize=8192)
    def feasible(self, state) -> LinearProof:
        return solve_standard(self.build(state).problem())

    def bounds(self, state, objective) -> BoundResult:
        system = self.build(state)
        lower_problem = system.problem(objective)
        lower = solve_standard(lower_problem)
        if lower.primal is None:
            raise InfeasibleMoments(lower)
        upper_problem = system.problem(-value for value in lower_problem.objective)
        upper = solve_standard(upper_problem)
        return BoundResult(lower.lower(lower_problem), -upper.lower(upper_problem), lower, upper)

    @lru_cache(maxsize=8192)
    def interval(self, state, edge) -> BoundResult:
        return self.bounds(state, self.build(state).edge_row(edge))
