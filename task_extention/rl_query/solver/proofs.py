"""Independent rational checks for linear-programming certificates."""

from dataclasses import dataclass
from fractions import Fraction


def dot(left, right):
    return sum((a * b for a, b in zip(left, right, strict=True) if a and b), Fraction())


@dataclass(frozen=True)
class LinearProgram:
    """Minimize objective @ x under rows @ x == rhs and x >= 0."""

    rows: tuple[tuple[int | Fraction, ...], ...]
    rhs: tuple[Fraction, ...]
    objective: tuple[int | Fraction, ...]

    def __post_init__(self):
        if len(self.rows) != len(self.rhs) or any(len(row) != len(self.objective) for row in self.rows):
            raise ValueError("Inconsistent dimensions in linear program")


@dataclass(frozen=True)
class LinearProof:
    primal: tuple[Fraction, ...] | None
    dual: tuple[Fraction, ...]

    def lower(self, problem: LinearProgram) -> Fraction:
        return dot(problem.rhs, self.dual)


def feasible_law(problem: LinearProgram, primal) -> bool:
    return (len(primal) == len(problem.objective)
            and all(isinstance(value, Fraction) and value >= 0 for value in primal)
            and all(dot(row, primal) == rhs for row, rhs in zip(problem.rows, problem.rhs)))


def verify_linear(problem: LinearProgram, proof: LinearProof) -> bool:
    """Check an attained optimum or a strict Farkas infeasibility witness."""
    if len(proof.dual) != len(problem.rhs) or any(not isinstance(x, Fraction) for x in proof.dual):
        return False
    columns = zip(*problem.rows) if problem.rows else [()] * len(problem.objective)
    value = proof.lower(problem)
    if proof.primal is None:
        return value > 0 and all(dot(column, proof.dual) <= 0 for column in columns)
    return (feasible_law(problem, proof.primal)
            and all(dot(column, proof.dual) <= cost for column, cost in zip(columns, problem.objective))
            and value == dot(problem.objective, proof.primal))
