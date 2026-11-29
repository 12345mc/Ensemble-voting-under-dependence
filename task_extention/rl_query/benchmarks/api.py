"""Benchmark registry and data contract shared by internal and external sources."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction as F
import re
from typing import Protocol

from ..core import EdgeIndex
from ..tasks import TaskBank


@dataclass(frozen=True)
class ReferenceSpec:
    kind: str
    scope: str
    values: dict[str, F]
    source: str


@dataclass(frozen=True)
class BenchmarkSpec:
    benchmark_id: str
    version: str
    n: int
    epsilon: F
    query_cost: F
    certificate_profile: str
    reference: ReferenceSpec | None = None

    def __post_init__(self):
        EdgeIndex(self.n)
        if not 0 <= self.epsilon <= 1 or self.query_cost != 1:
            raise ValueError("V1 expects a probability tolerance and unit query cost")


@dataclass(frozen=True)
class ValidationReport:
    task_count: int
    profiles: int
    distinct_information_tasks: int


class Benchmark(Protocol):
    def spec(self) -> BenchmarkSpec: ...
    def build_bank(self, split: str, *, seed: int, config: dict) -> TaskBank: ...
    def validate(self, bank: TaskBank) -> ValidationReport: ...


def validate_bank(spec, bank):
    if any(task.n != spec.n for task in bank.tasks):
        raise ValueError("Bank model count disagrees with benchmark")
    unique = {task.equivalence_key for task in bank.tasks}
    if len(unique) != len(bank.tasks):
        raise ValueError("Equivalent public-moment tasks occur more than once")
    return ValidationReport(len(bank.tasks), len({task.profile_id for task in bank.tasks}), len(unique))


class BenchmarkRegistry:
    def __init__(self):
        self._factories: dict[str, Callable[[], Benchmark]] = {}

    def register(self, benchmark_id, factory):
        if not re.fullmatch(r"[a-z][a-z0-9_]*", benchmark_id) or benchmark_id in self._factories:
            raise ValueError(f"Invalid or duplicate benchmark ID {benchmark_id!r}")
        self._factories[benchmark_id] = factory

    def get(self, benchmark_id):
        if benchmark_id not in self._factories:
            raise ValueError(f"Unknown benchmark {benchmark_id!r}")
        instance = self._factories[benchmark_id]()
        if instance.spec().benchmark_id != benchmark_id:
            raise ValueError("Registration ID disagrees with benchmark spec")
        return instance

    def names(self):
        return tuple(sorted(self._factories))
