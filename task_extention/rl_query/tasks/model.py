"""Task truth is derived from a single exact joint law."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction as F
from functools import cached_property
from hashlib import sha256
from itertools import permutations, product
import json
from types import MappingProxyType

from ..core import Edge, EdgeIndex, InformationState, probability


def payload_hash(payload):
    text = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return sha256(text.encode("ascii")).hexdigest()


def profile_id(p):
    return payload_hash(tuple(map(str, sorted(p))))[:16]


def _freeze_metadata(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_metadata(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(item) for item in value)
    return value


def _serialize_metadata(value):
    if isinstance(value, Mapping):
        return {key: _serialize_metadata(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_serialize_metadata(item) for item in value]
    return value


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    n: int
    law: tuple[F, ...]
    family: str
    profile_id: str
    metadata: Mapping = field(default_factory=dict, hash=False)

    def __post_init__(self):
        EdgeIndex(self.n)
        law = tuple(probability(value) for value in self.law)
        if len(law) != 1 << self.n or sum(law) != 1:
            raise ValueError("Joint law must have 2**n entries with total mass one")
        if not self.task_id or not self.family:
            raise ValueError("Task ID and family must be present")
        object.__setattr__(self, "law", law)
        object.__setattr__(self, "metadata", _freeze_metadata(dict(self.metadata)))
        if self.profile_id != profile_id(self.public_marginals()):
            raise ValueError("Profile ID disagrees with the law")

    @classmethod
    def from_law(cls, law, n, family, *, task_id=None, metadata=None):
        law = tuple(probability(x) for x in law)
        p = cls._marginals(law, n)
        identifier = task_id if task_id is not None else payload_hash([n, family, list(map(str, law))])[:24]
        return cls(identifier, n, law, family, profile_id(p), {} if metadata is None else metadata)

    @staticmethod
    def _marginals(law, n):
        return tuple(sum((prob for code, prob in enumerate(law) if code & (1 << (n - i - 1))), F(0))
                     for i in range(n))

    @cached_property
    def _p(self):
        return self._marginals(self.law, self.n)

    @cached_property
    def _q(self):
        result = []
        for i, j in EdgeIndex(self.n).edges:
            mask = (1 << (self.n - 1 - i)) | (1 << (self.n - 1 - j))
            result.append(sum((prob for code, prob in enumerate(self.law) if code & mask == mask), F(0)))
        return tuple(result)

    def public_marginals(self) -> tuple[F, ...]:
        return self._p

    def full_moments(self) -> tuple[F, ...]:
        return self._q

    def full_state(self) -> InformationState:
        return InformationState(self._p, tuple(zip(EdgeIndex(self.n).edges, self._q)))

    @cached_property
    def equivalence_key(self) -> str:
        index = EdgeIndex(self.n)
        q = dict(zip(index.edges, self._q))
        grouped = [[i for i, value in enumerate(self._p) if value == level] for level in sorted(set(self._p))]
        variants = (
            tuple(q[tuple(sorted((order[i], order[j])))] for i, j in index.edges)
            for blocks in product(*(permutations(group) for group in grouped))
            for order in [tuple(i for block in blocks for i in block)]
        )
        canonical = min(variants)
        return payload_hash([list(map(str, sorted(self._p))), list(map(str, canonical))])


@dataclass(frozen=True)
class TaskBank:
    dataset_id: str
    split: str
    tasks: tuple[TaskSpec, ...]
    probabilities: tuple[F, ...]

    def __post_init__(self):
        tasks = tuple(self.tasks)
        weights = tuple(probability(value) for value in self.probabilities)
        if not self.dataset_id or not self.split or not tasks or len(tasks) != len(weights):
            raise ValueError("Bank needs a split, ID, and one weight per task")
        if sum(weights) != 1 or not all(weights):
            raise ValueError("Prior probabilities must be strictly positive and sum to one")
        if len({task.task_id for task in tasks}) != len(tasks):
            raise ValueError("Duplicate task IDs")
        if len({task.n for task in tasks}) != 1:
            raise ValueError("A bank has a fixed model count")
        object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "probabilities", weights)

    @classmethod
    def create(cls, split, tasks, probabilities=None):
        tasks = tuple(tasks)
        if not tasks:
            raise ValueError("Cannot construct an empty task bank")
        weights = tuple(F(1, len(tasks)) for _ in tasks) if probabilities is None else tuple(map(probability, probabilities))
        dataset_id = payload_hash([1, split, [task_payload(task, weight) for task, weight in zip(tasks, weights, strict=True)]])
        return cls(dataset_id, split, tasks, weights)

    def training_tasks(self):
        if self.split != "train":
            raise ValueError(f"Split {self.split!r} is unavailable to training")
        return self.tasks


def task_payload(task, weight):
    return {"task_id": task.task_id, "n": task.n, "law": list(map(str, task.law)), "family": task.family,
            "profile_id": task.profile_id, "metadata": _serialize_metadata(task.metadata), "probability": str(weight)}


class QueryOracle:
    __slots__ = ("__task", "__index", "__calls")

    def __init__(self, task: TaskSpec):
        self.__task = task
        self.__index = EdgeIndex(task.n)
        self.__calls = 0

    @property
    def calls(self):
        return self.__calls

    def marginals(self):
        return self.__task.public_marginals()

    def query(self, edge: Edge) -> F:
        action = self.__index.to_action(edge)
        self.__calls += 1
        return self.__task.full_moments()[action]
