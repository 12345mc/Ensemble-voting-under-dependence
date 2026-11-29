"""Exact values, public histories and canonical edge indices."""

from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json


type Edge = tuple[int, int]


def exact(value: Fraction | int | str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, int, str)):
        raise ValueError("Expected an integer or exact rational number")
    return Fraction(value)


def probability(value: Fraction | int | str) -> Fraction:
    result = exact(value)
    if not 0 <= result <= 1:
        raise ValueError("Probability must be in [0, 1]")
    return result


@dataclass(frozen=True)
class EdgeIndex:
    n: int
    edges: tuple[Edge, ...] = field(init=False)

    def __post_init__(self):
        if type(self.n) is not int or self.n not in (3, 5):
            raise ValueError("V1 supports three or five models")
        object.__setattr__(self, "edges", tuple(combinations(range(self.n), 2)))

    def to_action(self, edge: Edge) -> int:
        if (type(edge) is not tuple or len(edge) != 2
                or any(type(node) is not int for node in edge) or edge not in self.edges):
            raise ValueError(f"Invalid edge {edge!r}")
        return self.edges.index(edge)

    def to_edge(self, action: int) -> Edge:
        if type(action) is not int or not 0 <= action < len(self.edges):
            raise ValueError(f"Invalid action {action!r}")
        return self.edges[action]


@dataclass(frozen=True)
class InformationState:
    p: tuple[Fraction, ...]
    observed: tuple[tuple[Edge, Fraction], ...] = ()

    def __post_init__(self):
        p = tuple(probability(value) for value in self.p)
        index = EdgeIndex(len(p))
        observed = {}
        for edge, value in self.observed:
            i, j = index.to_edge(index.to_action(edge))
            if edge in observed:
                raise ValueError(f"Duplicate edge {edge}")
            q = probability(value)
            if not max(0, p[i] + p[j] - 1) <= q <= min(p[i], p[j]):
                raise ValueError(f"Answer for {edge} violates Fréchet bounds")
            observed[edge] = q
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "observed", tuple(sorted(observed.items())))

    @property
    def missing(self) -> tuple[Edge, ...]:
        known = dict(self.observed)
        return tuple(edge for edge in EdgeIndex(len(self.p)).edges if edge not in known)

    def reveal(self, edge: Edge, q: Fraction) -> "InformationState":
        return InformationState(self.p, (*self.observed, (edge, q)))

    def key(self) -> str:
        payload = [1, list(map(str, self.p)), [(edge, str(q)) for edge, q in self.observed]]
        return sha256(json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()
