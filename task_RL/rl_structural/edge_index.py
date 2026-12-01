"""Ordered actions and triangle incidence for graph batches."""

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations


@dataclass(frozen=True)
class EdgeIndex:
    n: int

    def __post_init__(self):
        if self.n not in (3, 5, 7):
            raise ValueError(f"Unsupported graph size: {self.n}")

    @cached_property
    def edges(self):
        return tuple(combinations(range(self.n), 2))

    @cached_property
    def triples(self):
        return tuple(combinations(range(self.n), 3))

    @cached_property
    def triangle_actions(self):
        positions = {edge: i for i, edge in enumerate(self.edges)}
        return tuple(tuple(positions[edge] for edge in combinations(triple, 2)) for triple in self.triples)

    @property
    def full_mask(self):
        return (1 << len(self.edges)) - 1
