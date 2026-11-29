"""A public-history conditional answer model for one- and two-step planning."""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from math import exp

import numpy as np

from ..core import EdgeIndex
from ..tasks.generators import FAMILIES, GRID, TaskGenerator


class ConditionalAnswers:
    def __init__(self, planning, seed, *, candidates=128, bandwidth=F(1, 60), representatives=8):
        if candidates < 4 or candidates % 4 or bandwidth <= 0 or representatives <= 0:
            raise ValueError("Invalid conditional model parameters")
        self.planning = planning
        self.seed = seed
        self.candidates = candidates
        self.bandwidth = bandwidth
        self.representatives = representatives
        self.fallbacks = 0

    @lru_cache(maxsize=2048)
    def _samples(self, state):
        if len(state.p) != 5 or not set(state.p).issubset(GRID):
            return ()
        seed_bytes = sha256(f"{self.seed}:{state.key()}".encode("ascii")).digest()
        rng = np.random.default_rng(int.from_bytes(seed_bytes[:16], "big"))
        index = EdgeIndex(5)
        known = tuple((index.to_action(edge), value) for edge, value in state.observed)
        generator = TaskGenerator()
        samples = []
        for k in range(self.candidates):
            task = generator.generate(state.p, family=FAMILIES[k % len(FAMILIES)], rng=rng)
            moments = task.full_moments()
            distance = sum(abs(moments[action] - value) for action, value in known)
            samples.append((moments, distance))
        base = min(distance for _, distance in samples)
        return tuple((moments, exp(-float((distance - base) / self.bandwidth))) for moments, distance in samples)

    def predict(self, state, edge):
        bounds = self.planning.query_interval(state, edge)
        action = EdgeIndex(len(state.p)).to_action(edge)
        histogram = defaultdict(float)
        for moments, weight in self._samples(state):
            q = moments[action]
            if bounds.lower <= q <= bounds.upper and weight:
                histogram[q] += weight
        if not histogram:
            self.fallbacks += 1
            values = tuple(sorted({bounds.lower, bounds.upper}))
            return tuple((value, F(1, len(values))) for value in values)

        rows = [(q, F(str(weight))) for q, weight in sorted(histogram.items())]
        total = sum(weight for _, weight in rows)
        if len(rows) <= self.representatives:
            return tuple((q, weight / total) for q, weight in rows)
        representatives = defaultdict(int)
        running, row_index = rows[0][1], 0
        for k in range(self.representatives):
            quantile = total * F(2 * k + 1, 2 * self.representatives)
            while running < quantile:
                row_index += 1
                running += rows[row_index][1]
            representatives[rows[row_index][0]] += 1
        return tuple((q, F(count, self.representatives)) for q, count in sorted(representatives.items()))
