"""PairBench structural environment with public-only certification and observation."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations

import numpy as np

from rl_stage2.adapters.pairbench import Fixture
from rl_stage2.core.edge_index import EdgeIndex
from rl_stage2.core.features import PublicFeatures, readonly
from pairbench import proofs
from pairbench.core import QueryOracle


@dataclass(frozen=True)
class Assessment:
    lower: F
    weights: tuple
    proof: proofs.StructuralResult


@lru_cache(maxsize=65536)
def assess(p, observed, epsilon, profile):
    """Build a feasible voting rule and verify PairBench's public proof."""
    d = {e: 1 - p[e[0]] - p[e[1]] + q for e, q in observed}
    triangle = next((t for t in combinations(range(len(p)), 3)
                     if all(d.get(e) == 0 for e in combinations(t, 2))), None)
    if triangle is None:
        winner = max(range(len(p)), key=p.__getitem__)
        weights = tuple(F(i == winner) for i in range(len(p)))
        lower = p[winner]
    else:
        # A strict majority of three can fail only if at least two are wrong.
        weights = tuple(F(1, 3) if i in triangle else F(0) for i in range(len(p)))
        lower = 1 - sum(d[e] for e in combinations(triangle, 2))
    result = proofs.check(p, observed, lower, epsilon, profile)
    if result.status != "UNRESOLVED" and not proofs.verify(result, p, observed, lower, epsilon, profile):
        raise ArithmeticError("Public structural proof failed replay")
    return Assessment(lower, weights, result)


@lru_cache(maxsize=65536)
def observation(p, observed, epsilon, profile):
    index = EdgeIndex(len(p))
    result = assess(p, observed, epsilon, profile)
    q = dict(observed)
    done = result.proof.status == "PASS"
    error = [1 - value for value in p]
    edges = []
    for i, j in index.edges:
        known = (i, j) in q
        d = error[i] + error[j] - 1 + q[i, j] if known else F(0)
        lo, hi = max(F(0), error[i] + error[j] - 1), min(error[i], error[j])
        edges.append((known, d, lo, hi, d / hi if known and hi else 0))
    lo, hi = result.proof.u_lower, result.proof.u_upper
    gap = max(F(0), (F(1) if hi is None else hi) - result.lower)
    globals_ = (max(p), result.lower, F(len(observed), len(index.edges)), epsilon,
                0 if lo is None else lo, 1 if hi is None else hi, lo is not None, hi is not None,
                gap, hi - lo if lo is not None and hi is not None else 0,
                *(result.proof.status == status for status in ("CONTINUE", "UNRESOLVED", "PASS")))
    triangles = []
    for triple, actions in zip(index.triples, index.triangle_actions, strict=True):
        known_sum = sum(edges[a][1] for a in actions)
        lo_missing = sum(edges[a][2] for a in actions if not edges[a][0])
        hi_missing = sum(edges[a][3] for a in actions if not edges[a][0])
        triple_max = min(edges[a][1] if edges[a][0] else edges[a][3] for a in actions)
        guarantee = max(*(p[i] for i in triple), 1 - max(F(0), known_sum + lo_missing - 2 * triple_max))
        triangles.append((F(sum(edges[a][0] for a in actions), 3), known_sum, lo_missing, hi_missing,
                          guarantee, max(F(0), guarantee - result.lower)))
    return PublicFeatures(readonly([(v,) for v in p]), readonly(edges), readonly(globals_),
                          readonly(triangles), readonly([not done and e not in q for e in index.edges],
                                                       dtype=np.bool_), gap)


class Episode:
    @classmethod
    def from_fixture(cls, fixture: Fixture, task):
        return cls(task, fixture.profile, fixture.epsilon)

    def __init__(self, task, profile, epsilon):
        self.index = EdgeIndex(task.n)
        self.oracle = QueryOracle(task)
        self.p = self.oracle.marginals()
        self.profile = profile
        self.epsilon = epsilon
        self.actions = []
        self.mask = 0
        self._known = {}

    @property
    def observed(self):
        return tuple(sorted(self._known.items()))

    @property
    def assessment(self):
        return assess(self.p, self.observed, self.epsilon, self.profile)

    @property
    def features(self):
        return observation(self.p, self.observed, self.epsilon, self.profile)

    def step(self, action):
        if (not 0 <= action < len(self.index.edges) or self.mask & (1 << action)
                or self.assessment.proof.status == "PASS"):
            raise ValueError("Query action is illegal")
        edge = self.index.edges[action]
        self._known[edge] = self.oracle.query(edge)
        self.actions.append(action)
        self.mask |= 1 << action
        result = self.assessment
        if self.mask == self.index.full_mask and result.proof.status != "PASS":
            raise ValueError("Full measurement is outside the certified structural domain")
        return result


def verify_end(task, profile, epsilon, actions):
    """Reconstruct the oracle transcript and independently check the returned rule."""
    episode = Episode(task, profile, epsilon)
    for action in actions:
        episode.step(action)
    result = episode.assessment
    if result.proof.status != "PASS" or not proofs.verify(
            result.proof, episode.p, episode.observed, result.lower, epsilon, profile):
        raise ValueError("Episode did not end with a replayable proof")
    if result.proof.method == "zero_triangle":
        required = tuple(F(value) for value in result.proof.evidence["required_weights"])
        valid = result.lower == 1 and result.weights == required
    else:
        valid = result.weights.count(F(1)) == 1 and result.lower == episode.p[result.weights.index(F(1))]
    if not valid or sum(result.weights) != 1 or result.proof.u_upper - result.lower > epsilon:
        raise ValueError("Returned voting rule did not meet the certified bound")
    return result
