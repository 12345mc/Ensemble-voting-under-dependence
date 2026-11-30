"""Shared five-model tasks, analytic stopping bounds and exRL robust-value checks."""

import os
import sys
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.optimize import linprog

P = tuple(F(v, 120) for v in (84, 87, 90, 96, 102))
EPS = F(1, 100)
EDGES = tuple(combinations(range(5), 2))
TRIPLES = tuple(tuple(EDGES.index(e) for e in combinations(t, 2)) for t in combinations(range(5), 3))
FULL = (1 << len(EDGES)) - 1
BRANCH = "efc85be09f77c41b2de95e25c2a660c536f7306b"


def configure(root):
    sys.path.insert(0, str(Path(root).resolve() / "task_extention"))


def sample(root):
    configure(root)
    from rl_query.tasks.generators import TaskGenerator
    seen, records = set(), []
    for splitno, (split, count) in enumerate((("train", 96), ("validation", 32), ("test", 64))):
        rng = np.random.default_rng(np.random.SeedSequence([20261129, 508, splitno]))
        for idx in range(count):
            family = f"F{1 + idx % 4}"
            while True:
                task = TaskGenerator().generate(P, family=family, rng=rng)
                q = tuple(int(120 * x) for x in task.full_moments())
                if q not in seen:
                    break
            seen.add(q)
            records.append(dict(split=split, index=idx, family=family, q=q, task_id=task.task_id,
                                perturbations=task.metadata["perturbations"]))
    return records


def quick_pass(q, mask):
    # An (almost) disjoint-error majority guarantees at least 1 - sum of the three overlaps.
    if any(all(mask & (1 << e) for e in tri) and
           sum(1 - P[EDGES[e][0]] - P[EDGES[e][1]] + q[e] for e in tri) <= EPS for tri in TRIPLES):
        return True
    # Observing A_i subset A_j makes a failure of root j a failure of all its descendants.
    # If two roots cover all nodes, one group has >= half the weight; its root bounds accuracy.
    covers = [1 << i for i in range(5)]
    for e, (i, j) in enumerate(EDGES):
        if mask & (1 << e) and q[e] == P[i]:
            covers[j] |= covers[i]
    for root in range(5):
        for i in range(root):
            if covers[root] & (1 << i):
                covers[root] |= covers[i]
    return any(covers[i] | covers[j] == 31 for i, j in EDGES)


class PublicOracle:
    """All decisions are functions of p and the observed edges only."""
    def __init__(self):
        from rl_query.solver.certification import Certifier
        from rl_query.solver.rules import rules_for
        self.engine = Certifier(node_budget=80, witness_budget=8)
        self.rules = np.array([r.payoff for r in rules_for(5)], dtype=int)
        self.values = {}

    def exceeds(self, state, threshold):
        """Prove a strict improvement or cover every rule by a feasible adverse law."""
        from math import lcm
        from rl_query.solver.lp import solve_standard
        if state in self.values:
            return self.values[state] > threshold
        obs = dict(state.observed)
        for tri in TRIPLES:
            edges = [EDGES[e] for e in tri]
            if all(e in obs for e in edges) and 1-sum(1-P[i]-P[j]+obs[i,j] for i,j in edges) > threshold:
                return True
        system = self.engine.moments.build(state)
        remaining = list(range(len(self.rules)))
        while remaining:
            idx = remaining[-1]
            problem = system.problem(tuple(map(int, self.rules[idx])))
            proof = solve_standard(problem)
            if proof.lower(problem) > threshold:
                return True
            den = lcm(*(v.denominator for v in proof.primal))
            nums = [int(v*den) for v in proof.primal]
            if den < 10**14:
                scores = self.rules @ np.asarray(nums, dtype=np.int64)
                cutoff = den * threshold.numerator // threshold.denominator
                remaining = [i for i in remaining if scores[i] > cutoff]
            else:
                remaining = [i for i in remaining if sum(v for v,b in zip(nums,self.rules[i]) if b)
                             * threshold.denominator > den * threshold.numerator]
            if idx in remaining:
                raise ArithmeticError("rule failed its own exact adverse-law certificate")
        return False

    def value(self, state):
        if state in self.values:
            return self.values[state]
        obs = dict(state.observed)
        lower = max(P)
        for tri in TRIPLES:
            edges = [EDGES[e] for e in tri]
            if all(e in obs for e in edges):
                lower = max(lower, 1 - sum(1 - P[i] - P[j] + obs[i, j] for i, j in edges))
        system = self.engine.moments.build(state)
        rows = np.array(system.rows, dtype=int)
        # A single compatible law upper-bounds *all* deterministic voting rules. Only use
        # a numerical suggestion after checking both feasibility and every payoff exactly.
        res = linprog([0] * 32 + [1], A_eq=np.column_stack((rows, np.zeros(len(rows)))),
                      b_eq=list(map(float, system.rhs)),
                      A_ub=np.column_stack((self.rules, -np.ones(len(self.rules)))),
                      b_ub=np.zeros(len(self.rules)), method="highs")
        if res.success:
            from math import lcm
            x = [F(float(v)).limit_denominator(100000) for v in res.x[:-1]]
            den = lcm(*(v.denominator for v in x), *(v.denominator for v in system.rhs))
            if den < 10**14:
                nums = np.array([int(v * den) for v in x], dtype=np.int64)
                valid = min(nums) >= 0 and np.array_equal(rows @ nums, [int(b*den) for b in system.rhs])
                if valid and int(max(self.rules @ nums)) * lower.denominator <= den * lower.numerator:
                    self.values[state] = lower
                    return lower
        value = self.engine.solver.solve(state).exact_value
        self.values[state] = value
        return value
