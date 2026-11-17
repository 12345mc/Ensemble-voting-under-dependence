"""Unified majority-vote bounds under marginal and optional pairwise information.

Full joint distributions: arbitrary marginals and any subset of pair moments.
Symmetric reduction: only common marginals and a common moment for ALL pairs.
LP results are numerical, with returned attaining witnesses and primal/dual
diagnostics. They are not exact-arithmetic certificates.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import isfinite, sqrt
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from scipy.optimize import linprog


@dataclass
class BoundsResult:
    feasible: bool
    minimum: float | None
    maximum: float | None
    lower_weights: np.ndarray | None
    upper_weights: np.ndarray | None
    variables: int
    equalities: int
    diagnostics: dict
    elapsed_seconds: float

    @property
    def width(self):
        return self.maximum - self.minimum if self.feasible else None


def _real(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("expected a finite real number")
    return float(value)


def _probability(value):
    value = _real(value)
    if not 0 <= value <= 1:
        raise ValueError("marginal probabilities must be in [0,1]")
    return value


def _odd_k(k):
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 1 or k % 2 == 0:
        raise ValueError("K must be a positive odd integer")
    return int(k)


def _marginals(ps):
    ps = tuple(_probability(p) for p in ps)
    _odd_k(len(ps))
    return ps


def _pair_keys(k, values):
    for key in values:
        if (not isinstance(key, tuple) or len(key) != 2
                or any(isinstance(i, bool) or not isinstance(i, Integral) for i in key)
                or not 0 <= key[0] < key[1] < k):
            raise ValueError("pair keys must be zero-based tuples (i,j) with 0 <= i < j < K")


@lru_cache(maxsize=4)
def state_table(k):
    k = _odd_k(k)
    if k > 15:
        raise ValueError("full enumeration is limited to K<=15; use a justified reduction for larger K")
    states = ((np.arange(2**k)[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)
    states.setflags(write=False)
    return states


def independent_accuracy(ps):
    """Independent baseline via Poisson-binomial convolution."""
    ps = _marginals(ps)
    pmf = np.array([1.0])
    for p in ps:
        pmf = np.convolve(pmf, [1 - p, p])
    return float(pmf[(len(ps) + 1) // 2:].sum())


def correlations_to_moments(ps, correlations):
    """Convert a specified subset of correlations; does not assert joint feasibility."""
    ps = _marginals(ps)
    _pair_keys(len(ps), correlations)
    moments = {}
    for (i, j), rho in correlations.items():
        rho = _real(rho)
        if not -1 <= rho <= 1:
            raise ValueError("correlation must be in [-1,1]")
        if ps[i] in (0, 1) or ps[j] in (0, 1):
            raise ValueError("correlation is undefined for constant indicators; supply pair moments directly")
        moments[(i, j)] = ps[i] * ps[j] + rho * sqrt(ps[i] * (1 - ps[i]) * ps[j] * (1 - ps[j]))
    return moments


def _diagnose(result, a_eq, b_eq, objective):
    x = result.x
    dual = result.eqlin.marginals
    diagnostics = {
        "primal_equality_residual": float(np.max(np.abs(a_eq @ x - b_eq))),
        "negative_mass_violation": max(0.0, -float(x.min())),
        "dual_inequality_violation": max(0.0, float(np.max(a_eq.T @ dual - objective))),
        "primal_dual_gap": abs(float(objective @ x - b_eq @ dual)),
    }
    if max(diagnostics.values()) > 1e-7:
        raise ArithmeticError(f"LP did not meet validation tolerances: {diagnostics}")
    return diagnostics


def _solve(a_eq, b_eq, objective):
    start = perf_counter()
    options = {"primal_feasibility_tolerance": 1e-9,
               "dual_feasibility_tolerance": 1e-9, "time_limit": 120}
    lo = linprog(objective, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs", options=options)
    if lo.status == 2:
        return BoundsResult(False, None, None, None, None, len(objective), len(b_eq), {}, perf_counter() - start)
    if not lo.success:
        raise RuntimeError(f"Minimum LP failed (status {lo.status}): {lo.message}")
    hi = linprog(-objective, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs", options=options)
    if not hi.success:
        raise RuntimeError(f"Maximum LP failed (status {hi.status}): {hi.message}")
    dlo = _diagnose(lo, a_eq, b_eq, objective)
    dhi = _diagnose(hi, a_eq, b_eq, -objective)
    diagnostics = {name: max(dlo[name], dhi[name]) for name in dlo}
    return BoundsResult(True, float(objective @ lo.x), float(objective @ hi.x),
                        lo.x, hi.x, len(objective), len(b_eq), diagnostics, perf_counter() - start)


def majority_bounds(ps, pair_moments=None):
    """Optimize over all joint distributions, with optional partial pair data.

    None or {} means no pair constraints. Missing pairs are unknown, not zero.
    Marginals are validated; impossible finite pair moments are left to the LP
    to report as infeasible. No symmetry or independence is imposed.
    """
    ps = _marginals(ps)
    moments = {} if pair_moments is None else dict(pair_moments)
    _pair_keys(len(ps), moments)
    states = state_table(len(ps))
    rows = [np.ones(len(states)), *states.T]
    rhs = [1.0, *ps]
    for (i, j), q in sorted(moments.items()):
        rows.append(states[:, i] * states[:, j])
        rhs.append(_real(q))
    objective = (states.sum(axis=1) >= (len(ps) + 1) // 2).astype(float)
    return _solve(np.array(rows, dtype=float), np.array(rhs), objective)


def symmetric_bounds(k, p, q=None):
    """Exact LP reduction in model space, solved numerically with K+1 variables.

    p must be the marginal of every variable. If q is supplied, it must be
    the moment of every distinct pair. This is NOT a mean-moment shortcut for
    heterogeneous marginals or an arbitrary pattern of known pairs.
    Returned weights are P(S=s), s=0,...,K, not probabilities of binary states.
    """
    k, p = _odd_k(k), _probability(p)
    if q is not None and k == 1:
        raise ValueError("K=1 has no pair moments")
    s = np.arange(k + 1, dtype=float)
    rows, rhs = [np.ones(k + 1), s / k], [1.0, p]
    if q is not None:
        rows.append(s * (s - 1) / (k * (k - 1)))
        rhs.append(_real(q))
    return _solve(np.array(rows), np.array(rhs), (s >= (k + 1) // 2).astype(float))


def all_pairs(k, q):
    k = _odd_k(k)
    return {pair: q for pair in combinations(range(k), 2)}


def reference_mixture(ps, mixing_weight):
    """Explicit valid law: independent draws mixed with a shared-U threshold law.

    With probability lambda use Zi=1{U<pi}; otherwise draw independent Zi.
    q_ij=(1-lambda)*pi*pj+lambda*min(pi,pj). Unequal pi produce unequal rhos.
    Returns a full state probability vector and its pair moments.
    """
    ps, lam = _marginals(ps), _probability(mixing_weight)
    states = state_table(len(ps))
    probabilities = np.array(ps)
    independent = np.prod(np.where(states == 1, probabilities, 1 - probabilities), axis=1)
    shared = np.zeros(len(states))
    cuts = sorted({0.0, 1.0, *ps})
    powers = 2 ** np.arange(len(ps) - 1, -1, -1)
    for lo, hi in zip(cuts, cuts[1:]):
        z = (np.array(ps) > (lo + hi) / 2).astype(int)
        shared[int(z @ powers)] += hi - lo
    law = (1 - lam) * independent + lam * shared
    moments = {(i, j): (1 - lam) * ps[i] * ps[j] + lam * min(ps[i], ps[j])
               for i, j in combinations(range(len(ps)), 2)}
    assert abs(law.sum() - 1) < 1e-12 and law.min() >= 0
    assert np.max(np.abs(states.T @ law - probabilities)) < 1e-12
    for (i, j), q in moments.items():
        assert abs(float((states[:, i] * states[:, j]) @ law) - q) < 1e-12
    accuracy = float((states.sum(axis=1) >= (len(ps) + 1) // 2) @ law)
    return law, moments, accuracy
