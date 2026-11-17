"""Goal-directed pair-moment queries for a FIXED majority-vote rule.

The two-copy LP is an exact model-space reformulation. Numerical answers use
HiGHS and include primal/dual diagnostics; these are not exact certificates.
Only the separate rational_certificate routine claims exact arithmetic checks.
This module is independent of Part 5's voting-weight optimization.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import isfinite

import numpy as np
from scipy.optimize import linprog


OPTIONS = {"primal_feasibility_tolerance": 1e-9,
           "dual_feasibility_tolerance": 1e-9, "time_limit": 60}
AUDIT = {"LP_calls": 0, "maximum_numerical_residual": 0.0}


@dataclass
class MomentPolytope:
    states: np.ndarray
    B: np.ndarray
    b: np.ndarray
    G: np.ndarray
    d: np.ndarray
    target: np.ndarray
    known: dict


def moment_polytope(ps, known=None):
    """Known pair values may be scalars or certified [lower,upper] bands.

    Missing pairs are unconstrained. Marginals are exact population values.
    Bands are deterministic input assumptions, not automatic confidence bounds.
    """
    ps = np.asarray(ps, dtype=float)
    k = len(ps)
    if k < 3 or k % 2 == 0 or k > 9 or not np.all(np.isfinite(ps)):
        raise ValueError("expected odd K in [3,9] and finite marginals")
    if np.any(ps < 0) or np.any(ps > 1):
        raise ValueError("marginals must lie in [0,1]")
    states = ((np.arange(2**k)[:, None] >> np.arange(k-1, -1, -1)) & 1).astype(float)
    N = len(states)
    rows, rhs = [np.ones(N), *states.T], [1.0, *ps]
    grow, grhs = [], []
    values = {} if known is None else dict(known)
    for pair, val in sorted(values.items()):
        if len(pair) != 2 or not 0 <= pair[0] < pair[1] < k:
            raise ValueError("pair indices must obey 0 <= i < j < K")
        low, high = (float(val), float(val)) if np.isscalar(val) else map(float, val)
        if not isfinite(low) or not isfinite(high) or not 0 <= low <= high <= 1:
            raise ValueError("pair values/bands must lie in [0,1]")
        h = states[:, pair[0]] * states[:, pair[1]]
        if low == high:
            rows.append(h); rhs.append(low)
        else:
            grow.extend([h, -h]); grhs.extend([high, -low])
    return MomentPolytope(states, np.array(rows), np.array(rhs),
                          np.array(grow).reshape(-1, N), np.array(grhs),
                          (states.sum(1) >= (k+1)//2).astype(float), values)


def solve(c, B, b, G=None, d=None):
    G = np.empty((0, len(c))) if G is None else G
    d = np.empty(0) if d is None else d
    result = linprog(c, A_eq=B, b_eq=b, A_ub=G if len(G) else None,
                     b_ub=d if len(G) else None, bounds=(0, None),
                     method="highs", options=OPTIONS)
    AUDIT["LP_calls"] += 1
    if not result.success:
        raise RuntimeError(f"LP status {result.status}: {result.message}")
    y, u = result.eqlin.marginals, result.ineqlin.marginals
    diag = {
        "equality_residual": float(np.max(np.abs(B @ result.x - b))),
        "inequality_violation": max(0., float(np.max(G @ result.x - d))) if len(G) else 0.,
        "negative_mass": max(0., -float(result.x.min())),
        "dual_inequality_violation": max(0., float(np.max(B.T @ y + G.T @ u - c))),
        "dual_sign_violation": max(0., float(np.max(u))) if len(u) else 0.,
        "primal_dual_gap": abs(float(c @ result.x - b @ y - d @ u)),
    }
    residual = max(diag.values())
    AUDIT["maximum_numerical_residual"] = max(AUDIT["maximum_numerical_residual"], residual)
    if residual > 1e-7:
        raise ArithmeticError(diag)
    result.diagnostics = diag
    return result


def accuracy_range(P):
    lo = solve(P.target, P.B, P.b, P.G, P.d)
    hi = solve(-P.target, P.B, P.b, P.G, P.d)
    return float(lo.fun), float(-hi.fun)


def worst_remaining_width(P, query_pairs=(), epsilon=0.):
    """Worst posterior target width over all possible query responses.

    epsilon=0 is an exact population-moment oracle. For bounded errors epsilon,
    a response y satisfies |q_e-y_e|<=epsilon for each queried pair. Two possible
    laws share a valid response iff |q_e(w_plus)-q_e(w_minus)|<=2*epsilon.
    epsilon may be scalar or a map from query pairs to nonnegative bounds.
    """
    N = len(P.states)
    zerosB, zerosG = np.zeros_like(P.B), np.zeros_like(P.G)
    B = np.block([[P.B, zerosB], [zerosB, P.B]])
    b = np.r_[P.b, P.b]
    G = np.block([[P.G, zerosG], [zerosG, P.G]])
    d = np.r_[P.d, P.d]
    hs = []
    for e in query_pairs:
        if len(e) != 2 or not 0 <= e[0] < e[1] < P.states.shape[1]:
            raise ValueError("invalid query pair")
        eps = float(epsilon[e] if isinstance(epsilon, dict) else epsilon)
        if not isfinite(eps) or eps < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        h = P.states[:, e[0]] * P.states[:, e[1]]
        hs.append(h)
        row = np.r_[h, -h]
        if eps == 0:
            B = np.vstack([B, row]); b = np.r_[b, 0.]
        else:
            G = np.vstack([G, row, -row]); d = np.r_[d, 2*eps, 2*eps]
    objective = np.r_[-P.target, P.target]
    result = solve(objective, B, b, G, d)
    plus, minus = result.x[:N], result.x[N:]
    common_response = [float(h @ ((plus+minus)/2)) for h in hs]
    return {"width": float(-result.fun), "plus": plus, "minus": minus,
            "response": common_response, "diagnostics": result.diagnostics,
            "raw": result, "B": B, "b": b, "G": G, "d": d,
            "objective": objective}


def choose_query(P, budget=1, epsilon=0.):
    """Enumerate all nonadaptive batches; score by numerical two-copy LP.

    Only P is used. No hidden oracle moment or future response is accepted.
    Adaptive repetition is a one-step greedy policy, not globally optimal.
    Scores within 1e-9 of the numerical minimum tie lexicographically.
    This does not provide a rational certificate of global batch optimality.
    """
    candidates = [e for e in combinations(range(P.states.shape[1]), 2) if e not in P.known]
    if budget < 1 or budget > len(candidates):
        raise ValueError("invalid budget")
    records = []
    for batch in combinations(candidates, budget):
        records.append((batch, worst_remaining_width(P, batch, epsilon)["width"]))
    optimum = min(v for _, v in records)
    chosen = next(batch for batch, val in records if val <= optimum + 1e-9)
    chosen_score = next(value for batch, value in records if batch == chosen)
    return chosen, chosen_score, records


def rational_certificate(answer, denominator_limit=100000):
    """Rationally reconstruct and EXACTLY check a numerical LP certificate.

    Applied to small rational-input examples only. It fails rather than hiding
    an approximate certificate; it does not turn arbitrary floating inputs into
    exact mathematics.
    """
    F = lambda x: Fraction(float(x)).limit_denominator(denominator_limit)
    B = [[F(v) for v in row] for row in answer["B"]]
    G = [[F(v) for v in row] for row in answer["G"]]
    b, d, c = [[F(v) for v in answer[key]] for key in ("b", "d", "objective")]
    res = answer["raw"]
    x, y, u = [[F(v) for v in vals] for vals in (res.x, res.eqlin.marginals, res.ineqlin.marginals)]
    dot = lambda a, b: sum((s*t for s,t in zip(a,b)), Fraction(0))
    assert min(x) >= 0
    assert all(dot(row,x) == rhs for row,rhs in zip(B,b))
    assert all(dot(row,x) <= rhs for row,rhs in zip(G,d))
    assert all(v <= 0 for v in u)
    for j, cj in enumerate(c):
        assert sum((B[i][j]*y[i] for i in range(len(y))), Fraction(0)) + sum((G[i][j]*u[i] for i in range(len(u))), Fraction(0)) <= cj
    primal, dual = dot(c,x), dot(b,y)+dot(d,u)
    assert primal == dual
    return {"exact_width": str(-primal), "primal_nonzero": {str(i):str(v) for i,v in enumerate(x) if v},
            "dual_equalities": [str(v) for v in y], "dual_inequalities": [str(v) for v in u],
            "B": [[str(v) for v in row] for row in B], "b": [str(v) for v in b],
            "G": [[str(v) for v in row] for row in G], "d": [str(v) for v in d],
            "objective": [str(v) for v in c], "status": "exact primal-dual equality verified"}
