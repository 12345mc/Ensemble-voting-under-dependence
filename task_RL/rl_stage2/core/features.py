"""Build R04 certificate and triangle features from the already-public assessment."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations

import numpy as np

EDGES = tuple(combinations(range(5), 2))
TRIPLES = tuple(combinations(range(5), 3))
TRIPLE_EDGES = tuple(tuple(combinations(members, 2)) for members in TRIPLES)


@dataclass(frozen=True)
class PublicFeatures:
    node: np.ndarray
    edge: np.ndarray
    global_features: np.ndarray
    triangle: np.ndarray
    action_mask: np.ndarray
    gap: F


def readonly(values, *, dtype=np.float32):
    array = np.asarray(values, dtype=dtype)
    if not np.isfinite(array).all():
        raise ArithmeticError("Public features must be finite")
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


def encode_public(assessed):
    state, old = assessed.state, assessed.observation
    certificate = assessed.certification
    if len(state.p) != 5:
        raise ValueError("R04 features require five public nodes")
    errors = [1 - p for p in state.p]
    observed = dict(state.observed)
    common = {(i, j): 1 - state.p[i] - state.p[j] + q for (i, j), q in observed.items()}
    low = {(i, j): max(F(0), errors[i] + errors[j] - 1) for i, j in EDGES}
    high = {(i, j): min(errors[i], errors[j]) for i, j in EDGES}
    normalized = [common[edge] / high[edge] if edge in common and high[edge] else F(0) for edge in EDGES]
    edges = np.column_stack((old.edge, np.asarray(normalized, dtype=np.float32)))
    lower, upper = certificate.u_lower, certificate.u_upper
    # A strict completion witness establishes a lower bound. Its upper value 1 is the analytic fallback.
    if getattr(certificate, "method", None) == "completion_witness" and upper == 1:
        upper = None
    lower_present, upper_present = lower is not None, upper is not None
    lower_value = lower if lower_present else F(0)
    upper_value = upper if upper_present else F(1)
    gap = max(F(0), upper_value - assessed.robust.lower)
    span = upper - lower if lower_present and upper_present else F(0)
    flags = [certificate.status == name for name in ("CONTINUE", "UNRESOLVED", "PASS")]
    if sum(flags) != 1 or span < 0:
        raise ValueError("Invalid public certificate status or bound interval")
    global_features = [*old.global_features, lower_value, upper_value, lower_present, upper_present, gap, span, *flags]
    triangles = []
    for triple, edges_in_triple in zip(TRIPLES, TRIPLE_EDGES, strict=True):
        known = [edge for edge in edges_in_triple if edge in common]
        missing = [edge for edge in edges_in_triple if edge not in common]
        known_sum = sum((common[edge] for edge in known), F(0))
        lo_missing = sum((low[edge] for edge in missing), F(0))
        hi_missing = sum((high[edge] for edge in missing), F(0))
        # For three voters the majority error is sum(d_ij) - 2*P(all error).
        triple_error_max = min(common.get(edge, high[edge]) for edge in edges_in_triple)
        majority_upper = 1 - max(F(0), known_sum + lo_missing - 2 * triple_error_max)
        upper_guarantee = max(*(state.p[i] for i in triple), majority_upper)
        triangles.append((F(len(known), 3), known_sum, lo_missing, hi_missing, upper_guarantee,
                          max(F(0), upper_guarantee - assessed.robust.lower)))
    return PublicFeatures(readonly(old.node), readonly(edges), readonly(global_features), readonly(triangles),
                          readonly(old.action_mask, dtype=np.bool_), gap)
