"""Policy-visible tensors and exact public information."""

from dataclasses import dataclass
from fractions import Fraction as F
from typing import Literal

import numpy as np

from .state import EdgeIndex, InformationState


def immutable_array(values, dtype):
    array = np.asarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class Observation:
    node: np.ndarray
    edge: np.ndarray
    global_features: np.ndarray
    action_mask: np.ndarray


@dataclass(frozen=True)
class PolicyInput:
    state: InformationState
    observation: Observation
    epsilon: F
    robust_lower: F
    certificate_status: Literal["PASS", "CONTINUE", "UNRESOLVED"]


def make_observation(state, lower, epsilon, done=False):
    index = EdgeIndex(len(state.p))
    known = dict(state.observed)
    edge_data = []
    for i, j in index.edges:
        ri, rj = 1 - state.p[i], 1 - state.p[j]
        observed = (i, j) in known
        d = ri + rj - 1 + known[i, j] if observed else F(0)
        edge_data.append((int(observed), d, max(0, ri + rj - 1), min(ri, rj)))
    return Observation(
        immutable_array([(p,) for p in state.p], np.float32),
        immutable_array(edge_data, np.float32),
        immutable_array((max(state.p), lower, F(len(known), len(index.edges)), epsilon), np.float32),
        immutable_array([not done and edge not in known for edge in index.edges], np.bool_),
    )
