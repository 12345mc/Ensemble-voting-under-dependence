"""Encode exact five-model correctness laws from common held-out rows."""

from fractions import Fraction as F

import numpy as np

from ...core import EdgeIndex
from ...tasks import TaskSpec


def correctness_to_task(correctness, *, task_id, family, metadata):
    matrix = np.asarray(correctness)
    if matrix.ndim != 2 or matrix.shape[1] != 5 or not len(matrix):
        raise ValueError("Correctness must have shape (nonzero rows, 5)")
    if not np.isin(matrix, (0, 1)).all():
        raise ValueError("Correctness entries must be binary")
    matrix = matrix.astype(np.int64)
    codes = matrix @ np.array((16, 8, 4, 2, 1))
    counts = np.bincount(codes, minlength=32)
    task = TaskSpec.from_law(
        tuple(F(int(count), len(matrix)) for count in counts), 5, family,
        task_id=task_id, metadata=metadata,
    )
    direct_p = tuple(F(int(count), len(matrix)) for count in matrix.sum(axis=0))
    direct_q = tuple(F(int(matrix[:, i] @ matrix[:, j]), len(matrix)) for i, j in EdgeIndex(5).edges)
    if task.public_marginals() != direct_p or task.full_moments() != direct_q:
        raise ValueError("Encoded law disagrees with direct correctness counts")
    return task
