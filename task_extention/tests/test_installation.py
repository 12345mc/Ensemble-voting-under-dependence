import importlib.metadata

import numpy as np
from scipy.optimize import linprog

import rl_query


def test_numeric_environment():
    assert rl_query.__name__ == "rl_query"
    assert importlib.metadata.version("rl-query") == "0.1.0"
    result = linprog([-1], A_ub=np.array([[1]]), b_ub=[1], method="highs")
    assert result.success and result.fun == -1
