"""Bounded R08 diagnostic for the full-size moment system and its proof limits."""

from fractions import Fraction as F

from audit_inputs import save
from rl_stage2.adapters.legacy import activate_legacy, local_path
from rl_structural.pairbench import fixture
from rl_structural.edge_index import EdgeIndex
from rl_structural.environment import assess

activate_legacy()
from pairbench.core import bits
from rl_query.solver.lp import solve_standard
from rl_query.solver.proofs import LinearProgram, dot, feasible_law, verify_linear


def interval(p, observed, law, states, payoff):
    constraints = ((1,) * len(states), *(tuple(col) for col in zip(*states, strict=True)),
                   *(tuple(row[i] * row[j] for row in states) for (i, j), _ in observed))
    rhs = (F(1), *p, *(q for _, q in observed))
    lower, upper = (LinearProgram(constraints, rhs, tuple(sign * v for v in payoff)) for sign in (1, -1))
    if not feasible_law(lower, law):
        raise ArithmeticError("The private fixture law does not satisfy its public moments")
    lo, hi = (solve_standard(problem) for problem in (lower, upper))
    if not verify_linear(lower, lo) or not verify_linear(upper, hi):
        raise ArithmeticError("Fixed-rule optimum could not be verified with rational arithmetic")
    realized = dot(law, payoff)
    a, b = lo.lower(lower), -hi.lower(upper)
    assert a <= realized <= b
    return {"lower": str(a), "upper": str(b), "width": str(b - a),
            "realized": str(realized), "columns": len(states), "equalities": len(rhs)}


def main():
    training = local_path("artifacts/verification/RG08/training.json")
    if not training.is_file():
        raise ValueError("General7 diagnostic requires independently verified mixed-size training")
    width = fixture("b2_width7_7")
    task = width.bank.tasks[0]
    states = tuple(bits(7, state) for state in range(128))
    payoff = tuple(int(sum(row) >= 4) for row in states)
    p = task.public_marginals()
    full = tuple(zip(EdgeIndex(7).edges, task.full_moments(), strict=True))
    near = full[:-1]
    adjacent_edges = set(map(tuple, task.metadata["adjacent_edges"]))
    partial = tuple(row for row in full if row[0] in adjacent_edges)
    values = {}
    for history in ((), partial, near, full):
        result = interval(p, history, task.law, states, payoff)
        proof = assess(p, history, width.epsilon, "structural_proof").proof
        assert proof.status == "UNRESOLVED"
        result["structural"] = proof.status
        result["generic_accuracy_upper"] = "1"
        values[str(len(history))] = result
    for count, expected in zip(("0", "6", "21"), task.metadata["actual_width_reference"], strict=True):
        assert abs(F(values[count]["width"]) - F(expected)) < F(1, 1_000_000)
    for fewer, more in zip(("0", "6"), ("6", "21"), strict=True):
        assert F(values[fewer]["lower"]) <= F(values[more]["lower"])
        assert F(values[fewer]["upper"]) >= F(values[more]["upper"])
    general = fixture("b8_mixed_7")
    evidence = {"status": "BLOCKED", "restricted_status": "DEFERRED",
                "reason": "No complete rule/outer optimizer or reliable completion-bound certificate for Full7",
                "math_pilot": {"fixture": width.name, "task": task.task_id,
                               "bounds_for_fixed_majority": values},
                "general_fixture": {"name": general.name, "dataset": general.bank.dataset_id,
                                    "tasks": len(general.bank.tasks)}}
    save("artifacts/verification/RG08/general-seven.json", evidence)
    print("Fixed-majority LP checks passed; Full7 certificate remains unavailable")


if __name__ == "__main__":
    main()
