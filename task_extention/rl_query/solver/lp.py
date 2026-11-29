"""HiGHS candidates with rational verification and exact simplex fallback."""

from fractions import Fraction

from scipy.optimize import linprog

from .proofs import LinearProgram, LinearProof, verify_linear


def reconstruct(values):
    return tuple(Fraction(float(value)).limit_denominator(1_000_000) for value in values)


def _numerical(problem: LinearProgram):
    rows = [[float(value) for value in row] for row in problem.rows]
    rhs = list(map(float, problem.rhs))
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    result = linprog(
        [float(value) for value in problem.objective],
        A_eq=rows or None,
        b_eq=rhs or None,
        method="highs-ds",
        options=options,
    )
    if result.success:
        return LinearProof(reconstruct(result.x), reconstruct(result.eqlin.marginals))
    if result.status == 2:
        size = len(rhs)
        phase = linprog(
            [0] * len(problem.objective) + [1] * size,
            A_eq=[row + [int(i == j) * (1 if rhs[i] >= 0 else -1) for j in range(size)]
                  for i, row in enumerate(rows)],
            b_eq=rhs,
            method="highs-ds",
            options=options,
        )
        if phase.success:
            return LinearProof(None, reconstruct(phase.eqlin.marginals))
    return None


def _pivot(rows, rhs, basis, leaving, entering):
    factor = rows[leaving][entering]
    rows[leaving] = [value / factor for value in rows[leaving]]
    rhs[leaving] /= factor
    pivot_row = rows[leaving]
    for index, row in enumerate(rows):
        if index == leaving or not (factor := row[entering]):
            continue
        rows[index] = [value - factor * pivot for value, pivot in zip(row, pivot_row)]
        rhs[index] -= factor * rhs[leaving]
    basis[leaving] = entering


def _simplex(rows, rhs, basis, costs, allowed):
    """Optimize a feasible tableau with Bland tie-breaking."""
    while True:
        basic_costs = [(index, costs[column]) for index, column in enumerate(basis) if costs[column]]
        entering = next((column for column in range(allowed) if column not in basis
                         and costs[column] < sum(cost * rows[row][column] for row, cost in basic_costs)), None)
        if entering is None:
            return sum((cost * rhs[row] for row, cost in basic_costs), Fraction())
        eligible = [row for row, coefficients in enumerate(rows) if coefficients[entering] > 0]
        if not eligible:
            raise ArithmeticError("Unbounded standard LP")
        leaving = min(eligible, key=lambda row: (rhs[row] / rows[row][entering], basis[row]))
        _pivot(rows, rhs, basis, leaving, entering)


def _exact(problem: LinearProgram):
    width = len(problem.objective)
    count = len(problem.rhs)
    signs = [1 if value >= 0 else -1 for value in problem.rhs]
    rows = [[Fraction(sign * value) for value in row] + [Fraction(index == column) for column in range(count)]
            for index, (row, sign) in enumerate(zip(problem.rows, signs))]
    rhs = [abs(Fraction(value)) for value in problem.rhs]
    basis = list(range(width, width + count))

    def dual(costs):
        return tuple(sign * sum((costs[column] * row[width + index] for row, column in zip(rows, basis)
                                 if costs[column]), Fraction())
                     for index, sign in enumerate(signs))

    phase_one = (0,) * width + (1,) * count
    if _simplex(rows, rhs, basis, phase_one, width + count) > 0:
        return LinearProof(None, dual(phase_one))

    for row_index in reversed(range(len(basis))):
        if basis[row_index] < width:
            continue
        entering = next((column for column in range(width) if rows[row_index][column] and column not in basis), None)
        if entering is None:
            for values in (rows, rhs, basis):
                del values[row_index]
        else:
            _pivot(rows, rhs, basis, row_index, entering)

    costs = problem.objective + (0,) * count
    _simplex(rows, rhs, basis, costs, width)
    primal = [Fraction()] * width
    for column, value in zip(basis, rhs):
        primal[column] = value
    return LinearProof(tuple(primal), dual(costs))


def solve_standard(problem: LinearProgram, *, exact_only: bool = False) -> LinearProof:
    """Solve a bounded LP, proving either optimality or infeasibility."""
    if not exact_only and problem.objective:
        try:
            proof = _numerical(problem)
        except (ValueError, OverflowError):
            proof = None
        if proof is not None and verify_linear(problem, proof):
            return proof
    proof = _exact(problem)
    if not verify_linear(problem, proof):
        raise ArithmeticError("Exact LP produced an invalid certificate")
    return proof
