"""Exact threshold proofs by the complementary zero-or-tight disjunction."""

from dataclasses import dataclass
from fractions import Fraction as F

from ..lp import solve_standard
from ..proofs import LinearProgram, LinearProof, dot, feasible_law, verify_linear


@dataclass(frozen=True)
class Witness:
    rule_id: int
    law: tuple[F, ...]
    eta: tuple[F, ...]


@dataclass(frozen=True)
class Leaf:
    problem: str
    proof: LinearProof


@dataclass(frozen=True)
class Split:
    state_code: int
    zero: "Leaf | Split | Pending"
    tight: "Leaf | Split | Pending"


@dataclass(frozen=True)
class Pending:
    reason: str = "node_budget"


@dataclass
class SearchBudget:
    limit: int
    nodes: int = 0
    lp_calls: int = 0

    def solve(self, problem):
        self.lp_calls += 1
        return solve_standard(problem)


def primal_problem(system, rule, zeros):
    active = [k for k in range(len(rule.payoff)) if k not in zeros]
    rows = tuple(tuple(row[k] for k in active) for row in system.rows)
    return active, LinearProgram(rows, system.rhs, tuple(-rule.payoff[k] for k in active))


def dual_problem(system, rule, tights, full_rhs=None):
    rhs = tuple(map(F, rule.payoff))
    free = len(system.full_rows)
    slack = [k for k in range(len(rhs)) if k not in tights]
    rows = tuple((*column, *(-value for value in column), *(int(k == index) for index in slack))
                 for k, column in enumerate(zip(*system.full_rows)))
    if full_rhs is None:
        full_rhs = (F(0),) * free
    objective = (*(-value for value in full_rhs), *full_rhs, *(0 for _ in slack))
    return LinearProgram(rows, rhs, objective)


def witness_value(system, rule, witness):
    if (rule.rule_id != witness.rule_id or len(witness.eta) != len(system.full_rows)
            or not all(isinstance(value, F) for value in witness.eta)
            or not feasible_law(system.problem(), witness.law)):
        return None
    if any(dot(column, witness.eta) > cost for column, cost in zip(zip(*system.full_rows), rule.payoff)):
        return None
    return sum((dot(row, witness.law) * value for row, value in zip(system.full_rows, witness.eta) if value), F(0))


def search_rule(system, rule, threshold, budget, root=None):
    """Return a complete or partial tree, or a feasible high-value completion."""
    size = len(rule.payoff)
    free = len(system.full_rows)

    def visit(zeros, tights, root_proof=None):
        if budget.nodes >= budget.limit:
            return Pending()
        budget.nodes += 1
        active, primal = primal_problem(system, rule, zeros)
        px = root_proof if root_proof is not None else budget.solve(primal)
        if px.primal is None or -px.lower(primal) <= threshold:
            return Leaf("primal", px)
        support = dict(zip(active, px.primal))
        law = tuple(support.get(k, F(0)) for k in range(size))
        moments = tuple(dot(row, law) for row in system.full_rows)
        dual = dual_problem(system, rule, tights, moments)
        dy = budget.solve(dual)
        if dy.primal is None:
            return Leaf("dual", dy)
        if -dy.lower(dual) > threshold:
            return Witness(rule.rule_id, law, tuple(a - b for a, b in zip(dy.primal[:free], dy.primal[free:2 * free])))
        slack_codes = (k for k in range(size) if k not in tights)
        violations = [(law[k] * slack, k) for k, slack in zip(slack_codes, dy.primal[2 * free:])
                      if law[k] and slack]
        if not violations:
            raise ArithmeticError("Verified complementary solution conflicts with the threshold")
        _, code = max(violations, key=lambda pair: (pair[0], -pair[1]))
        zero = visit(zeros | {code}, tights)
        if isinstance(zero, Witness):
            return zero
        tight = visit(zeros, tights | {code})
        if isinstance(tight, Witness):
            return tight
        return Split(code, zero, tight)

    return visit(frozenset(), frozenset(), root)


def has_pending(tree):
    if isinstance(tree, Split):
        return has_pending(tree.zero) or has_pending(tree.tight)
    return isinstance(tree, Pending)


def replay_tree(system, rule, threshold, tree, zeros=frozenset(), tights=frozenset()):
    if isinstance(tree, Split):
        code = tree.state_code
        return (type(code) is int and 0 <= code < len(rule.payoff)
                and code not in zeros and code not in tights
                and replay_tree(system, rule, threshold, tree.zero, zeros | {code}, tights)
                and replay_tree(system, rule, threshold, tree.tight, zeros, tights | {code}))
    if not isinstance(tree, Leaf):
        return False
    if tree.problem == "primal":
        _, problem = primal_problem(system, rule, zeros)
        return verify_linear(problem, tree.proof) and (
            tree.proof.primal is None or -tree.proof.lower(problem) <= threshold
        )
    return (tree.problem == "dual" and tree.proof.primal is None
            and verify_linear(dual_problem(system, rule, tights), tree.proof))
