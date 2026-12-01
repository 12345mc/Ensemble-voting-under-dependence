"""Exact Bellman recursions for a finite prior and for fixed query orders."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache

from ..core import EdgeIndex, InformationState


class UnresolvedReference(RuntimeError):
    """The selected certifier could not decide a state used by an exact reference."""


@dataclass(frozen=True)
class Decision:
    mean: F
    worst: int
    actions: tuple[int, ...]


@dataclass(frozen=True)
class DPEntry:
    state: InformationState
    value: Decision
    matched_hypotheses: int
    certificate_method: str
    stopped: bool
    proof: object


@dataclass(frozen=True)
class FixedEntry:
    mask: int
    survival: F
    mean: F
    worst: int
    next_action: int | None


def exact_status(planning, state):
    status, method, proof = planning.certifier.stop_decision(state, planning.epsilon)
    if status == "UNRESOLVED":
        raise UnresolvedReference(f"Certification unresolved for public state {state.key()}")
    return status == "PASS", method, proof


def homogeneous_prior(bank):
    profiles = {task.public_marginals() for task in bank.tasks}
    if len(profiles) != 1:
        raise ValueError("An exact finite reference needs one labelled marginal vector")
    return next(iter(profiles))


class FinitePriorDP:
    def __init__(self, bank, planning):
        self.p = homogeneous_prior(bank)
        self.prior_id = bank.dataset_id
        self.index = EdgeIndex(len(self.p))
        self.rows = tuple(task.full_moments() for task in bank.tasks)
        self.weights = bank.probabilities
        self.planning = planning
        self.entries = {}

    def solve(self, state=None):
        state = InformationState(self.p) if state is None else state
        if state.p != self.p:
            raise ValueError("History marginals mismatch the finite prior")
        if state in self.entries:
            return self.entries[state].value
        observed = tuple((self.index.to_action(edge), q) for edge, q in state.observed)
        live = [index for index, row in enumerate(self.rows) if all(row[action] == q for action, q in observed)]
        if not live:
            raise ValueError("No hypothesis matches the public history")
        passed, method, proof = exact_status(self.planning, state)
        if passed:
            decision = Decision(F(0), 0, ())
        else:
            total = sum(self.weights[index] for index in live)
            results = {}
            for edge in state.missing:
                action = self.index.to_action(edge)
                groups = {}
                for index in live:
                    q = self.rows[index][action]
                    groups[q] = groups.get(q, F(0)) + self.weights[index]
                branches = [(weight / total, self.solve(state.reveal(edge, q))) for q, weight in sorted(groups.items())]
                results[action] = (1 + sum(weight * branch.mean for weight, branch in branches),
                                   1 + max(branch.worst for _, branch in branches))
            if not results:
                raise UnresolvedReference("All pairs queried without exact certification")
            mean, worst = min(results.values())
            decision = Decision(mean, worst, tuple(action for action, score in results.items() if score == (mean, worst)))
        self.entries[state] = DPEntry(state, decision, len(live), method, passed, proof)
        return decision

    def reset(self, public, *, seed):
        self.solve(public.state)

    def act(self, public):
        actions = self.solve(public.state).actions
        if not actions or not public.observation.action_mask[actions[0]]:
            raise UnresolvedReference("Finite-prior reference has no legal action")
        return actions[0]


def optimize_fixed(bank, planning):
    p = homogeneous_prior(bank)
    index = EdgeIndex(len(p))
    complete = tuple(dict(task.full_state().observed) for task in bank.tasks)
    table = {}

    @cache
    def evaluate(mask):
        queried = tuple(edge for i, edge in enumerate(index.edges) if mask & (1 << i))
        states = (InformationState(p, tuple((edge, full[edge]) for edge in queried)) for full in complete)
        alive = sum(weight for state, weight in zip(states, bank.probabilities) if not exact_status(planning, state)[0])
        if not alive:
            entry = FixedEntry(mask, F(0), F(0), 0, None)
        else:
            candidates = []
            for action in range(len(index.edges)):
                if not mask & (1 << action):
                    future = evaluate(mask | (1 << action))
                    candidates.append((alive + future.mean, 1 + future.worst, action))
            if not candidates:
                raise UnresolvedReference("No fixed-order continuation after all queries")
            mean, worst, action = min(candidates)
            entry = FixedEntry(mask, alive, mean, worst, action)
        table[mask] = entry
        return entry

    best = evaluate(0)
    state, order = best, []
    while state.next_action is not None:
        order.append(state.next_action)
        state = table[state.mask | (1 << state.next_action)]
    order.extend(i for i in range(len(index.edges)) if i not in order)
    return best, tuple(order), table
