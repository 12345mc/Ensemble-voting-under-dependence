"""Private evaluator and paired task-level benchmark metrics."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache

from ..solver.certification import verify_certificate
from ..solver.robust import RobustSolver


class Evaluator:
    def __init__(self, epsilon):
        self.epsilon = epsilon
        self._private = RobustSolver()

    @lru_cache(maxsize=4096)
    def verify(self, state, robust, certification):
        return verify_certificate(state, robust, self.epsilon, certification, self._private.moments)

    def measure(self, task, run):
        if run.status != "certified":
            return None
        final = run.final
        if final is None or final.certification.status != "PASS" or not self.verify(final.state, final.robust, final.certification):
            raise ArithmeticError("A successful episode has no verified stopping proof")
        exact_full = self._private.solve(task.full_state()).exact_value
        gap = exact_full - final.robust.lower
        if not 0 <= gap <= self.epsilon:
            raise ArithmeticError("Certified episode violated its exact offline guarantee")
        return gap


def budget_curve(episode, horizon):
    if episode.initial is None:
        return (None,) * (1 + horizon)
    values = [episode.initial.robust.lower]
    values.extend(step.assessment.robust.lower if step.assessment is not None else None for step in episode.transitions)
    hold = values[-1] if episode.status == "certified" else None
    return tuple(values + [hold] * (horizon + 1 - len(values)))


class MetricAggregator:
    def __init__(self, bank, horizon):
        self.weights = {task.task_id: weight for task, weight in zip(bank.tasks, bank.probabilities, strict=True)}
        self.horizon = horizon

    def aggregate(self, runs):
        grouped = defaultdict(list)
        for episode in runs:
            grouped[episode.task_id].append(episode)
        status = Counter(episode.status for episode in runs)
        complete = set(grouped) == set(self.weights) and status == {"certified": len(runs)}
        result = {
            "tasks": len(self.weights), "covered_tasks": len(grouped), "episodes": len(runs),
            "status": dict(sorted(status.items())), "zero_cost": sum(e.status == "certified" and e.cost == 0 for e in runs),
            "actual_queries": sum(e.cost for e in runs), "unresolved_states": sum(e.unresolved_count for e in runs),
            "hypothetical_calls": sum(e.hypothetical_calls for e in runs), "seconds": sum(e.seconds for e in runs),
            "mean_cost": None, "max_cost": None, "budget_curve": None,
        }
        if complete:
            result["mean_cost"] = sum(self.weights[task] * F(sum(e.cost for e in entries), len(entries))
                                      for task, entries in grouped.items())
            result["max_cost"] = max(episode.cost for episode in runs)
            curves = {task: tuple(budget_curve(episode, self.horizon) for episode in entries)
                      for task, entries in grouped.items()}
            result["budget_curve"] = tuple(sum(
                self.weights[task] * sum(values[budget] for values in series) / len(series)
                for task, series in curves.items()
            ) for budget in range(self.horizon + 1))
        return result
