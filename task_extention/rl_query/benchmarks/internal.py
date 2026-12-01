"""Exact internal reference tasks and the independent regression fixtures."""

from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from ..core import EdgeIndex
from ..solver.certification.analytic import hidden_law, hidden_state
from ..tasks import TaskBank, TaskSpec
from ..tasks.generators import FAMILIES, TaskGenerator
from .api import BenchmarkSpec, ReferenceSpec, ValidationReport, validate_bank


REPORT = "report_09_taskB-project2_zh(2).pdf"
B2 = Path(__file__).resolve().parents[3] / "task_b2"


def r3_law(p, joint_errors):
    """Mass for zero triple co-error, as in report (2), equation (18)."""
    law = [F(0)] * 8
    errors = tuple(1 - value for value in p)
    for d, (i, j) in zip(joint_errors, EdgeIndex(3).edges, strict=True):
        law[7 - (1 << (2 - i)) - (1 << (2 - j))] = d
    for i in range(3):
        total = sum(value for edge, value in zip(EdgeIndex(3).edges, joint_errors) if i in edge)
        law[7 - (1 << (2 - i))] = errors[i] - total
    law[7] = 1 - sum(errors) + sum(joint_errors)
    return tuple(law)


class R3Table:
    def spec(self):
        reference = ReferenceSpec("proven", "Three equiprobable report Table 1 inputs; exact, epsilon=0",
                                  {"adaptive_mean": F(7, 3), "fixed_mean": F(8, 3),
                                   "adaptive_worst": F(3), "fixed_worst": F(3)}, f"{REPORT} §4.2, p. 7")
        return BenchmarkSpec("r3_table1", "1", 3, F(0), F(1), "r3_analytic", reference)

    def build_bank(self, split, *, seed, config):
        if config:
            raise ValueError("R3 Table 1 has no dataset options")
        p = (F(4, 5), F(3, 5), F(1, 2))
        matrix = [(F(1, 20), F(3, 20), F(0)), (F(3, 20), F(0), F(1, 20)), (F(0), F(0), F(1, 10))]
        return TaskBank.create(split, [TaskSpec.from_law(r3_law(p, d), 3, "r3_table1", task_id=name)
                                       for name, d in zip(("I", "II", "III"), matrix)])

    def validate(self, bank):
        return validate_bank(self.spec(), bank)


class HiddenTripleFive(R3Table):
    def spec(self):
        reference = ReferenceSpec("proven", "Ten equiprobable positions; exact, 0 <= epsilon < 1/8",
                                  {"adaptive_mean": F(51, 10), "fixed_mean": F(38, 5),
                                   "adaptive_worst": F(7), "fixed_worst": F(10)}, f"{REPORT} §4.3 and Appendix A")
        return BenchmarkSpec("hidden_triple5", "1", 5, F(1, 100), F(1), "hidden_proof", reference)

    def build_bank(self, split, *, seed, config):
        if config:
            raise ValueError("Hidden Triple has no dataset options")
        tasks = [TaskSpec.from_law(hidden_law(triple), 5, "hidden_triple",
                                   task_id="T" + "".join(str(i + 1) for i in triple),
                                   metadata={"hidden_triple": triple})
                 for triple in combinations(range(5), 3)]
        return TaskBank.create(split, tasks)

    def validate(self, bank):
        if any(task.n != 5 or task.public_marginals() != (F(3, 4),) * 5 for task in bank.tasks):
            raise ValueError("Hidden Triple requires five classifiers with marginals 3/4")
        # All ten labelled positions are distinct Oracle responses under the
        # fixed public node labels, even though they share a permutation class.
        distinct = {task.full_state() for task in bank.tasks}
        expected = {hidden_state(triple) for triple in combinations(range(5), 3)}
        if distinct != expected or len(bank.tasks) != len(expected) or set(bank.probabilities) != {F(1, 10)}:
            raise ValueError("Hidden Triple needs all ten labelled positions with equal probabilities")
        return ValidationReport(len(bank.tasks), 1, len(distinct))


class RandomThree(R3Table):
    def spec(self):
        return BenchmarkSpec("r3_random", "1", 3, F(0), F(1), "r3_analytic")

    def build_bank(self, split, *, seed, config):
        size = _requested_size(config, 16)
        rng = np.random.default_rng(seed)
        tasks, seen = [], set()
        for _ in range(size * 64):
            counts = rng.integers(1, 20, size=8)
            task = TaskSpec.from_law(tuple(F(int(x), int(sum(counts))) for x in counts), 3, "r3_random")
            if task.equivalence_key not in seen:
                seen.add(task.equivalence_key)
                tasks.append(task)
                if len(tasks) == size:
                    return TaskBank.create(split, tasks)
        raise RuntimeError("Could not generate enough distinct three-model tasks")


class FinitePriorFive(R3Table):
    def spec(self):
        return BenchmarkSpec("finite_prior5", "1", 5, F(1, 100), F(1), "general",
                             ReferenceSpec("exact_dp", "Explicit finite bank and exact certification", {}, "V1 §9.3"))

    def build_bank(self, split, *, seed, config):
        size = _requested_size(config, 8)
        if not 8 <= size <= 16:
            raise ValueError("finite_prior5 requires 8–16 hypotheses")
        p = tuple(map(F, ("7/10", "29/40", "3/4", "4/5", "17/20")))
        generator, rng = TaskGenerator(), np.random.default_rng(seed)
        tasks, seen = [], set()
        for _ in range(size * 64):
            task = generator.generate(p, family=FAMILIES[len(tasks) % 4], rng=rng)
            if task.equivalence_key not in seen:
                tasks.append(task)
                seen.add(task.equivalence_key)
                if len(tasks) == size:
                    return TaskBank.create(split, tasks)
        raise RuntimeError("Could not generate the distinct finite prior")


def product_law(p):
    from math import prod

    return tuple(prod(value if code & (1 << (len(p) - model - 1)) else 1 - value
                      for model, value in enumerate(p)) for code in range(1 << len(p)))


class SolverRegression(R3Table):
    def spec(self):
        return BenchmarkSpec("solver_regression", "1", 5, F(1, 100), F(1), "general",
                             ReferenceSpec("solver_fixture", "Exact robust-value checks; outside R cost statistics",
                                           {"star": F(37, 38), "triangle": F(163, 200)}, "B2 Parts 5–6"))

    def build_bank(self, split, *, seed, config):
        if config:
            raise ValueError("Mathematical fixtures have no dataset options")
        counts = json.loads((B2 / "part5/search_example.json").read_text(encoding="utf-8"))["counts"]
        p = tuple(map(F, ("3/5", "13/20", "7/10", "3/4", "4/5")))
        star = tuple(F(value, sum(counts)) for value in counts)
        return TaskBank.create(split, [TaskSpec.from_law(star, 5, "star"),
                                      TaskSpec.from_law(product_law(p), 5, "triangle")])


class HistoricalPartSix(SolverRegression):
    def spec(self):
        return BenchmarkSpec("historical_part6", "1", 5, F(1, 100), F(1), "general",
                             ReferenceSpec("historical_fixture", "Product answers, fixed horizon, original objective",
                                           {}, "task_b2/part6_joint_design/results/"))

    def build_bank(self, split, *, seed, config):
        if config:
            raise ValueError("Historical fixtures have no dataset options")
        scenarios = (("3/5", "13/20", "7/10", "3/4", "4/5"), ("11/20", "13/20", "7/10", "4/5", "9/10"))
        return TaskBank.create(split, [TaskSpec.from_law(product_law(tuple(map(F, p))), 5, "part6_product")
                                      for p in scenarios])


def _requested_size(config, fallback):
    size = config.get("size", fallback)
    if set(config) - {"size"} or type(size) is not int or size <= 0:
        raise ValueError("Expected a positive dataset size")
    return size
