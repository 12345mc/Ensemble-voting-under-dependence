"""Bridge the vendored Hidden Triple fixture to the V1 host contracts."""

from fractions import Fraction as F

from ..api import BenchmarkSpec
from ..internal import HiddenTripleFive
from ...tasks import TaskBank, TaskSpec


class PairBenchHiddenFive:
    def spec(self):
        reference = HiddenTripleFive().spec().reference
        return BenchmarkSpec("b3_hidden_5", "1.0.0", 5, F(1, 100), F(1), "hidden_proof", reference)

    def build_bank(self, split, *, seed, config):
        try:
            from pairbench import Benchmark
        except ModuleNotFoundError as error:
            if error.name != "pairbench":
                raise
            raise ValueError("Install the vendored task_extention/source/rl_benchmark_suite package") from error
        if split != "fixture" or config:
            raise ValueError("PairBench Hidden Triple supports its frozen fixture split")
        source = Benchmark("b3_hidden_5")
        original = source.build_bank(split, seed=seed, config={"static": True})
        report = source.validate(original)
        if not report.valid:
            raise ValueError(f"Invalid PairBench fixture: {report.errors}")
        tasks = tuple(TaskSpec.from_law(task.law, task.n, task.family, task_id=task.task_id,
                                        metadata={**task.metadata, "pairbench_bank": original.dataset_id})
                      for task in original.tasks)
        return TaskBank.create(split, tasks, original.probabilities)

    def validate(self, bank):
        if bank.split != "fixture" or any(task.family != self.spec().benchmark_id for task in bank.tasks):
            raise ValueError("Bank is outside the PairBench fixture scope")
        return HiddenTripleFive().validate(bank)
