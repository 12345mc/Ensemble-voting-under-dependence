"""The fixed-marginal five-model V1 benchmark."""

from fractions import Fraction as F

from ..tasks.generators import SPLITS, build_pilot, build_splits
from .api import BenchmarkSpec, validate_bank


class GeneralFive:
    def spec(self):
        return BenchmarkSpec("general5", "1", 5, F(1, 100), F(1), "general")

    def build_bank(self, split, *, seed, config):
        if split not in SPLITS:
            raise ValueError(f"Unknown general5 split {split!r}")
        if split == "pilot":
            allowed = {"pilot_size"}
        else:
            allowed = {"pilot_size", "train_profiles", "held_profiles", "tasks_per_profile", "ood_size"}
        if unknown := set(config) - allowed:
            raise ValueError(f"Unknown general5 options {sorted(unknown)}")
        if split == "pilot":
            return build_pilot(seed, config.get("pilot_size", 256))
        return build_splits(seed, **config)[split]

    def validate(self, bank):
        return validate_bank(self.spec(), bank)


def default_registry():
    from .api import BenchmarkRegistry
    from .external.fixtures import PairBenchHiddenFive
    from .external.openml_binary import ExternalOpenMLFive
    from .internal import FinitePriorFive, HiddenTripleFive, HistoricalPartSix, R3Table, RandomThree, SolverRegression

    registry = BenchmarkRegistry()
    for factory in (GeneralFive, R3Table, RandomThree, HiddenTripleFive, FinitePriorFive,
                    SolverRegression, HistoricalPartSix, PairBenchHiddenFive, ExternalOpenMLFive):
        registry.register(factory().spec().benchmark_id, factory)
    return registry
