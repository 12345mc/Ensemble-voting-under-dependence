"""Rebuild and validate the complete pilot without opening a formal test bank."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

from rl_query.benchmarks.general import GeneralFive
from rl_query.core import EdgeIndex
from rl_query.tasks.generators import BASE_SEED, GRID, build_pilot
from rl_query.tasks.store import read_bank, write_bank


EXTENSION = Path(__file__).resolve().parents[1]


def main():
    bank = build_pilot(BASE_SEED)
    rebuilt = build_pilot(BASE_SEED)
    assert len(bank.tasks) == 256 and bank == rebuilt
    expected = Counter({"F1": 64, "F2": 64, "F3": 64, "F4": 64})
    assert Counter(task.family for task in bank.tasks) == expected
    states = tuple(product((0, 1), repeat=5))
    edges = EdgeIndex(5).edges
    for term in bank.tasks:
        assert min(term.law) >= 0 and sum(term.law) == 1
        assert all((120 * value).denominator == 1 for value in term.law)
        p = tuple(sum(mass for row, mass in zip(states, term.law) if row[i]) for i in range(5))
        q = tuple(sum(mass for row, mass in zip(states, term.law) if row[i] and row[j]) for i, j in edges)
        assert set(p).issubset(GRID) and p == term.public_marginals()
        assert q == term.full_moments()
    report = GeneralFive().validate(bank)
    assert report.distinct_information_tasks == 256
    assert sum(bank.probabilities) == 1 and set(bank.probabilities) == {F(1, 256)}
    manifest = write_bank(bank, benchmark_id="general5", seed=BASE_SEED, config={"pilot_size": 256})
    assert read_bank(bank.dataset_id, benchmark_id="general5") == bank
    directory = EXTENSION / "artifacts/verification/G03"
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"tasks": report.task_count, "unique_complete_moment_classes": report.distinct_information_tasks,
               "profiles": report.profiles, "checked_laws_and_moments": 256, "deterministic_rebuild": True}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (directory / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Validated 256 pilot tasks, exact moments and a byte-for-byte stable bank ID: {bank.dataset_id}")


if __name__ == "__main__":
    main()
