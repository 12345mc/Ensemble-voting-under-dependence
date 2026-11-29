"""Tests for accepting baseline selection from frozen validation ledgers."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import pytest

from rl_query.experiments.evidence import encode
from rl_query.tasks import TaskBank, TaskSpec


EXTENSION = Path(__file__).resolve().parents[1]


def test_freeze_recomputes_the_weighted_baseline_and_rejects_duplicate_repeats(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXTENSION / "tools"))
    validation = import_module("m8_validation")
    monkeypatch.setattr(validation, "WORK", tmp_path)
    monkeypatch.setattr(validation, "BASELINES", ("random", "fixed"))
    monkeypatch.setattr(validation, "source_snapshot", lambda: "frozen-source")

    tasks = (
        TaskSpec.from_law((F(1, 4),) + (F(0),) * 30 + (F(3, 4),), 5, "a"),
        TaskSpec.from_law((F(1, 3),) + (F(0),) * 30 + (F(2, 3),), 5, "b"),
    )
    bank = TaskBank.create("validation", tasks, (F(1, 3), F(2, 3)))
    directory = tmp_path / "validation"
    directory.mkdir()
    expected_hashes = {}
    for task, cost in zip(tasks, (1, 4), strict=True):
        rows = [
            {"task": task.task_id, "policy": "random", "repetition": repetition, "status": "certified",
             "cost": cost, "unresolved": 0, "hypothetical_calls": 0, "seconds": 1}
            for repetition in range(10)
        ]
        rows.append({**rows[0], "policy": "fixed", "cost": 2})
        record = {"complete": True, "profile": task.profile_id, "dataset": bank.dataset_id,
                  "source_sha256": "frozen-source", "rows": rows}
        raw = encode(record)
        path = directory / f"{task.profile_id}.json"
        path.write_bytes(raw)
        expected_hashes[task.profile_id] = sha256(raw).hexdigest()
    result = validation.assemble(bank, expected_hashes)
    assert result["all_certified"]
    assert result["ledger_sha256"] == expected_hashes
    assert result["metrics"]["random"]["mean_cost"] == F(3)
    assert result["metrics"]["fixed"]["mean_cost"] == F(2)
    record["rows"][1]["repetition"] = 0
    path.write_bytes(encode(record))
    with pytest.raises(ValueError, match="coverage or repetitions disagree"):
        validation.assemble(bank, expected_hashes)


def test_validation_profile_has_one_writer(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXTENSION / "tools"))
    validation = import_module("m8_validation")
    monkeypatch.setattr(validation, "WORK", tmp_path)
    monkeypatch.setattr(validation, "evaluate_locked_profile", lambda *args: True)
    directory = tmp_path / "validation"
    directory.mkdir()
    job = ("dataset", "profile", [])
    with validation.FileLock(directory / "profile.lock"):
        assert validation.evaluate_profile(job) == ("profile", False)
    assert validation.evaluate_profile(job) == ("profile", True)


def test_validation_continues_from_written_rows_and_stops_when_stalled(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXTENSION / "tools"))
    validation = import_module("m8_validation")
    monkeypatch.setattr(validation, "WORK", tmp_path)
    monkeypatch.setattr(validation, "ProcessPoolExecutor",
                        lambda max_workers, max_tasks_per_child: ThreadPoolExecutor(max_workers=max_workers))
    attempts = Counter()

    def evaluate(job):
        _, profile, _ = job
        attempts[profile] += 1
        if profile == "stalled":
            return profile, False
        validation.save(tmp_path / "validation" / f"{profile}.json", {"rows": list(range(attempts[profile]))})
        return profile, attempts[profile] == 2

    monkeypatch.setattr(validation, "evaluate_profile", evaluate)
    assert not validation.run_profiles("dataset", {"resumes": [], "stalled": []}, 1, 3)
    assert attempts == {"resumes": 2, "stalled": 1}
