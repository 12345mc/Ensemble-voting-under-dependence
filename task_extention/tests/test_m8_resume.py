"""Recovery follows the saved counters rather than an interrupted log tail."""

from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import pytest
import torch

from rl_query.experiments.evidence import encode
from rl_query.learning.trainer import TrainingOptions


EXTENSION = Path(__file__).resolve().parents[1]


def test_m8_rejects_changed_g07_configuration_before_opening_a_bank(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXTENSION / "tools"))
    training = import_module("m8_training")
    changed = tmp_path / training.CONFIG.name
    changed.write_bytes(training.CONFIG.read_bytes() + b"\n")
    monkeypatch.setattr(training, "CONFIG", changed)
    with pytest.raises(ValueError, match="configuration disagrees with the G07 protocol"):
        training.frozen_settings()


def test_recovery_matches_the_frozen_trial_and_follows_checkpoint_lineage(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXTENSION / "tools"))
    training = import_module("m8_training")
    monkeypatch.setattr(training, "source_snapshot", lambda: "frozen")
    options = TrainingOptions(hidden=32, lr=0.0001)
    config = {
        "mode": "conservative", "certification": {"node_budget": 16},
        "training": {"device": "cpu", "interactions": 6000, "train_bank": "train", "validation_bank": "val",
                     "validation_every": 2000, "validation_seeds": [3]},
    }
    provenance = {
        "seed": 22, "options": asdict(options), "mode": "conservative", "certification": {"node_budget": 16},
        "source_sha256": "frozen", "device": "cpu", "training_bank": "train", "validation_bank": "val",
        "validation_every": 2000, "validation_seeds": [3],
    }

    def write_run(name, metadata, parent, episodes, interactions, rows):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "provenance.json").write_bytes(encode(metadata))
        (directory / "execution.json").write_bytes(encode({
            "requested_interactions": 6000, "resumed_checkpoint_sha256": parent,
        }))
        checkpoint = directory / "last.pt"
        torch.save({"kind": "training", "provenance": metadata, "episodes": episodes,
                    "interactions": interactions, "attempted_queries": interactions,
                    "gradient_steps": interactions, "best": None}, checkpoint)
        (directory / "episodes.jsonl").write_bytes(b"".join(encode({
            "cost": cost, "interactions": total, "gradients": total,
        }) for cost, total in rows))
        return sha256(checkpoint.read_bytes()).hexdigest()

    older = "general5-22-old"
    newer = "general5-22-new"
    first = write_run(older, provenance, None, 2, 4, [(2, 2), (2, 4), (2, 6)])
    write_run(newer, provenance, first, 3, 7, [(3, 7), (1, 8)])
    write_run("general5-22-other", {**provenance, "training_bank": "wrong"}, None, 1, 100, [(100, 100)])

    chain = training.recovery_chain(tmp_path.resolve(), (22, 32, 0.0001), config, options)
    assert [row["run_id"] for row in chain] == [older, newer]
    assert [row["committed_episodes"] for row in chain] == [2, 1]
    assert chain[-1]["interactions"] == 7


def test_freeze_reconciles_a_recovered_validation_curve(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(EXTENSION / "tools"))
    training = import_module("m8_training")
    monkeypatch.setattr(training, "EXTENSION", tmp_path)
    monkeypatch.setattr(training, "WORK", tmp_path)
    config = {"mode": "conservative", "certification": {}, "training": {
        "validation_seeds": [9181], "validation_bank": "frozen", "validation_every": 2,
        "interactions": 6, "device": "cpu",
    }}
    provenance = {"seed": 22, "options": {"hidden": 32}, "source_sha256": "source", "torch": "python-torch"}

    def point(at, cost):
        return {"interactions": at, "gradient_steps": at, "episodes": 384, "statuses": {"certified": 384},
                "mean_cost": str(cost), "actual_queries": cost * 384, "unresolved_states": 0}

    row = {"run_id": "final", "interactions": 6, "provenance": provenance, "validation": [point(6, 8)],
           "best": {**point(2, 8), "path": "best.pt"}, "recovery_segments": [{
               "run_id": "prior", "interactions": 4, "checkpoint_sha256": "verified-checkpoint",
               "best_at_recovery": {**point(2, 8), "path": "best.pt"},
           }]}
    observed = [{"interactions": at, "gradients": at} for at in (2, 4, 6)]
    identity = {"source_sha256": "source", "dataset_id": "frozen", "seed": 22, "mode": "conservative",
                "certification": {}, "hidden": 32, "validation_seeds": [9181], "device": "cpu", "torch": "python-torch"}
    with pytest.raises(ValueError, match="Missing validation replay at 0"):
        training.validation_curve(row, config, 384, observed)
    training.save(tmp_path / "validation_replays/initial-22-32.json",
                  {"identity": {**identity, "kind": "initial"}, "validation": point(0, 7)})
    training.save(tmp_path / "validation_replays/prior.json", {
        "identity": {**identity, "kind": "checkpoint", "checkpoint_sha256": "verified-checkpoint"},
        "validation": point(4, 9),
    })
    curve = training.validation_curve(row, config, 384, observed)
    assert [item["validation"]["interactions"] for item in curve] == [0, 2, 4, 6]
    assert [item["kind"] for item in curve] == ["validation_replay", "checkpoint_best", "validation_replay", "run_summary"]
    row["best"] = point(6, 8)
    with pytest.raises(ValueError, match="earliest best validation"):
        training.validation_curve(row, config, 384, observed)
