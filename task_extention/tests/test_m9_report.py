"""Regression checks for M9 report scope and proof replay."""

from fractions import Fraction as F
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

import pytest

from rl_query.tasks import TaskSpec
from rl_query.tasks.model import task_payload


EXTENSION = Path(__file__).resolve().parents[1]


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(EXTENSION / "tools"))
    return import_module("m9_report")


def test_segment_requires_replayable_stopping_proof(tmp_path, report):
    identity = {"task_id": "sample", "policy": "fixed", "repetition": 0}
    episode = {**identity, "queries": [], "status": "certified", "proof_ref": "0" * 64}
    (tmp_path / "episodes.jsonl").write_text(json.dumps(episode) + "\n", encoding="utf-8")
    (tmp_path / "solver_stats.jsonl").write_text(json.dumps(identity) + "\n", encoding="utf-8")
    (tmp_path / "transitions.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="missing or invalid proofs"):
        report.verify_segment(tmp_path, 1, tasks={}, epsilon=F(0))


def test_valid_proof_cannot_be_attached_to_a_different_task(tmp_path, report):
    from rl_query.core import InformationState
    from rl_query.env import PublicPlanningService
    from rl_query.experiments.evidence import encode, save_proof
    from rl_query.solver.certification import Certifier

    task = TaskSpec.from_law((F(1, 4),) + (F(0),) * 6 + (F(3, 4),), 3, "sample")
    assessment = PublicPlanningService(Certifier(), F(0)).assess(InformationState((F(1),) * 3))
    directory = tmp_path / "proofs"
    directory.mkdir()
    reference = save_proof(directory, assessment, F(0))
    identity = {"task_id": task.task_id, "policy": "fixed", "repetition": 0}
    episode = {**identity, "queries": [], "status": "certified", "proof_ref": reference,
               "initial_proof_ref": reference, "cert_epsilon": "0", "total_cost": 0, "return": 0}
    (tmp_path / "episodes.jsonl").write_bytes(encode(episode))
    (tmp_path / "solver_stats.jsonl").write_bytes(encode(identity))
    (tmp_path / "transitions.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="Initial proof"):
        report.verify_segment(tmp_path, 1, tasks={task.task_id: task}, epsilon=F(0))


def test_ledger_uses_only_committed_prefix(tmp_path, report):
    path = tmp_path / "episodes.jsonl"
    path.write_bytes(b'{"task":"committed"}\n{"task":')
    rows, _ = report.ledger(path, 1)
    assert rows == [{"task": "committed"}]
    empty = tmp_path / "empty.jsonl"
    empty.touch()
    with pytest.raises(ValueError, match="prefix is incomplete"):
        report.ledger(empty, 1)


def test_offline_nonuniform_gain_recovers_star_example(report):
    source = EXTENSION.parent / "task_b2/part5/search_example.json"
    counts = json.loads(source.read_bytes())["counts"]
    law = tuple(F(count, sum(counts)) for count in counts)
    task = TaskSpec.from_law(law, 5, "star")
    payload = task_payload(task, F(1))
    payload.pop("probability")
    measured = report.full_information_gains({task.task_id: {"input": payload}})
    assert measured[task.task_id]["nonuniform_gain"] == F(37, 38) - F(18, 19)


def test_paired_statistics_preserve_profile_clusters_and_external_weights(report):
    tasks = {"a1": {"profile": "a", "weight": F(7, 10)},
             "a2": {"profile": "a", "weight": F(1, 10)},
             "b1": {"profile": "b", "weight": F(2, 10)}}
    graph = {"a1": F(1), "a2": F(3), "b1": F(5)}
    other = {task: F(3) for task in tasks}
    assert report.task_quantile(graph, tasks, F(1, 2)) == 1
    assert report.task_quantile(graph, tasks, F(9, 10)) == 5
    main = report.compare(graph, other, tasks, bootstrap=True)
    assert main["profile_clusters"] == 2
    assert main["mean_cost_difference"] == -1
    assert main["ci95"] == pytest.approx([-1.75, 2.0])
    assert main["conclusion"] == "advantage_not_established"
    external = report.compare(graph, other, tasks, bootstrap=False)
    assert external == {"paired_tasks": 3, "mean_cost_difference": F(-1)}


def test_online_solver_work_distinguishes_cache_hits(report):
    from rl_query.core import InformationState
    from rl_query.solver.certification import Certifier

    evaluation = import_module("m9_evaluation")
    planning = evaluation.MeasuredPlanning(Certifier(), F(0))
    state = InformationState((F(1),) * 3)
    before = planning.work_snapshot()
    assert planning.assess(state) is planning.assess(state)
    after = planning.work_snapshot()
    assert after["assessment_misses"] - before["assessment_misses"] == 1
    assert after["assessment_hits"] - before["assessment_hits"] == 1


def test_formal_evidence_is_bound_to_the_accepted_gate(tmp_path, monkeypatch, report):
    training = import_module("m8_training")
    monkeypatch.setattr(training, "EXTENSION", tmp_path)
    relative = "artifacts/verification/G08/reference.json"
    artifact = tmp_path / relative
    artifact.parent.mkdir(parents=True)
    raw = b'{"validation_bank":"frozen"}\n'
    artifact.write_bytes(raw)
    gate = tmp_path / "docs/gates/G08.json"
    gate.parent.mkdir(parents=True)
    gate.write_text(json.dumps({
        "accepted_protocol": "conservative-R", "subgates": {"conservative": {"status": "PASS"}},
        "evidence": [{"path": relative, "sha256": sha256(raw).hexdigest()}],
    }), encoding="utf-8")
    assert report.frozen_evidence("G08", "reference.json") == {"validation_bank": "frozen"}
    artifact.write_bytes(b'{"validation_bank":"different"}\n')
    with pytest.raises(ValueError, match="checksum differs"):
        report.frozen_evidence("G08", "reference.json")
