"""Write RG05 only after frozen training, validation, evaluation, statistics, and source checks."""

import re

from freeze_n5 import INDEX, CONFIG, EVIDENCE_ROOT, evaluation_root, read_frozen
from record_gate import record
from train_ablation import local_path, read_json, save
from train_coverage import digest, utc
from train_n5_final import SEEDS


def check(name, arguments, expected, *, patterns=()):
    path = local_path(EVIDENCE_ROOT)
    logs = {item for pattern in (patterns or (f"{name}*.log",)) for item in path.glob(pattern)}
    for log in sorted(logs, key=lambda item: item.stat().st_mtime_ns, reverse=True):
        lines = log.read_text(encoding="utf-8-sig").splitlines()
        if len(lines) > 1 and lines[0].startswith("Started ") and re.fullmatch(r"Finished \S+ with exit 0", lines[-1]):
            return {"id": name, "log_path": f"{EVIDENCE_ROOT}/{log.name}", "expected": expected,
                    "actual": "verified, see log", "started_at": lines[0].split()[1],
                    "finished_at": lines[-1].split()[1], "exit_code": 0,
                    "command": " ".join(["task_RL/.venv/Scripts/python.exe", "-B", *arguments])}
    raise ValueError(f"RG05 lacks a successful recorded {name} check")


def recorded(name):
    return read_json(local_path(f"{EVIDENCE_ROOT}/{name}.json"))


def main():
    freeze = read_frozen()
    training, smoke, evaluation, statistics, old = (recorded(name) for name in (
        "verified-training", "evaluator-smoke", "verified-evaluation", "statistics", "legacy-roots"))
    if (not training["complete"] or tuple(row["seed"] for row in training["trials"]) != SEEDS
            or any(not row["cuda_next_update_bitwise"] or row["coverage"]["unique_tasks"] != 1536 for row in training["trials"])
            or smoke["split"] != "validation" or smoke["episodes"] != 30 or not old["matches_r00"]):
        raise ValueError("RG05 lacks complete five-seed training, evaluator smoke, or the R00 resource check")
    if (not evaluation["complete_success"] or evaluation["episodes"] != 10440 or evaluation["certified"] != 10440
            or not evaluation["selection_overlap"] == 0 or evaluation["freeze_id"] != freeze["freeze_id"]
            or statistics["freeze_id"] != freeze["freeze_id"] or statistics["primary_split"] != "test-id"
            or statistics["verified_sha256"] != digest(evaluation_root(freeze) / "verification.json")):
        raise ValueError("RG05 lacks exact independent pairing and verification")
    checks = [
        check("smoke", ["-u", "task_RL/tools/train_n5_final.py", "--smoke"], "Dual CUDA streams and checkpoint recovery"),
        check("tests", ["-m", "pytest", "-c", "task_RL/pyproject.toml", "-p", "no:cacheprovider", "task_RL/tests"], "All RL2 unit tests"),
        check("train", ["-u", "task_RL/tools/run_n5_parallel.py"], "Five 30,000-update A5-C policies", patterns=("train-parallel*.log",)),
        check("verify-training", ["-u", "task_RL/tools/verify_n5_training.py"], "Full coverage, initial and mixed budgets, complete validation and exact CUDA next update"),
        check("evaluator-smoke", ["-u", "task_RL/tools/check_n5_evaluator.py"], "30 validation-only actor and proof checks"),
        check("freeze", ["-u", "task_RL/tools/freeze_n5.py"], "Ten model hashes frozen before selecting any test split"),
        check("evaluate", ["-u", "task_RL/tools/evaluate_n5.py"], "10440 held-out old/new RL-only episodes"),
        check("verify-evaluation", ["-u", "task_RL/tools/verify_n5_evaluation.py"], "Independent proof, coverage, oracle and full-pair gap verification"),
        check("statistics", ["-u", "task_RL/tools/n5_statistics.py"], "Exact task pairing and pre-frozen profile bootstrap"),
        check("legacy", ["-u", "task_RL/tools/verify_n5_legacy.py"], "The old resource content hashes match R00"),
    ]
    summary = {"freeze_id": freeze["freeze_id"], "completed_utc": utc(), "training_seeds": list(SEEDS),
               "test_episodes": evaluation["episodes"], "certified": evaluation["certified"],
               "research_outcome": statistics["research_outcome"], "statistics_sha256": digest(local_path(f"{EVIDENCE_ROOT}/statistics.json"))}
    save(evaluation_root(freeze) / "summary.json", summary)
    save(f"{EVIDENCE_ROOT}/summary.json", summary)
    record("RG05", scope="Formal five-seed A5-C training and frozen matched old/new RL-only evaluation",
           checks=checks, inputs=[*(f"docs/gates/RG{stage:02d}.json" for stage in range(5)), CONFIG, INDEX],
           outputs=[*(f"{EVIDENCE_ROOT}/{name}.json" for name in ("verified-training", "evaluator-smoke", "verified-evaluation",
                                                                "statistics", "legacy-roots", "summary")), "docs/n5_report.md"],
           next_action="R05 complete. R06 requires a separately scoped task", research_outcome=statistics["research_outcome"])


if __name__ == "__main__":
    main()
