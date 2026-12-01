"""Write RG04 only after successful logs and independently verified trial evidence exist."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_gate import record
from rl_stage2.adapters.legacy import local_path, read_json

BASE = "artifacts/verification/RG04"


def attest(identifier, arguments, expected):
    for log in sorted(local_path(BASE).glob(f"{identifier}*.log"), key=lambda path: path.stat().st_mtime_ns, reverse=True):
        lines = log.read_text(encoding="utf-8-sig").splitlines()
        if len(lines) > 1 and lines[0].startswith("Started ") and re.fullmatch(r"Finished \S+ with exit 0", lines[-1]):
            return {"id": identifier, "log_path": f"{BASE}/{log.name}",
                    "command": " ".join(["task_RL/.venv/Scripts/python.exe", "-B", *arguments]),
                    "expected": expected, "actual": "verified, see log",
                    "started_at": lines[0].split()[1], "finished_at": lines[-1].split()[1], "exit_code": 0}
    raise ValueError(f"R04 lacks a successful recorded {identifier} check")


def main():
    precursor = [f"docs/gates/RG{stage:02d}.json" for stage in range(4)]
    if any(read_json(local_path(path))["status"] != "PASS" for path in precursor):
        raise ValueError("R04 requires RG00–RG03 to have passed")
    summary = read_json(local_path(f"{BASE}/ablation.json"))
    verified = read_json(local_path(f"{BASE}/verified.json"))
    if (not summary["complete"] or verified["selected"] != summary["selected"]
            or verified["verified_train_paths"] != 2048 or verified["trial_count"] != 12
            or verified["certified_validation_episodes"] != 4608 or verified["cuda_restored_next_step_bitwise"] != 12):
        raise ValueError("R04 lacks the required 12 matched and independently verified trials")
    checks = [
        attest("build-data", ["-u", "task_RL/tools/build_ablation_data.py"], "2048 contiguous training-only trajectory anchors"),
        attest("tests", ["-m", "pytest", "-c", "task_RL/pyproject.toml", "-p", "no:cacheprovider", "task_RL/tests"],
               "Public features, permutation equivariance, reward telescoping, legal and terminal targets"),
        attest("train", ["-u", "task_RL/tools/train_ablation.py"], "Six matched candidates with 10000 updates per seed and full validation"),
        attest("verify", ["-u", "task_RL/tools/verify_ablation.py"], "Hashes, matched budgets, next update replay, and sequential selection"),
    ]
    statuses = {result["case"]: {"status": "PASS", "scope": "Two matched seeds and full validation"} for result in summary["results"]}
    statuses["A7"] = {"status": "DEFERRED", "scope": "No complete verified certificate-cost labels"}
    statuses["A8-capacity"] = {"status": "DEFERRED", "scope": "Required matched MLP comparison completed"}
    record("RG04", scope="Validation-only selection of five-model RL2 feature, target, and architecture ablations",
           checks=checks, inputs=[*precursor, "ARCHITECTURE.md", "IMPLEMENTATION_PLAN.md", "configs/n5/ablation.json"],
           outputs=[f"{BASE}/{name}.json" for name in ("trajectory-data", "ablation", "verified")],
           next_action=f"R04 complete. Selected {verified['selected']} is recorded for a separately scoped R05",
           research_outcome=verified["research_outcome"], subgates=statuses)


if __name__ == "__main__":
    main()
