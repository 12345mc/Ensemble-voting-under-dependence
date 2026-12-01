"""Run and verify the four matched R02 trials, one CUDA learner at a time."""

from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_inputs import save
from record_gate import record
from rl_stage2.adapters.legacy import REPO, digest, local_path, read_json

BASE = "artifacts/verification/RG02"


def utc():
    return datetime.now(timezone.utc).isoformat()


def run(identifier, args, expected):
    folder = local_path(BASE)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{identifier}.log"
    number = 1
    while path.exists():
        number += 1
        path = folder / f"{identifier}-{number}.log"
    started = utc()
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"Started {started}\n")
        stream.flush()
        child = subprocess.Popen([sys.executable, "-B", "-u", *args], cwd=REPO, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in child.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
        exit_code = child.wait()
        finished = utc()
        stream.write(f"Finished {finished} with exit {exit_code}\n")
    return {"id": identifier, "command": " ".join(["task_RL/.venv/Scripts/python.exe", "-B", "-u", *args]),
            "expected": expected, "actual": "verified, see log" if exit_code == 0 else "failed, see log",
            "exit_code": exit_code, "log_path": f"{BASE}/{path.name}", "started_at": started, "finished_at": finished}


def old_check():
    summary = read_json(local_path(f"{BASE}/legacy-replay.json"))
    log = f"{BASE}/legacy-replay.log"
    lines = local_path(log).read_text(encoding="utf-8-sig").splitlines()
    if not summary["complete"] or not lines[-1].endswith("with exit 0"):
        raise ValueError("Five original checkpoints need complete matched validation")
    return {"id": "original-replay", "command": "task_RL/.venv/Scripts/python.exe -B -u task_RL/tools/replay_old_n5.py",
            "expected": "Five original inference weights reproduce 384 costs each in the old protocol",
            "actual": "1920 certified held-out episodes; weighted mean matched every original result",
            "exit_code": 0, "log_path": log, "started_at": lines[0].split()[1], "finished_at": lines[-1].split()[1]}


def resource_check():
    summary = read_json(local_path(f"{BASE}/resources.json"))
    path = f"{BASE}/resources.log"
    lines = local_path(path).read_text(encoding="utf-8-sig").splitlines()
    if not summary["complete"] or not lines[-1].endswith("with exit 0"):
        raise ValueError("Resource profile has not completed")
    return {"id": "resource-scale", "command": "task_RL/.venv/Scripts/python.exe -B -u task_RL/tools/profile_r02_resources.py",
            "expected": "Same 128 mixed training trajectories under each probed CPU count",
            "actual": f"Selected {summary['selected']['requested_workers']} measured CPU workers",
            "exit_code": 0, "log_path": path, "started_at": lines[0].split()[1], "finished_at": lines[-1].split()[1]}


def main():
    gate_path = "docs/gates/RG01.json"
    previous = read_json(local_path(gate_path))
    if previous["status"] != "PASS":
        raise ValueError("Complete and commit R01 before covered training")
    config = read_json(local_path("configs/n5/coverage.json"))
    inputs = [gate_path, "ARCHITECTURE.md", "configs/n5/coverage.json", "configs/n5/frozen_resources.json",
              "configs/performance/profile.json", "configs/performance/r02_resources.json"]
    checks = [old_check(), resource_check()]
    save("docs/gates/RG02.json", {"gate_id": "RG02", "protocol_id": "RL2-20261130", "status": "RUNNING",
                                 "dependencies": ["RG01"], "scope": "Covered train bank and matched RL comparison",
                                 "input_hashes": {path: digest(local_path(path)) for path in inputs},
                                 "checks": checks, "attempts": [{"started_utc": utc()}], "outputs": {},
                                 "blockers": [], "next_action": "Complete the four fixed-budget trials"})
    stages = [(f"{variant}-{seed}", ["task_RL/tools/train_coverage.py", "--variant", variant, "--seed", str(seed)],
               "Bounded 30k CUDA trial; three full validation points")
              for variant in config["variants"] for seed in config["seeds"]]
    stages.extend((("tests", ["-m", "pytest", "-c", "task_RL/pyproject.toml", "-p", "no:cacheprovider", "task_RL/tests"],
                    "Scheduler, public replay, certificate isolation, and batching tests"),
                   ("verify", ["task_RL/tools/verify_coverage.py"],
                    "Full coverage, matched budgets, model hashes, and exact paired validation")))
    for identifier, args, expected in stages:
        row = run(identifier, args, expected)
        checks.append(row)
        if row["exit_code"]:
            record("RG02", scope="Covered train bank and matched RL comparison", checks=checks, inputs=inputs,
                   outputs=[f"{BASE}/legacy-replay.json", f"{BASE}/resources.json"],
                   next_action=f"Diagnose failed {identifier} step")
            raise SystemExit(row["exit_code"])
    from fractions import Fraction

    result = read_json(local_path(f"{BASE}/coverage.json"))
    deltas = [Fraction(row["coverage_minus_replacement"]) for row in result["matched_comparisons"] if row["budget"] == 30000]
    record("RG02", scope="Covered train bank and matched RL comparison", checks=checks, inputs=inputs,
           outputs=[f"{BASE}/legacy-replay.json", f"{BASE}/resources.json", f"{BASE}/coverage.json"],
           next_action="R03 training-only offline experience and matched hybrid replay",
           research_outcome="IMPROVED" if sum(deltas) < 0 else "NO_IMPROVEMENT")


if __name__ == "__main__":
    main()
