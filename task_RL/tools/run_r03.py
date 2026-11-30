"""Resume incomplete hybrid runs or collect the R03 gate from existing evidence."""

import argparse
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_gate import record
from rl_stage2.adapters.legacy import REPO, local_path, read_json

BASE = "artifacts/verification/RG03"
CANDIDATES = (("stratified", 11), ("stratified", 22), ("uniform", 11), ("uniform", 22))
SCOPE = "Reachable training-only offline experience and matched CUDA replay trials"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def previous_log(name, args, expected):
    candidates = sorted(local_path(BASE).glob(f"{name}*.log"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in candidates:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        if len(lines) > 1 and lines[0].startswith("Started ") and re.fullmatch(r"Finished \S+ with exit 0", lines[-1]):
            return {"id": name, "log_path": f"{BASE}/{path.name}", "expected": expected, "actual": "verified, see log",
                    "command": " ".join(["task_RL/.venv/Scripts/python.exe", "-B", "-u", *args]),
                    "started_at": lines[0].split()[1], "finished_at": lines[-1].split()[1], "exit_code": 0}
    return None


def execute(name, args, expected):
    time = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = local_path(f"{BASE}/{name}-{time}.log")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(f"Started {stamp()}\n")
        stream.flush()
        child = subprocess.Popen([sys.executable, "-B", "-u", *args], cwd=REPO,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in child.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
        code = child.wait()
        stream.write(f"Finished {stamp()} with exit {code}\n")
    if code:
        raise RuntimeError(f"R03 {name} failed with exit {code}, see {path.name}")
    result = previous_log(name, args, expected)
    if result is None or result["log_path"] != f"{BASE}/{path.name}":
        raise ValueError(f"Cannot attest R03 check {name}")
    return result


def completed_trial(strategy, seed):
    base = local_path(f"artifacts/runs/n5/A5-C/r03-{strategy}-{seed}")
    status = base / "status.json"
    return status.is_file() and bool(read_json(status)["status"] == "completed" and (base / "last.pt").is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Run incomplete trials only when no other driver is serving them.")
    args = parser.parse_args()
    if read_json(local_path("docs/gates/RG02.json"))["status"] != "PASS":
        raise ValueError("R03 requires RG02=PASS")
    checks = [
        previous_log("build-offline", ["task_RL/tools/build_offline.py"], "64 train tasks and 32 reachable masks each"),
        previous_log("verify-offline", ["task_RL/tools/verify_offline.py"], "All 2048 rows and 200 independent certificate replays"),
    ]
    if any(row is None for row in checks):
        raise ValueError("Offline generation and independent replay need successful run logs")
    for strategy, seed in CANDIDATES:
        name = f"{strategy}-{seed}"
        command = ["task_RL/tools/train_hybrid.py", "--strategy", strategy, "--seed", str(seed)]
        expected = "10000 offline updates and matched fine-tuning to 29004 updates; 384 validations per point"
        check = previous_log(name, command, expected)
        if not completed_trial(strategy, seed) or check is None:
            if not args.resume:
                raise ValueError(f"The running R03 batch has not yet published {name}")
            check = execute(name, command, expected)
        checks.append(check)
    checks.extend((
        execute("tests", ["-m", "pytest", "-c", "task_RL/pyproject.toml", "-p", "no:cacheprovider", "task_RL/tests"],
                "Train-only split, terminal, valid mask, deterministic sampling and depth allocation"),
        execute("verify-hybrid", ["task_RL/tools/verify_hybrid.py"],
                "CUDA checkpoints, complete replay counts, and matched validation evidence"),
    ))
    result = read_json(local_path(f"{BASE}/hybrid.json"))
    costs = {key: Fraction(cost) for key, cost in result["validation_means"].items()}
    improved = min(costs["uniform"], costs["stratified"]) < costs["r02-coverage"]
    record("RG03", scope=SCOPE, checks=checks, inputs=["docs/gates/RG02.json", "ARCHITECTURE.md", "configs/n5/hybrid.json",
            "configs/performance/r02_resources.json"],
           outputs=[f"{BASE}/{name}.json" for name in ("offline", "replayed", "hybrid")],
           next_action=f"R04 staged ablations starting from {result['selected']}",
           research_outcome="IMPROVED" if improved else "NO_IMPROVEMENT",
           subgates={
               "A5-C": {"status": "PASS", "scope": "Certified train-only offline pilot and four matched CUDA trials"},
               "A5-E": {"status": "BLOCKED", "scope": "No complete verifiable supporting-face catalogue is available"},
               "cost_labels": {"status": "DEFERRED", "scope": "The verified pilot table covers only selected masks"},
           })


if __name__ == "__main__":
    main()
