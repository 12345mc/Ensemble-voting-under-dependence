"""Complete the learner benchmark and record RG01 from the measured artifacts."""

from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_gate import record
from rl_stage2.adapters.legacy import REPO, digest, local_path, read_json


def utc():
    return datetime.now(timezone.utc).isoformat()


def run(identifier, args, expected):
    relative = f"artifacts/verification/RG01/{identifier}.log"
    executable = "task_RL/.venv/Scripts/python.exe"
    path = local_path(relative)
    started = utc()
    index = 1
    while path.exists():
        index += 1
        relative = f"artifacts/verification/RG01/{identifier}-{index}.log"
        path = local_path(relative)
    with path.open("w", encoding="utf-8", newline="\n") as log:
        log.write(f"Started {started}\n")
        log.flush()
        worker = subprocess.Popen([sys.executable, "-B", "-u", *args], cwd=REPO, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for entry in worker.stdout:
            print(entry, end="", flush=True)
            log.write(entry)
            log.flush()
        code = worker.wait()
        finished = utc()
        log.write(f"Finished {finished} with exit {code}\n")
    row = {"id": identifier, "command": " ".join([executable, "-B", "-u", *args]),
           "expected": expected, "actual": "completed, see raw log" if code == 0 else "failed, see raw log",
           "exit_code": code, "log_path": relative, "started_at": started, "finished_at": finished}
    return row


def main():
    base = "artifacts/verification/RG01"
    expected = "128 identical certified episodes with each worker count, cold and warm"
    for workers in (1, 2, 4, 8):
        if read_json(local_path(f"{base}/rollout-{workers}.json"))["episodes"] != 128:
            raise ValueError("Common rollout work has not completed")
    lines = local_path(f"{base}/rollout.log").read_text(encoding="utf-8-sig").splitlines()
    initial_exit = int(lines[-1].rsplit("with exit ", 1)[1])
    initial_logs = []
    source = ["128 certified episodes and identical trajectories in all four settings"]
    finished = lines[-1].split()[1]
    log_name = f"{base}/rollout.log"
    command = "task_RL/.venv/Scripts/python.exe -B -u task_RL/tools/profile_rollout.py"
    started = lines[0].split()[1]
    if initial_exit:
        retry = f"{base}/rollout-8-retry.log"
        fixed = local_path(retry).read_text(encoding="utf-8-sig").splitlines()
        first = read_json(local_path(f"{base}/rollout-1.json"))
        eight = read_json(local_path(f"{base}/rollout-8.json"))
        if (not fixed[-1].endswith("with exit 0") or eight["replay_reference"] != first["shard_sha256"]
                or "CPU worker count changed the recorded behavior trajectory" not in "\n".join(lines)):
            raise ValueError("The shared rollout did not recover the failed trajectory comparison")
        for workers in (1, 2, 4):
            if not any(line.startswith(f"{workers} workers: 128 certified episodes") for line in lines):
                raise ValueError("Expected completed pass is absent from the original worker log")
        initial_logs.append({"log_path": log_name, "sha256": digest(local_path(log_name)), "exit_code": initial_exit,
                             "started_at": started, "finished_at": finished})
        source.append("1/2/4 cold-warm windows retained from first attempt; 8 recovered with guarded trace replay")
        log_name = retry
        command += " --workers 8 --replay-reference"
        started, finished = fixed[0].split()[1], fixed[-1].split()[1]
    else:
        command += " --workers 1 2 4 8"
    checks = [{"id": "rollout", "command": command,
               "expected": expected, "actual": ". ".join(source),
               "exit_code": 0, "log_path": log_name, "started_at": started, "finished_at": finished,
               "previous_attempts": initial_logs}]
    commands = (
        ("learner", ["task_RL/tools/profile_learner.py"], "Real CUDA correctness and three 500-update windows per configuration"),
        ("pipeline", ["task_RL/tools/profile_pipeline.py", "--include-rollout-profiles"],
         "Identical sequence and update budget in the common pipeline and UTD sweep"),
        ("validation-timing", ["task_RL/tools/profile_rollout.py", "--validation-timing-only"],
         "Cold/warm certification timings on 16 validation tasks"),
        ("actor", ["task_RL/tools/profile_actor.py"], "CPU/CUDA masked actor timings on the same 128 public histories"),
        ("tests", ["-m", "pytest", "-c", "task_RL/pyproject.toml", "-p", "no:cacheprovider", "task_RL/tests"],
         "Public replay and batched numerical contract tests pass"),
        ("selection", ["task_RL/tools/select_profile.py"], "Measured workload selection from complete data"),
    )
    for identifier, args, expected in commands:
        result = run(identifier, args, expected)
        checks.append(result)
        if result["exit_code"]:
            record("RG01", scope="CPU/CUDA numerical checks and shared timing", checks=checks,
                   inputs=["docs/gates/RG00.json"], outputs=[], next_action=f"Diagnose failed {identifier} check")
            raise SystemExit(result["exit_code"])
    selection = read_json(local_path("configs/performance/profile.json"))
    outcome = "IMPROVED" if (selection["learner_speedup_equal_batch"] > 1
                             and selection["pipeline_wall_improvement_equal_update_budget"] > 0) else "INCONCLUSIVE"
    record("RG01", scope="Five-model GPU correctness and shared trajectory profiling", checks=checks,
           inputs=["docs/gates/RG00.json", "requirements.lock"],
           outputs=["configs/performance/profile.json", *(f"{base}/{name}" for name in
                    ("correctness.json", "learner.json", "pipeline.json", "pipeline.csv", "validation-timing.json",
                     "actor.json"))],
           next_action="R02 full training-bank coverage and legacy validation replay",
           research_outcome=outcome)


if __name__ == "__main__":
    main()
