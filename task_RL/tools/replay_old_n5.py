"""R02 exact replay of the five original policies on all frozen validation tasks."""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_inputs import save
from rl_stage2.adapters.legacy import EPSILON, digest, load_bank, load_old_policy, local_path, read_json
from rl_stage2.env.rollout import TimedPlanning
from rl_query.experiments.runner import EpisodeRunner
from rl_query.solver.certification import verify_certificate

_BANK = _POLICIES = _PLANNING = None
MANIFEST = "artifacts/imports/manifest.json"
OUTPUT = "artifacts/verification/RG02/legacy-replay.json"


def prepare():
    global _BANK, _POLICIES, _PLANNING
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _BANK = load_bank("validation")
    _POLICIES = [(row["seed"], load_old_policy(row["path"], row["sha256"], seed=row["seed"])[0])
                 for row in read_json(local_path(MANIFEST))["checkpoints"]]
    _PLANNING = TimedPlanning()


def run_block(start, stop):
    runner = EpisodeRunner(_PLANNING, mode="conservative")
    rows = []
    for index in range(start, stop):
        task = _BANK.tasks[index]
        for seed, policy in _POLICIES:
            result = runner.run(task, policy, seed=9181)
            final = result.final
            if (result.status != "certified" or final is None
                    or not verify_certificate(final.state, final.robust, EPSILON, final.certification)):
                raise ArithmeticError(f"Original model {seed} failed the stopping contract on {task.task_id}")
            rows.append({"index": index, "id": task.task_id, "seed": seed, "cost": result.cost,
                         "unresolved": result.unresolved_count, "seconds": result.seconds})
    return start, rows


def main():
    gate = read_json(local_path("docs/gates/RG01.json"))
    if gate["status"] != "PASS":
        raise ValueError("RG02 requires RG01=PASS")
    import torch

    profile = read_json(local_path("configs/performance/profile.json"))
    validation = load_bank("validation")
    scope = {"validation": validation.dataset_id, "python": platform.python_version(), "torch": str(torch.__version__),
             "policy_manifest_sha256": digest(local_path(MANIFEST)), "code_sha256": digest(Path(__file__))}
    target = local_path(OUTPUT)
    outcome = read_json(target) if target.is_file() else {"scope": scope, "complete": False, "blocks": {}}
    if outcome["scope"] != scope:
        raise ValueError("The prior replay belongs to a different run scope")
    if outcome["complete"]:
        print("Original validation replay already complete", flush=True)
        return
    started = perf_counter()
    next_blocks = [(start, min(start + 12, len(validation.tasks))) for start in range(0, len(validation.tasks), 12)
                   if str(start) not in outcome["blocks"]]
    with ProcessPoolExecutor(max_workers=profile["workers"], mp_context=get_context("spawn"), initializer=prepare) as pool:
        for offset in range(0, len(next_blocks), profile["workers"]):
            futures = [pool.submit(run_block, start, end) for start, end in next_blocks[offset:offset + profile["workers"]]]
            for future in futures:
                start, rows = future.result()
                outcome["blocks"][str(start)] = rows
                save(target, outcome)
                print(f"Old policies: {sum(len(r) for r in outcome['blocks'].values())}/1920 certified", flush=True)
    expected_costs = {r["seed"]: Fraction(r["validation_cost"]) for r in read_json(local_path(MANIFEST))["checkpoints"]}
    all_rows = [r for rows in outcome["blocks"].values() for r in rows]
    for seed, expected in expected_costs.items():
        rows = sorted((r for r in all_rows if r["seed"] == seed), key=lambda r: r["index"])
        if [r["id"] for r in rows] != [task.task_id for task in validation.tasks]:
            raise ValueError(f"Validation coverage mismatch for seed {seed}")
        measured = sum(row["cost"] * weight for row, weight in zip(rows, validation.probabilities, strict=True))
        if measured != expected:
            raise ArithmeticError(f"Seed {seed} replay cost {measured} differs from old evidence {expected}")
    outcome.update(complete=True, means={str(seed): str(value) for seed, value in expected_costs.items()},
                   certified=len(all_rows), last_attempt_seconds=perf_counter() - started)
    save(target, outcome)
    print(outcome["means"], flush=True)


if __name__ == "__main__":
    main()
