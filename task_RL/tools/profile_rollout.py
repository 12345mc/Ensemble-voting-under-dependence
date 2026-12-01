"""Measure a fixed old RL behavior on the same 128 training tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_inputs import save
from rl_stage2.adapters.legacy import load_bank, load_old_policy, local_path, read_json


def rollout_block(task_indices, split="train", reference=None):
    import torch

    from rl_stage2.env.rollout import TimedPlanning, collect

    torch.set_num_threads(1)
    task_bank = load_bank(split)
    tasks = [task_bank.tasks[index] for index in task_indices]
    checkpoint = read_json(local_path("artifacts/imports/manifest.json"))["checkpoints"][0]
    policy, _ = load_old_policy(checkpoint["path"], checkpoint["sha256"], seed=checkpoint["seed"])
    planning = TimedPlanning()
    episodes, profiles = None, []
    for temperature in ("cold", "warm"):
        start = perf_counter()
        before = len(planning.seconds)
        previous_hits = planning.hits
        differences = []
        result = collect(policy.network, tasks, planning, policy_version=0, stable_ties=True,
                         reference=reference, trace_comparison=differences)
        profile = {"cache": temperature, "seconds": perf_counter() - start,
                   "assessment_seconds": planning.seconds[before:], "cache_hits": planning.hits - previous_hits,
                   "reference_near_tie_differences": differences}
        profiles.append(profile)
        if episodes is not None and [x.queries for x in episodes] != [x.queries for x in result]:
            raise ArithmeticError("Cached rollout changed the behavior trace")
        episodes = result
    return episodes, profiles


def store_shard(episodes):
    import numpy as np

    path = local_path("artifacts/profiles/r01_transitions.npz")
    from rl_stage2.learning.batches import COLUMNS

    rows = [row for episode in episodes for row in episode.transitions]
    arrays = {column: np.stack([projection(row) for row in rows]) for column, projection in COLUMNS.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--validation-timing-only", action="store_true")
    parser.add_argument("--replay-reference", action="store_true")
    args = parser.parse_args()
    if args.validation_timing_only:
        sample = tuple(24 * group + group % 4 for group in range(16))
        episodes, timings = rollout_block(sample, "validation")
        save("artifacts/verification/RG01/validation-timing.json",
             {"scope": "16 evenly spaced validation tasks for timing only", "episodes": len(episodes),
              "timings": timings, "transitions": sum(len(x.queries) for x in episodes)})
        print(f"Validation timing on {len(episodes)} certified tasks", flush=True)
        return
    # Spread the sample over the frozen task order instead of taking one profile.
    sample = tuple(range(0, 1536, 12))
    reference_path = local_path("artifacts/verification/RG01/rollout-1.json")
    frozen = read_json(reference_path) if args.replay_reference else None
    expected_traces = ([(task, tuple(tuple(step) for step in history), version)
                        for task, history, version in frozen["traces"]] if frozen else None)
    for workers in args.workers:
        if workers not in {1, 2, 4, 8}:
            raise ValueError("R01 worker count must be 1, 2, 4 or 8")
        print(f"Profiling {workers} spawned CPU workers", flush=True)
        blocks = [sample[offset:offset + len(sample) // workers] for offset in range(0, len(sample), len(sample) // workers)]
        started = perf_counter()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            offset = 0
            futures = []
            for block in blocks:
                reference = ([row[1] for row in expected_traces[offset:offset + len(block)]] if frozen else None)
                futures.append(pool.submit(rollout_block, block, "train", reference))
                offset += len(block)
            waves = [future.result() for future in futures]
        process_wall = perf_counter() - started
        episodes = tuple(item for wave, _ in waves for item in wave)
        traces = [(ep.task, ep.queries, ep.policy_version) for ep in episodes]
        if expected_traces is not None and traces != expected_traces:
            raise ValueError("CPU worker count changed the recorded behavior trajectory")
        expected_traces = traces
        if len(episodes) != len(sample) or len({ep.task for ep in episodes}) != len(sample):
            raise ValueError("Invalid shared benchmark sample")
        evidence = {"workers": workers, "episodes": len(episodes), "transitions": sum(len(ep.queries) for ep in episodes),
                    "zero_cost": sum(not ep.queries for ep in episodes), "traces": traces,
                    "process_wall_seconds": process_wall, "timings": [timings for _, timings in waves]}
        if workers == 1 and not frozen:
            evidence["shard_sha256"] = store_shard(episodes)
        if frozen:
            evidence["replay_reference"] = frozen["shard_sha256"]
        save(f"artifacts/verification/RG01/rollout-{workers}.json", evidence)
        print(f"{workers} workers: {len(episodes)} certified episodes and {evidence['transitions']} transitions", flush=True)


if __name__ == "__main__":
    main()
