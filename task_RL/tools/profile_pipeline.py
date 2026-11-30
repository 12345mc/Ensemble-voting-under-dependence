"""Measure bounded CPU producer to learner processing on identical verified experience."""

import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
from queue import Queue
from statistics import median
import sys
from threading import Thread
from time import perf_counter

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from audit_inputs import save
from profile_learner import checkpoint_weights, old_rows
from rl_stage2.adapters.legacy import local_path, read_json
from rl_stage2.learning.batches import BatchGather, ColumnReplay
from rl_stage2.learning.learner import Learner
from rl_query.learning.trainer import DoubleDQNTrainer, TrainingOptions


def checked_shard():
    path = local_path("artifacts/profiles/r01_transitions.npz")
    reference = read_json(local_path("artifacts/verification/RG01/rollout-1.json"))
    hashed = sha256(path.read_bytes()).hexdigest()
    if hashed != reference["shard_sha256"] or reference["episodes"] < 100:
        raise ValueError("End-to-end comparison requires the same verified 100+ episode shard")
    with np.load(path, allow_pickle=False) as data:
        shard = {key: value.copy() for key, value in data.items()}
    return reference, hashed, shard


def profile(shard, path, ratio, *, batch_size=128):
    device = "cpu" if path == "reference-cpu" else "cuda"
    legacy = path in {"reference-cpu", "legacy-cuda"}
    weights = checkpoint_weights()
    rng = np.random.default_rng(11)
    capacity = len(shard["actions"])
    if legacy:
        trainer = DoubleDQNTrainer(5, TrainingOptions(hidden=32, batch=batch_size, capacity=50000),
                                   seed=11, device=device, provenance={})
        trainer.online.load_state_dict(weights)
        trainer.target.load_state_dict(weights)
    else:
        replay = ColumnReplay(capacity)
        trainer = Learner(weights, device)
    queue = Queue(maxsize=2)
    pressure = []

    def publish():
        try:
            for offset in range(0, capacity, batch_size):
                chunk = {key: values[offset:offset + batch_size].copy() for key, values in shard.items()}
                payload = old_rows(chunk) if legacy else chunk
                start = perf_counter()
                queue.put(payload)
                pressure.append(perf_counter() - start)
        except Exception as error:
            queue.put(error)
        finally:
            queue.put(None)

    received = 0
    waits = []
    trained = 0
    gather = None
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    producer = Thread(target=publish, daemon=True)
    start = perf_counter()
    producer.start()
    while True:
        waiting = perf_counter()
        payload = queue.get()
        waits.append(perf_counter() - waiting)
        if payload is None:
            break
        if isinstance(payload, Exception):
            raise RuntimeError("Shard producer failed") from payload
        if legacy:
            for row in payload:
                trainer.replay.add(row)
            received += len(payload)
        else:
            replay.append(payload)
            received += len(payload["actions"])
            if gather is None:
                gather = BatchGather(replay, batch_size, device)
        budget = (received - batch_size + 1) * ratio
        while trained < budget:
            if legacy:
                trainer.update()
            else:
                trainer.update(gather.gather(rng.choice(len(replay), batch_size, replace=False)))
            trained += 1
    producer.join()
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    if received != capacity or trained != (capacity - batch_size + 1) * ratio:
        raise ValueError("Pipeline dropped samples or changed the update budget")
    return {"path": path, "utd": ratio, "batch_size": batch_size, "transitions": received,
            "updates": trained, "seconds": seconds, "accepted_transitions_per_second": received / seconds,
            "updates_per_second": trained / seconds, "samples_per_second": trained * batch_size / seconds,
            "queue_capacity": queue.maxsize, "queue_wait_seconds": sum(waits), "queue_wait_fraction": sum(waits) / seconds,
            "backpressure_seconds": sum(pressure),
            "peak_vram_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-rollout-profiles", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reference, hash_value, shard = checked_shard()
    matrix = (("reference-cpu", 1), ("legacy-cuda", 1), ("pinned-cuda", 1), ("pinned-cuda", 2), ("pinned-cuda", 4))
    rows = []
    for path, ratio in matrix:
        result = profile(shard, path, ratio)
        rows.append(result)
        print(f"{path} UTD={ratio}: {result['seconds']:.3f} s; {result['updates']} updates", flush=True)
        save("artifacts/verification/RG01/pipeline.json", {"complete": False, "measurements": rows})
    output = {"complete": True, "episodes_in_shard": reference["episodes"], "shard_sha256": hash_value,
              "scope": "same certified streams, wall time from bounded CPU shard producer through learner",
              "measurements": rows}
    if args.include_rollout_profiles:
        pool_rows = [read_json(local_path(f"artifacts/verification/RG01/rollout-{workers}.json")) for workers in (1, 2, 4, 8)]
        for candidate in pool_rows:
            if candidate["traces"] != reference["traces"]:
                raise ValueError("Producer traces changed across settings")
        output["worker_measurements"] = []
        for candidate in pool_rows:
            for pos, cache in enumerate(("cold", "warm")):
                measurements = [p[pos] for p in candidate["timings"]]
                assess = sorted(t for row in measurements for t in row["assessment_seconds"])
                wall = max(row["seconds"] for row in measurements)
                output["worker_measurements"].append({
                    "workers": candidate["workers"], "cache": cache, "rollout_window_seconds": wall,
                    "spawn_plus_both_windows_seconds": candidate["process_wall_seconds"],
                    "episodes_per_second": candidate["episodes"] / wall,
                    "accepted_transitions_per_second": candidate["transitions"] / wall,
                    "certification_p50_seconds": median(assess),
                    "certification_p95_seconds": assess[round(0.95 * (len(assess) - 1))],
                    "cache_hit_fraction": sum(row["cache_hits"] for row in measurements) / len(assess),
                })
    save("artifacts/verification/RG01/pipeline.json", output)
    with local_path("artifacts/verification/RG01/pipeline.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
