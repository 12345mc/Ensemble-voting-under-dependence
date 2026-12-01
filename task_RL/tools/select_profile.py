"""Validate the raw R01 benchmark set and export the measured selection."""

from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_inputs import save
from rl_stage2.adapters.legacy import local_path, read_json


def load(name):
    return read_json(local_path(f"artifacts/verification/RG01/{name}.json"))


def main():
    numeric, learner, pipeline, validation = map(load, ("correctness", "learner", "pipeline", "validation-timing"))
    actor = load("actor")
    if not (learner["complete"] and pipeline["complete"] and learner["shard_sha256"] == pipeline["shard_sha256"]
            and pipeline["episodes_in_shard"] >= 100):
        raise ValueError("The benchmark coverage is incomplete")
    if not all(numeric[key] for key in ("matrix_backward", "legal_actions", "terminal_bootstrap_zero",
                                         "cuda_restore_bitwise_next_update")):
        raise ValueError("One or more numerical checks failed")
    groups = defaultdict(list)
    for row in learner["timings"]:
        groups[row["path"], row["batch_size"]].append(row)
    expected = {(kind, 128) for kind in ("reference-cpu", "legacy-cuda")}
    expected.update((kind, batch) for kind in ("pinned-cuda", "resident-cuda") for batch in (128, 256, 512, 1024))
    if set(groups) != expected or any(len(rows) != 3 or any(row["updates"] < 500 for row in rows)
                                     for rows in groups.values()):
        raise ValueError("The fixed learner benchmark grid is incomplete")
    candidates = [{"path": path, "batch_size": size, "updates_per_second": median(r["updates_per_second"] for r in rows),
                   "samples_per_second": median(r["samples_per_second"] for r in rows),
                   "peak_vram_bytes": max(r["peak_vram_bytes"] for r in rows)}
                  for (path, size), rows in groups.items()]
    worker_rows = pipeline["worker_measurements"]
    if {(v["workers"], v["cache"]) for v in worker_rows} != {
        (workers, state) for workers in (1, 2, 4, 8) for state in ("cold", "warm")
    }:
        raise ValueError("Missing CPU worker/cache configurations")
    chosen_workers = min((w for w in worker_rows if w["cache"] == "cold"),
                         key=lambda row: row["spawn_plus_both_windows_seconds"])["workers"]
    equal = {m["path"]: m for m in pipeline["measurements"] if m["utd"] == 1}
    if len(equal) != 3 or len({(m["transitions"], m["updates"], m["batch_size"]) for m in equal.values()}) != 1:
        raise ValueError("The three pipeline paths do not match")
    base = next(r for r in candidates if (r["path"], r["batch_size"]) == ("legacy-cuda", 128))
    online = next(r for r in candidates if (r["path"], r["batch_size"]) == ("pinned-cuda", 128))
    offline = max((r for r in candidates if r["path"] == "resident-cuda"), key=lambda r: r["samples_per_second"])
    learner_gain = online["samples_per_second"] / base["samples_per_second"]
    pipeline_gain = 1 - equal["pinned-cuda"]["seconds"] / equal["legacy-cuda"]["seconds"]
    fastest_cuda = min(("legacy-cuda", "pinned-cuda"), key=lambda key: equal[key]["seconds"])
    if (actor["shard_sha256"] != pipeline["shard_sha256"] or not actor["legal_actions"]
            or {(row["device"], row["batch"]) for row in actor["hosts"]} !=
            {(device, batch) for device in ("cpu", "cuda") for batch in (1, 8)}):
        raise ValueError("CPU actor selection requires complete matched action timings")
    fastest_actor = min(actor["hosts"], key=lambda row: row["median_seconds_for_128"])
    summary = {"protocol_id": "RL2-20261130", "requested_stage": "R01", "profiled_windows": candidates,
               "workers": chosen_workers, "fastest_matched_pipeline": min(equal, key=lambda key: equal[key]["seconds"]),
               "online": {"device": "cuda", "replay_path": fastest_cuda, "batch": 128, "update_to_data": 1},
               "actor": {"device": fastest_actor["device"], "batch": fastest_actor["batch"]},
               "offline_candidate": offline, "learner_speedup_equal_batch": learner_gain,
               "pipeline_wall_improvement_equal_update_budget": pipeline_gain,
               "performance_goal": "MET" if learner_gain >= 1.5 and pipeline_gain >= 0.2 else "NOT_MET",
               "shard_sha256": pipeline["shard_sha256"],
               "validation_timing_scope": validation["scope"]}
    save("configs/performance/profile.json", summary)
    print(f"Selected {chosen_workers} CPU workers, 128-row {fastest_cuda} learner, and UTD=1")
    print(f"Equal-batch learner gain {learner_gain:.3f}x; equal-update replay pipeline improvement {pipeline_gain:+.2%}")


if __name__ == "__main__":
    main()
