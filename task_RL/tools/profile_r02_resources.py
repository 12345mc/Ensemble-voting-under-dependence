"""Compare CPU scale-up on a shared, mixed-family R02 training sample."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_inputs import save
from profile_rollout import rollout_block
from rl_stage2.adapters.legacy import digest, load_bank, local_path, read_json


def main():
    if read_json(local_path("docs/gates/RG01.json"))["status"] != "PASS":
        raise ValueError("Resource scale-up requires RG01=PASS")
    available = os.cpu_count() or 1
    options = tuple(n for n in (8, 12, 16) if n <= available - 2)
    if not options:
        raise ValueError("No higher-resource profile can be run on this host")
    bank = load_bank("train")
    indices = tuple(12 * group + group % 4 for group in range(128))
    cases = []
    reference = None
    for count in options:
        started = perf_counter()
        per_block = (len(indices) + count - 1) // count
        groups = [(offset, indices[offset:offset + per_block]) for offset in range(0, len(indices), per_block)]
        print(f"R02 {count} workers: {len(indices)} shared mixed-family tasks", flush=True)
        with ProcessPoolExecutor(max_workers=count, mp_context=get_context("spawn")) as pool:
            submitted = [pool.submit(rollout_block, ids, "train",
                                     None if reference is None else reference[offset:offset + len(ids)])
                         for offset, ids in groups]
            results = [future.result() for future in submitted]
        wall = perf_counter() - started
        episodes = [ep for batch, _ in results for ep in batch]
        observed = [ep.queries for ep in episodes]
        if reference is None:
            reference = observed
        elif observed != reference:
            raise ValueError("Scale-up changed the known query or certification trajectory")
        if {ep.family for ep in episodes} != {"F1", "F2", "F3", "F4"}:
            raise ValueError("Scale-up sample lost a task family")
        transitions = sum(len(trace) for trace in reference)
        stats = [profiles for _, profiles in results]
        cold = max(pair[0]["seconds"] for pair in stats)
        near_ties = [gap for pair in stats for timing in pair for gap in timing["reference_near_tie_differences"]]
        cases.append({"requested_workers": count, "blocks_submitted": len(groups), "episodes": len(episodes),
                      "transitions": transitions, "wall_seconds": wall, "cold_seconds": cold,
                      "warm_seconds": max(pair[1]["seconds"] for pair in stats),
                      "cold_transitions_per_second": transitions / cold, "near_ties": near_ties})
        save("artifacts/verification/RG02/resources.json", {"schema_version": 1, "complete": False, "trials": cases})
        print(f"{count} workers: {wall:.2f}s for cold+warm, {transitions/cold:.2f} cold transitions/s", flush=True)
    winner = min(cases, key=lambda item: item["wall_seconds"])
    evidence = "artifacts/verification/RG02/resources.json"
    save(evidence, {"schema_version": 1, "complete": True, "bank": bank.dataset_id,
                    "sample_indices": indices, "trials": cases, "selected": winner,
                    "finished_utc": datetime.now(timezone.utc).isoformat()})
    save("configs/performance/r02_resources.json",
         {"schema_version": 1, "protocol_id": "RL2-20261130", "scope": "R02 A0/A1 matched CPU scale-up",
          "cpu_workers": winner["requested_workers"], "public_actor_batch": 8, "gpu_batch": 128,
          "max_cpu_waves_in_flight": 1, "utd": 1,
          "profile_sha256": digest(local_path(evidence))})


if __name__ == "__main__":
    main()
