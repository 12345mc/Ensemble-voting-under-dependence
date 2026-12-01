"""Recheck all offline array contracts and independently replay 200 CPU examples."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from audit_inputs import save
from rl_stage2.adapters.legacy import BANKS, OBSERVATION_SCHEMA, digest, load_bank, local_path, read_json
from rl_stage2.data.offline import STRATA, parent_mask, replay, stratum
from rl_stage2.env.cache import AssessmentCache
from rl_stage2.env.rollout import TimedPlanning
from rl_stage2.learning.batches import COLUMNS, ColumnReplay

_TASKS = _PLANNING = None


def init():
    global _TASKS, _PLANNING
    torch.set_num_threads(1)
    _TASKS = {task.task_id: task for task in load_bank("train").tasks}
    # A separate process solves each prefix again from public state.
    _PLANNING = TimedPlanning()


def verify_block(rows):
    completed = []
    for key, recorded, arrays in rows:
        actions = [tuple(item) for item in recorded["prefix"]] + [(recorded["action"], recorded["answer"])]
        built, terminal = replay(_TASKS[recorded["task"]], actions, _PLANNING)
        if len(built) != len(actions) or terminal != recorded["terminated"]:
            raise ValueError("Offline state was not reached by the claimed real prefix")
        actual = built[-1]
        for field in ("parent_key", "child_key", "parent_status", "child_status", "parent_mask",
                      "action", "reward", "terminated", "stratum"):
            if actual.audit[field] != recorded[field]:
                raise ValueError(f"Replay changed {field}")
        for name, project in COLUMNS.items():
            np.testing.assert_array_equal(project(actual.row), arrays[name])
        completed.append(key)
    return completed


def read_arrays(manifest):
    if (manifest["split"], manifest["bank"], manifest["protocol"], manifest["feature_schema"]) != (
            "train", BANKS["train"], "A5-C", OBSERVATION_SCHEMA):
        raise ValueError("Only the approved frozen train-only offline shard may be consumed")
    path = local_path(manifest["array"])
    if not path.is_relative_to(local_path("artifacts/offline")) or digest(path) != manifest["array_sha256"]:
        raise ValueError("Offline tensor identity is invalid")
    with np.load(path, allow_pickle=False) as data:
        return {key: value.copy() for key, value in data.items()}


def main():
    manifest = read_json(local_path("artifacts/verification/RG03/offline.json"))
    audit_path = local_path(manifest["audit"])
    if digest(audit_path) != manifest["audit_sha256"]:
        raise ValueError("Offline audit ledger changed")
    rows = [json.loads(line) for line in audit_path.read_bytes().splitlines()]
    arrays = read_arrays(manifest)
    replay_buffer = ColumnReplay(len(rows))
    replay_buffer.append(arrays)
    if len(replay_buffer) != len(rows) or len(rows) != 2048:
        raise ValueError("Offline array lengths disagree with the 64x32 pilot shape")
    bank = load_bank("train")
    tasks = {task.task_id: task for task in bank.tasks}
    cache = AssessmentCache("train")
    proofs = {value for value, in cache.database.execute("SELECT proof FROM assessment")}
    cache.database.close()
    seen = set()
    for index, row in enumerate(rows):
        task = tasks[row["task"]]
        parent = [tuple(item) for item in row["prefix"]]
        joint = parent + [(row["action"], row["answer"])]
        if (row["bank"] != BANKS["train"] or row["reward"] != -1 or row["schema_version"] != 1
                or row["protocol"] != "A5-C" or row["schema"] != OBSERVATION_SCHEMA
                or any(not 0 <= action < 10 or Fraction(q) != task.full_moments()[action] for action, q in joint)
                or len({edge for edge, _ in joint}) != len(joint)
                or row["parent_status"] == "PASS" or row["terminated"] != (row["child_status"] == "PASS")
                or row["parent_mask"] != parent_mask(parent) or row["stratum"] != stratum(len(parent), row["terminated"])
                or row["parent_ref"] not in proofs or row["child_ref"] not in proofs
                or row["action"] != arrays["actions"][index] or row["terminated"] != arrays["terminal"][index]):
            raise ValueError(f"Offline array/audit agreement failed at row {index}")
        key = row["task"], row["parent_mask"]
        if key in seen:
            raise ValueError("Duplicate task/mask in offline pilot")
        seen.add(key)
    if set(Counter(row["task"] for row in rows).values()) != {32}:
        raise ValueError("Every offline task must contribute exactly 32 distinct reachable masks")
    rng = np.random.default_rng(20261201)
    selected = []
    for name in STRATA:
        pool = [i for i, row in enumerate(rows) if row["stratum"] == name]
        selected.extend(map(int, rng.choice(pool, 50, replace=False)))
    jobs = [(i, rows[i], {name: array[i] for name, array in arrays.items()}) for i in selected]
    workers = read_json(local_path("configs/performance/r02_resources.json"))["cpu_workers"]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=init, mp_context=get_context("spawn")) as pool:
        blocks = [jobs[offset:offset + 13] for offset in range(0, len(jobs), 13)]
        verified = [i for block in pool.map(verify_block, blocks) for i in block]
    if verified != selected:
        raise ValueError("Independent replay lost or reordered selected rows")
    summary = {"schema_version": 1, "bank": BANKS["train"], "offline_id": manifest["offline_id"],
               "validated_contract_rows": len(rows), "independent_replays": len(verified), "errors": 0,
               "replayed_tasks": len({rows[i]["task"] for i in verified}),
               "replayed_actions": len({rows[i]["action"] for i in verified}),
               "replayed_strata": dict(Counter(rows[i]["stratum"] for i in verified)),
               "row_indices": verified, "seconds": perf_counter() - started}
    save("artifacts/verification/RG03/replayed.json", summary)
    print(f"Verified {len(rows)} array contracts and independently replayed {len(verified)} rows", flush=True)


if __name__ == "__main__":
    main()
