"""Build the R03 immutable pilot shard from the verified R02 train-only ledgers."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from audit_inputs import save
from train_coverage import proof_rows
from rl_stage2.adapters.legacy import BANKS, OBSERVATION_SCHEMA, digest, load_bank, local_path, read_json
from rl_stage2.data.offline import STRATA, row_seed, select_masks
from rl_stage2.env.cache import AssessmentCache
from rl_stage2.env.rollout import TimedPlanning
from rl_stage2.learning.batches import COLUMNS

SEED = 20261130
PILOT = "artifacts/offline/A5-C/train-pilot-r03"
EVIDENCE = "artifacts/verification/RG03/offline.json"
_BANK = _PLANNING = None


def setup():
    global _BANK, _PLANNING
    torch.set_num_threads(1)
    _BANK = load_bank("train")
    _PLANNING = TimedPlanning(AssessmentCache("train"))


def build_one(index, history):
    task = _BANK.tasks[index]
    return select_masks(task, history, 32, _PLANNING, seed=row_seed(SEED, task.task_id), max_paths=96)


def train_traces(coverage):
    traces = defaultdict(list)
    last_files = {}
    for row in coverage["new_trials"]:
        path = local_path(f"artifacts/runs/n5/A5-C/r02-{row['variant']}-{row['seed']}")
        last = path / "last.pt"
        if digest(last) != row["last_sha256"]:
            raise ValueError("R02 source checkpoint hash changed")
        last_files[path.name] = row["last_sha256"]
        state = torch.load(last, map_location="cpu", weights_only=True)
        if not state["finished"] or state["scope"]["banks"]["train"] != BANKS["train"]:
            raise ValueError("R02 source trial is incomplete or from another bank")
        for file, length in state["ledger_sizes"].items():
            if Path(file).name != file:
                raise ValueError("Training ledger escaped the run")
            for episode in proof_rows(path / file, length):
                if episode["status"] != "certified":
                    raise ValueError("R03 requires a certified committed trace")
                traces[episode["task"]].append(episode["queries"])
    return traces, last_files


def family_order(bank):
    rng = np.random.default_rng(SEED)
    grouped = defaultdict(lambda: defaultdict(list))
    for index, task in enumerate(bank.tasks):
        grouped[task.family][task.profile_id].append(index)
    result = {}
    for family, group in sorted(grouped.items()):
        profile_ids = list(group)
        rng.shuffle(profile_ids)
        slices = [rng.permutation(group[key]).tolist() for key in profile_ids]
        result[family] = [bucket[position] for position in range(max(map(len, slices)))
                          for bucket in slices if position < len(bucket)]
    return result


def publish(items, diagnostics, last_files, seconds):
    root = local_path(PILOT)
    root.mkdir(parents=True, exist_ok=True)
    columns = {column: np.stack([project(item.row) for item in items]) for column, project in COLUMNS.items()}
    temporary = root / f".transitions-{uuid4().hex}.tmp"
    array = root / "transitions.npz"
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **columns)
        temporary.replace(array)
    finally:
        temporary.unlink(missing_ok=True)
    payload = b"".join((json.dumps(item.audit, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii") for item in items)
    ledger = root / "audit.jsonl"
    pending = root / f".audit-{uuid4().hex}.tmp"
    try:
        pending.write_bytes(payload)
        pending.replace(ledger)
    finally:
        pending.unlink(missing_ok=True)
    depths = Counter(row.audit["stratum"] for row in items)
    status_visits = Counter(row.audit["child_status"] for row in items)
    manifest = {"schema_version": 1, "bank": BANKS["train"], "split": "train", "protocol": "A5-C",
                "feature_schema": OBSERVATION_SCHEMA, "seed": SEED, "masks_per_task": 32,
                "task_count": len({row.audit["task"] for row in items}), "transitions": len(items),
                "strata": dict(depths), "child_statuses": dict(status_visits),
                "parent_statuses": dict(Counter(row.audit["parent_status"] for row in items)),
                "math_failures": 0, "unique_public_state_actions": len({(row.audit["parent_key"], row.audit["action"]) for row in items}),
                "r02_checkpoints": last_files,
                "array": array.relative_to(local_path(".")).as_posix(), "array_sha256": digest(array),
                "audit": ledger.relative_to(local_path(".")).as_posix(), "audit_sha256": sha256(payload).hexdigest(),
                "seconds": seconds, "transitions_per_second": len(items) / seconds,
                "bytes": array.stat().st_size + ledger.stat().st_size, "diagnostics": diagnostics}
    manifest["offline_id"] = sha256(f"{manifest['array_sha256']}:{manifest['audit_sha256']}".encode("ascii")).hexdigest()
    save(root / "manifest.json", manifest)
    save(EVIDENCE, {"complete": True, **manifest})
    print(f"Offline shard {manifest['offline_id']}: {len(items)} transitions, {dict(depths)}, {seconds:.1f}s", flush=True)


def main():
    if read_json(local_path("docs/gates/RG02.json"))["status"] != "PASS":
        raise ValueError("R03 requires accepted R02 coverage evidence")
    target = local_path(EVIDENCE)
    if target.exists() and read_json(target)["complete"]:
        manifest = read_json(target)
        if any(digest(local_path(manifest[name])) != manifest[f"{name}_sha256"] for name in ("array", "audit")):
            raise ValueError("Published offline shard bytes changed")
        print("Offline pilot already complete", flush=True)
        return
    started = perf_counter()
    coverage = read_json(local_path("artifacts/verification/RG02/coverage.json"))
    bank = load_bank("train")
    traces, last_files = train_traces(coverage)
    orders = family_order(bank)
    workers = read_json(local_path("configs/performance/r02_resources.json"))["cpu_workers"]
    initial = AssessmentCache("train")
    initial.database.close()
    data, diagnostics = [], []
    accepted = Counter()
    per_family = 16
    selected = [(family, index) for family, candidates in orders.items() for index in candidates[:per_family]]
    seen = set()
    with ProcessPoolExecutor(max_workers=workers, initializer=setup, mp_context=get_context("spawn")) as pool:
        while selected:
            for offset in range(0, len(selected), workers):
                if perf_counter() - started >= 4 * 3600:
                    raise TimeoutError("R03 offline generation exhausted its 4 hour pilot budget")
                wave = selected[offset:offset + workers]
                futures = [(family, index, pool.submit(build_one, index, traces[bank.tasks[index].task_id]))
                           for family, index in wave]
                for family, index, future in futures:
                    records, audit = future.result()
                    seen.add(index)
                    diagnostics.append(audit)
                    if records:
                        data.extend(records)
                        accepted[family] += 1
                print(f"Offline pilot: {sum(accepted.values())}/64 tasks", flush=True)
            selected = []
            for family, candidates in orders.items():
                remaining = per_family - accepted[family]
                if remaining:
                    extra = [index for index in candidates if index not in seen][:remaining]
                    if len(extra) != remaining:
                        raise ValueError(f"Insufficient reachable training masks for {family}")
                    selected.extend((family, index) for index in extra)
    if len(data) != 64 * 32 or set(row.audit["stratum"] for row in data) != set(STRATA):
        raise ValueError("Offline pilot does not have the predeclared shape and strata")
    publish(data, diagnostics, last_files, perf_counter() - started)


if __name__ == "__main__":
    main()
