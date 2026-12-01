"""Extend the checked R03 training rows with public features and real contiguous successors."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
import json
from multiprocessing import get_context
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
from build_offline import train_traces
from rl_stage2.adapters.legacy import BANKS, EPSILON, digest, load_bank, local_path, read_json
from rl_stage2.core.features import encode_public
from rl_stage2.data.offline import row_seed
from rl_stage2.env.cache import AssessmentCache
from rl_stage2.env.rollout import TimedPlanning
from rl_stage2.learning.ablation import trajectory_return
from rl_query.env import PairQueryEnv
from rl_query.solver.certification import verify_certificate
from rl_query.tasks import QueryOracle

EVIDENCE = "artifacts/verification/RG04/trajectory-data.json"
OUTPUT = "artifacts/offline/A5-C/r04-trajectory-pilot"
_BANK = _PLANNING = None
FIELDS = {"node": "node", "edge": "edge", "global": "global_features", "triangle": "triangle", "mask": "action_mask"}


def setup():
    global _BANK, _PLANNING
    torch.set_num_threads(1)
    _BANK = {task.task_id: task for task in load_bank("train").tasks}
    _PLANNING = TimedPlanning(AssessmentCache("train"))


def replay_row(row, traces):
    task = _BANK[row["task"]]
    env = PairQueryEnv(QueryOracle(task), _PLANNING, epsilon=EPSILON, mode="conservative")
    env.reset()
    prefix = [tuple(item) for item in row["prefix"]]
    first = (row["action"], row["answer"])
    initial = encode_public(env.assessed).gap
    whole_gaps = [initial]
    for action, q in prefix:
        if env.terminated or env.truncated:
            raise ValueError("A recorded prefix extends beyond certified termination")
        _, reward, stopped, truncated, reply = env.step(action)
        if truncated or stopped or reward != -1 or str(reply["q"]) != q:
            raise ValueError("An offline prefix did not replay its exact train answer")
        whole_gaps.append(encode_public(env.assessed).gap)
    if env.state.key() != row["parent_key"] or env.terminated or env.truncated:
        raise ValueError("R03 anchor is not a reachable nonterminal train history")
    public = encode_public(env.assessed)
    gaps = [public.gap]
    chosen = next((trace[len(prefix) + 1:len(prefix) + 3] for trace in traces
                   if trace[:len(prefix) + 1] == prefix + [first]), None)
    rng = np.random.default_rng(row_seed(20261201, row["parent_key"]))
    consecutive = []
    state_refs = []
    features = []
    terminals = []
    for step in range(3):
        if env.terminated:
            break
        if step == 0:
            action, known = first
        elif chosen is not None and len(chosen) >= step:
            action, known = chosen[step - 1]
        else:
            action, known = int(rng.choice(np.flatnonzero(env.observation.action_mask))), None
        _, reward, terminal, truncated, reply = env.step(action)
        answer = str(reply["q"])
        if truncated or reward != -1 or (known is not None and known != answer):
            raise ArithmeticError("A recorded n-step continuation failed the real oracle contract")
        if step == 0 and (env.state.key() != row["child_key"] or terminal != row["terminated"]):
            raise ValueError("The one-step anchor changed from the verified offline split")
        new = encode_public(env.assessed)
        consecutive.append((action, answer))
        state_refs.append(_PLANNING.storage.references[env.state.key()])
        features.append(new)
        terminals.append(terminal)
        gaps.append(new.gap)
        whole_gaps.append(new.gap)
    if env.terminated:
        final = env.assessed
        if not verify_certificate(final.state, final.robust, EPSILON, final.certification):
            raise ArithmeticError("Reached certificate did not pass independent verification")
        potentials = [-5 * gap for gap in whole_gaps[:-1]] + [F(0)]
        total = sum((-1 + b - a for a, b in zip(potentials[:-1], potentials[1:], strict=True)), F(0))
        if total != -len(whole_gaps) + 1 + 5 * initial:
            raise ValueError("Complete certified trajectory failed telescoping")

    arrays = {}
    for name, state in (("cur", public), ("one", features[0]), ("three", features[-1])):
        for field, attribute in FIELDS.items():
            arrays[f"{name}_{field}"] = getattr(state, attribute)
    arrays.update(actions=np.int64(first[0]), one_terminal=np.bool_(terminals[0]),
                  three_terminal=np.bool_(terminals[-1]), one_unshaped=np.float32(-1),
                  three_unshaped=np.float32(-len(consecutive)),
                  one_shaped=np.float32(trajectory_return(gaps[:2], steps=1, terminal=terminals[0], alpha=5)),
                  three_shaped=np.float32(trajectory_return(gaps, steps=len(consecutive), terminal=terminals[-1], alpha=5)))
    audit = {"task": task.task_id, "parent_key": row["parent_key"], "parent_ref": row["parent_ref"],
             "prefix": prefix, "consecutive": consecutive, "successor_refs": state_refs,
             "one_terminal": terminals[0], "three_terminal": terminals[-1],
             "gap_path": [str(gap) for gap in gaps], "used_original_continuation": chosen is not None}
    return arrays, audit


def process_group(group):
    rows, traces = group
    return [replay_row(row, traces) for row in rows]


def publish(items, seconds, source):
    output = local_path(OUTPUT)
    output.mkdir(parents=True, exist_ok=True)
    tensors = {key: np.stack([columns[key] for columns, _ in items]) for key in items[0][0]}
    target, temporary = output / "tensors.npz", output / f".{uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            np.savez_compressed(handle, **tensors)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    audit = output / "sequences.jsonl"
    pending = output / f".{uuid4().hex}.audit"
    raw = b"".join((json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
                   for _, item in items)
    try:
        pending.write_bytes(raw)
        pending.replace(audit)
    finally:
        pending.unlink(missing_ok=True)
    checksums = digest(target), digest(audit)
    counts = Counter(len(item["consecutive"]) for _, item in items)
    meta = {"schema_version": 1, "phase": "R04", "protocol": "A5-C", "split": "train",
            "bank": BANKS["train"], "source_offline_id": source["offline_id"], "rows": len(items),
            "paths_with_original_continuation": sum(item["used_original_continuation"] for _, item in items),
            "length_counts": dict(counts), "terminal_paths": sum(item["three_terminal"] for _, item in items),
            "tensors": f"{OUTPUT}/tensors.npz", "tensors_sha256": checksums[0],
            "audit": f"{OUTPUT}/sequences.jsonl", "audit_sha256": checksums[1],
            "archive_id": sha256(":".join(checksums).encode("ascii")).hexdigest(), "seconds": seconds}
    save(EVIDENCE, meta)
    print(f"R04 training archive: {len(items)} shared anchors, lengths {dict(counts)}", flush=True)


def main():
    if read_json(local_path("docs/gates/RG03.json"))["status"] != "PASS":
        raise ValueError("R04 requires accepted R03 evidence")
    existing = local_path(EVIDENCE)
    if existing.is_file():
        meta = read_json(existing)
        if any(digest(local_path(meta[name])) != meta[f"{name}_sha256"] for name in ("tensors", "audit")):
            raise ValueError("R04 training archive bytes changed")
        print(f"Existing trajectory archive {meta['archive_id']}", flush=True)
        return
    started = perf_counter()
    source = read_json(local_path("artifacts/verification/RG03/offline.json"))
    checked = read_json(local_path("artifacts/verification/RG03/replayed.json"))
    if ((source["split"], source["bank"], source["protocol"]) != ("train", BANKS["train"], "A5-C")
            or source["offline_id"] != checked["offline_id"] or checked["independent_replays"] != 200 or checked["errors"]):
        raise ValueError("R04 cannot access an unverified or non-train shard")
    source_rows = local_path(source["audit"])
    if digest(source_rows) != source["audit_sha256"]:
        raise ValueError("Approved R03 audit hash changed")
    groups = defaultdict(list)
    for line in source_rows.read_bytes().splitlines():
        row = json.loads(line)
        groups[row["task"]].append(row)
    if len(groups) != 64 or {len(rows) for rows in groups.values()} != {32}:
        raise ValueError("R04 requires the approved pilot split dimensions")
    traces, _ = train_traces(read_json(local_path("artifacts/verification/RG02/coverage.json")))
    by_task = [(rows, [[tuple(step) for step in trace] for trace in traces[task]]) for task, rows in groups.items()]
    workers = read_json(local_path("configs/performance/r02_resources.json"))["cpu_workers"]
    cache = AssessmentCache("train")
    cache.database.close()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=setup) as pool:
        data = [record for group in pool.map(process_group, by_task) for record in group]
    publish(data, perf_counter() - started, source)


if __name__ == "__main__":
    main()
