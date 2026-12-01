"""Generate train-only public transitions by replaying legally reached prefixes."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from rl_stage2.adapters.legacy import BANKS, EPSILON, OBSERVATION_SCHEMA
from rl_stage2.env.rollout import TimedPlanning
from rl_query.env import PairQueryEnv
from rl_query.learning.replay import Transition
from rl_query.solver.certification import verify_certificate
from rl_query.tasks import QueryOracle

STRATA = ("early", "middle", "late", "terminal")


def stratum(depth, terminal):
    if not 0 <= depth < 10:
        raise ValueError("A real action needs a non-full parent mask")
    return "terminal" if terminal else STRATA[depth * 3 // 10]


def parent_mask(history):
    return sum(1 << action for action, _ in history)


@dataclass
class Record:
    row: Transition
    audit: dict


def replay(task, actions, planning, *, rng=None):
    """Use the actual environment from reset. Random suffixes supply offline train data only."""
    env = PairQueryEnv(QueryOracle(task), planning, epsilon=EPSILON, mode="conservative")
    env.reset()
    prefix = []
    records = []
    cursor = 0
    while not env.terminated and not env.truncated and (cursor < len(actions) or rng is not None):
        observation = env.observation
        assessed = env.assessed
        if cursor < len(actions):
            action, recorded_answer = actions[cursor]
        else:
            action, recorded_answer = int(rng.choice(np.flatnonzero(observation.action_mask))), None
        if not observation.action_mask[action]:
            raise ValueError("Trace chose an illegal edge")
        successor, reward, terminal, truncated, info = env.step(action)
        answer = str(info["q"])
        if truncated or (recorded_answer is not None and answer != recorded_answer):
            raise ArithmeticError("Offline oracle answer or certification failed")
        row = Transition(observation, action, reward, successor, terminal)
        row.validate()
        record = {"schema_version": 1, "schema": OBSERVATION_SCHEMA, "protocol": "A5-C", "bank": BANKS["train"],
                  "task": task.task_id, "family": task.family, "profile": task.profile_id,
                  "parent_key": assessed.state.key(), "child_key": env.state.key(), "parent_mask": parent_mask(prefix),
                  "prefix": list(prefix), "action": action, "answer": answer, "reward": -1,
                  "terminated": terminal, "stratum": stratum(len(prefix), terminal),
                  "parent_status": assessed.certification.status, "child_status": env.cert_status}
        if planning.storage is not None:
            record["parent_ref"] = planning.storage.references[assessed.state.key()]
            record["child_ref"] = planning.storage.references[env.state.key()]
        records.append(Record(row, record))
        prefix.append((action, answer))
        cursor += 1
    if env.truncated or cursor < len(actions):
        raise ArithmeticError("Trace continued after stopping, or reached a failed state")
    if env.terminated:
        final = env.assessed
        if not verify_certificate(final.state, final.robust, EPSILON, final.certification):
            raise ArithmeticError("Candidate stopping proof failed mathematical replay")
    return records, env.terminated


def select_masks(task, traces, count, planning, *, seed, max_paths):
    rng = np.random.default_rng(seed)
    started = perf_counter()
    candidates = {}
    repeats = 0
    attempted = 0

    def record(trace):
        nonlocal repeats, attempted
        for item in trace:
            attempted += 1
            key = item.audit["parent_mask"]
            if key in candidates:
                repeats += 1
            else:
                candidates[key] = item

    for index in rng.permutation(len(traces)):
        rows, terminal = replay(task, traces[int(index)], planning)
        if not terminal:
            raise ArithmeticError("A committed R02 trace failed to reach the same stopping result")
        record(rows)
    generated = 0
    while len(candidates) < count and generated < max_paths:
        rows, terminal = replay(task, (), planning, rng=rng)
        if not terminal:
            raise ArithmeticError("Sampled training prefix did not yield a certified episode")
        record(rows)
        generated += 1
    if len(candidates) < count:
        return (), {"task": task.task_id, "eligible": False, "reachable_masks": len(candidates),
                    "extra_paths": generated, "seconds": perf_counter() - started}
    strata = {key: [] for key in STRATA}
    for item in candidates.values():
        strata[item.audit["stratum"]].append(item)
    for sequence in strata.values():
        rng.shuffle(sequence)
    selected = []
    target = dict(zip(STRATA, (8, 11, 8, 5), strict=True))
    for name, maximum in target.items():
        for _ in range(min(maximum, count - len(selected), len(strata[name]))):
            selected.append(strata[name].pop())
    while len(selected) < count:
        active = [bucket for bucket in strata.values() if bucket]
        for bucket in active:
            if len(selected) < count:
                selected.append(bucket.pop())
    return tuple(selected), {"task": task.task_id, "eligible": True, "reachable_masks": len(candidates),
                             "extra_paths": generated, "attempted_transitions": attempted,
                             "duplicate_masks": repeats, "strata": Counter(item.audit["stratum"] for item in selected),
                             "seconds": perf_counter() - started}


def row_seed(seed, task_id):
    return int.from_bytes(sha256(f"{seed}:{task_id}".encode()).digest()[:8], "big")
