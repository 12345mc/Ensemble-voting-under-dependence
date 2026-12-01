"""Replay frozen policies and verify the exact queries and certificates for R09."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import sqlite3

import torch

import evaluate_n5 as n5
from audit_inputs import save
from freeze_n5 import CONFIG, evaluation_root, read_frozen
from n5_statistics import bootstrap, pair_tasks, weighted, write_csv
from r05_eval_cache import EvaluationCache, cache_path
from rl_stage2.adapters.legacy import digest, local_path, read_json
from rl_stage2.env.rollout import TimedPlanning
from rl_structural.network import StructuralGraph
from train_coverage import utc
from train_structural import evaluate, policy_path, read_weights
from verify_n5_evaluation import check_trace

EVIDENCE = "artifacts/verification/RG09"
ROW_FIELDS = (
    "status", "queries", "actual_cost", "certificate_trace", "proof_ref", "full_proof_ref",
    "lower", "weights", "unresolved", "full_value", "full_gap", "model_sha256", "task_id", "prior",
)


class ReplayCache(EvaluationCache):
    """Reuse frozen proofs and keep newly visited diagnostic states in memory."""

    def __init__(self, freeze, split):
        super().__init__(freeze, split, read_only=True)
        self.overlay = sqlite3.connect(":memory:")
        self.overlay.execute("CREATE TABLE assessment (key TEXT PRIMARY KEY, proof TEXT, data BLOB)")
        self.new_states = 0

    def put(self, assessed):
        original = self.database
        try:
            self.database = self.overlay
            result = super().put(assessed)
        finally:
            self.database = original
        self.new_states += 1
        return result

    def get(self, state):
        result = super().get(state)
        if result is not None or not self.new_states:
            return result
        original = self.database
        try:
            self.database = self.overlay
            return super().get(state)
        finally:
            self.database = original

    def close(self):
        self.database.close()
        self.overlay.close()


def row_key(row):
    return row["index"], row["group"], row["seed"]


def replay_a5():
    torch.use_deterministic_algorithms(True)
    freeze = read_frozen()
    n5._MODELS = n5.load_models(freeze)
    block = read_json(local_path(CONFIG))["evaluation"]["tasks_per_block"]
    results = {}
    for split in freeze["split_order"]:
        root = evaluation_root(freeze) / "splits" / split
        status = read_json(root / "evaluation.json")
        ledger = root / "episodes.jsonl"
        if (not status["complete"] or status["freeze_id"] != freeze["freeze_id"]
                or digest(ledger) != status["ledger_sha256"] or digest(cache_path(freeze, split)) != status["proofs_sha256"]):
            raise ValueError(f"Frozen evaluation inputs changed: {split}")
        n5._BANK, n5._SPLIT = n5.load_holdout(freeze, split), split
        # Preserve the exact block shape used by the original actor. Use the
        # first two complete blocks so every weight and split are represented.
        count = min(len(n5._BANK.tasks), 2 * block)
        recorded = {}
        with ledger.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                if row["index"] < count:
                    recorded[row_key(row)] = row
        if len(recorded) != count * len(n5._MODELS):
            raise ValueError("The frozen replay sample is incomplete")
        storage = ReplayCache(freeze, split)
        n5._PLANNING = TimedPlanning(storage)
        try:
            checked = {}
            for start in range(0, count, block):
                indices = range(start, min(start + block, count))
                for row in n5.evaluate_block(indices):
                    original = recorded[row_key(row)]
                    if any(row[name] != original[name] for name in ROW_FIELDS):
                        raise ValueError(f"Frozen A5-C replay differs: {split}/{row_key(row)}")
                    if not check_trace(row, n5._BANK.tasks[row["index"]], storage, checked):
                        raise ValueError("Frozen A5-C replay failed proof checking")
            if storage.new_states:
                raise ValueError("A frozen A5-C batched replay unexpectedly reached new public states")

            singleton_changes = []
            for index in range(count):
                for row in n5.evaluate_block((index,)):
                    original = recorded[row_key(row)]
                    if row["status"] != "certified":
                        raise ValueError("Single-episode A5-C sensitivity check failed certification")
                    if row["queries"] != original["queries"]:
                        singleton_changes.append({"index": index, "group": row["group"], "seed": row["seed"],
                                                  "batched_cost": original["actual_cost"],
                                                  "singleton_cost": row["actual_cost"]})
            results[split] = {"tasks": count, "matched_episodes": len(recorded), "verified_proofs": len(checked),
                              "singleton_trace_changes": singleton_changes, "singleton_new_states": storage.new_states}
        finally:
            storage.close()
        print(f"{split}: {len(recorded)} frozen A5-C episodes match with proofs", flush=True)
    return {"freeze": freeze["freeze_id"], "block": block, "splits": results}


def replay_structural():
    model = StructuralGraph().eval()
    result = {}
    for stage in (7, 8):
        data = read_json(local_path(f"artifacts/verification/RG0{stage}/training.json"))
        runs = {}
        for variant, trials in data["trials"].items():
            if stage == 7 and variant == "pretrain":
                continue
            runs[variant] = []
            for trial in trials:
                final = trial["checkpoints"][-1]
                path = local_path(final["model"])
                if digest(path) != final["model_sha256"]:
                    raise ValueError(f"Structural inference checkpoint changed: {path}")
                model.load_state_dict(read_weights(path))
                for name, frozen in final["validation"].items():
                    if evaluate(model, name) != frozen:
                        raise ValueError(f"Structural replay differs: {path}/{name}")
                runs[variant].append({"seed": trial["scope"]["seed"], "checkpoint": final["model"],
                                      "certified": sum(x["certified"] for x in final["validation"].values())})
        if stage == 7:
            runs["zero_shot"] = []
            for row in data["zero_shot"]:
                path = policy_path("pretrain", row["seed"])
                if digest(path) != row["source_sha256"]:
                    raise ValueError(f"Structural zero-shot checkpoint changed: {path}")
                model.load_state_dict(read_weights(path))
                prior = row["evaluation"]
                if evaluate(model, prior["fixture"]) != prior:
                    raise ValueError(f"Structural zero-shot evaluation differs: {path}")
                runs["zero_shot"].append({"seed": row["seed"], "certified": prior["certified"]})
        result[str(stage)] = runs
        print(f"R0{stage}: frozen final structural evaluations match with proofs", flush=True)
    return result


def singleton_worker(freeze):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n5._SPLIT = "test-id"
    n5._BANK = n5.load_holdout(freeze, n5._SPLIT)
    n5._MODELS = n5.load_models(freeze)
    n5._PLANNING = TimedPlanning(ReplayCache(freeze, n5._SPLIT))


def singleton_block(indices):
    storage = n5._PLANNING.storage
    start = storage.new_states
    checked = {}
    rows = []
    for index in indices:
        for row in n5.evaluate_block((index,)):
            if not check_trace(row, n5._BANK.tasks[index], storage, checked):
                raise ValueError("Singleton primary test did not produce a certified episode")
            rows.append(row)
    return rows, storage.new_states - start


def replay_singleton_primary():
    freeze = read_frozen()
    split = "test-id"
    root = evaluation_root(freeze) / "splits" / split
    status = read_json(root / "evaluation.json")
    if digest(root / "episodes.jsonl") != status["ledger_sha256"] or digest(cache_path(freeze, split)) != status["proofs_sha256"]:
        raise ValueError("Primary holdout artifacts changed")
    size = freeze["splits"][split]["size"]
    blocks = [tuple(range(start, min(start + 16, size))) for start in range(0, size, 16)]
    rows, new_states = [], 0
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn"),
                             initializer=singleton_worker, initargs=(freeze,)) as pool:
        for block, additions in pool.map(singleton_block, blocks, chunksize=1):
            rows.extend(block)
            new_states += additions
            if len(rows) % 640 == 0:
                print(f"Singleton primary replay: {len(rows)}/{10 * size} certified", flush=True)
    if len(rows) != 10 * size or len({row_key(row) for row in rows}) != len(rows):
        raise ValueError("Singleton primary replay did not preserve all original pairs")
    with (root / "episodes.jsonl").open("rb") as stream:
        previous = {row_key(row): row for row in map(json.loads, stream)}
    traces = sum(row["queries"] != previous[row_key(row)]["queries"] for row in rows)
    costs = sum(row["actual_cost"] != previous[row_key(row)]["actual_cost"] for row in rows)
    tasks = pair_tasks(rows, freeze["seeds"])
    report = {key: str(weighted(tasks, key)) for key in ("old_mean", "new_mean", "delta")}
    report["interval"] = bootstrap(tasks, freeze["statistics"], 0)
    report.update(tasks=size, episodes=len(rows), new_proof_states=new_states,
                  trace_changes=traces, cost_changes=costs)
    write_csv(local_path(f"{EVIDENCE}/n5-singleton-primary-costs.csv"), tasks, freeze["seeds"])
    print(f"Independent actor sensitivity: old minus new {report['delta']}, {costs} changed costs", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    replay = {"a5": replay_a5, "structural": replay_structural, "a5-singleton": replay_singleton_primary}
    parser.add_argument("protocol", choices=tuple(replay))
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = utc()
    result = replay[args.protocol]()
    save(f"{EVIDENCE}/replay-{args.protocol}.json",
         {"started_utc": started, "finished_utc": utc(), "result": result})


if __name__ == "__main__":
    main()
