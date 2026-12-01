"""Run the frozen R05 old/new RL-only comparison on four strictly isolated holdouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from multiprocessing import get_context, parent_process
import os
from threading import Thread
from time import perf_counter

from freeze_n5 import CONFIG, evaluation_root, read_frozen, verify_holdout_files
from r05_eval_cache import EvaluationCache, cache_path
from train_ablation import PilotSpec, local_path, read_json, save
from train_coverage import commit_rows, digest, utc
from rl_stage2.adapters.legacy import EPSILON, load_old_policy
from rl_stage2.core.features import encode_public
from rl_stage2.env.rollout import TimedPlanning, score
from rl_stage2.learning.ablation import network_for, public_scores
from rl_query.env import PairQueryEnv
from rl_query.solver.certification import verify_certificate
from rl_query.solver.robust import verify_robust
from rl_query.tasks import QueryOracle
from rl_query.tasks.store import read_bank
from filelock import FileLock
import torch

_BANK = _SPLIT = _PLANNING = _MODELS = None


def load_holdout(freeze, split):
    entry = freeze["splits"][split]
    path = verify_holdout_files(entry)
    benchmark = "external_openml5" if split == "external-test" else "general5"
    bank = read_bank(entry["id"], root=path.parent, benchmark_id=benchmark, expected_split=split)
    if len(bank.tasks) != entry["size"]:
        raise ValueError("Holdout bank size differs from the freeze")
    return bank


def load_models(freeze):
    result = []
    for group in ("old", "new"):
        if [row["seed"] for row in freeze["models"][group]] != freeze["seeds"]:
            raise ValueError("Frozen R05 models are not matched by seed")
        for entry in freeze["models"][group]:
            if group == "old":
                policy, _ = load_old_policy(entry["model"], entry["sha256"], seed=entry["seed"])
                network, spec = policy.network, None
            else:
                path = local_path(entry["model"])
                if digest(path) != entry["sha256"]:
                    raise ValueError("R05 frozen inference weights changed")
                state = torch.load(path, map_location="cpu", weights_only=True)
                spec = PilotSpec(**state["options"])
                if (state["kind"] != "rl2-r05-inference" or state["scope"]["seed"] != entry["seed"]
                        or spec.resolved() != freeze["model"] or state["scope"]["trainer_sha256"] != freeze["training_code_sha256"]):
                    raise ValueError("R05 frozen inference scope differs")
                network = network_for(spec)
                network.load_state_dict(state["online"], strict=True)
            result.append((group, entry["seed"], entry["sha256"], network.eval(), spec))
    return result


def setup_worker(freeze, split):
    global _BANK, _PLANNING, _MODELS, _SPLIT
    parent = parent_process()

    def exit_with_parent():
        parent.join()
        os._exit(0)

    if parent is not None:
        Thread(target=exit_with_parent, daemon=True).start()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _SPLIT = split
    _BANK = load_holdout(freeze, split)
    _PLANNING = TimedPlanning(EvaluationCache(freeze, split))
    _MODELS = load_models(freeze)


def record_state(env, row, start):
    row["cpu_certification_seconds"] += sum(_PLANNING.seconds[start:])
    ref = _PLANNING.storage.references.get(env.state.key()) if env.assessed is not None else None
    row["certificate_trace"].append({"status": env.cert_status, "proof_ref": ref, "state_key": env.state.key()})


def policy_episodes(tasks, network, spec):
    environments = [PairQueryEnv(QueryOracle(task), _PLANNING, epsilon=EPSILON, mode="conservative") for task in tasks]
    started = [perf_counter() for _ in environments]
    rows = [{"queries": [], "certificate_trace": [], "cpu_certification_seconds": 0.0,
             "cpu_inference_seconds": 0.0, "gpu_inference_seconds": 0.0, "failure_reason": None} for _ in tasks]
    for env, row in zip(environments, rows, strict=True):
        start = len(_PLANNING.seconds)
        env.reset()
        record_state(env, row, start)

    def finish(index):
        env, row = environments[index], rows[index]
        if env.truncated:
            row["failure_reason"] = f"{env.failure}: {env.failure_detail or 'environment truncated'}"
        if not row["failure_reason"]:
            assessed = env.assessed
            if (not env.terminated or assessed is None or not row["certificate_trace"][-1]["proof_ref"]
                    or not verify_certificate(env.state, assessed.robust, EPSILON, assessed.certification)):
                row["failure_reason"] = "stopping_certificate_failed_verification"
        row["status"] = "failed" if row["failure_reason"] else "certified"
        row["actual_cost"] = len(row["queries"])
        row["unresolved"] = env.unresolved_count
        row["weights"] = [str(weight) for weight in env.assessed.robust.weights] if env.assessed else None
        row["lower"] = str(env.lower)
        row["proof_ref"] = row["certificate_trace"][-1]["proof_ref"]
        row["wall_seconds"] = perf_counter() - started[index]

    while True:
        pending = []
        for index, (env, row) in enumerate(zip(environments, rows, strict=True)):
            if "status" in row:
                continue
            if env.terminated or env.truncated or row["failure_reason"]:
                finish(index)
            else:
                pending.append(index)
        if not pending:
            return rows
        start = perf_counter()
        try:
            values = (score(network, [environments[i].observation for i in pending]) if spec is None else
                      public_scores(network, [encode_public(environments[i].assessed) for i in pending], spec))
            moves = values.argmax(dim=1)
            if not torch.isfinite(values.gather(1, moves[:, None])).all():
                raise ArithmeticError("A greedy score is not finite")
            actions = moves.tolist()
        except (ArithmeticError, RuntimeError, ValueError) as error:
            for index in pending:
                rows[index]["failure_reason"] = f"actor_failure: {error}"
            continue
        per_task = (perf_counter() - start) / len(pending)
        for index, action in zip(pending, actions, strict=True):
            env, row = environments[index], rows[index]
            row["cpu_inference_seconds"] += per_task
            start = len(_PLANNING.seconds)
            _, _, _, _, info = env.step(action)
            row["queries"].append([action, str(info["q"])])
            record_state(env, row, start)


def evaluate_block(indices):
    if torch.cuda.is_initialized():
        raise ValueError("Frozen policy actors use CPU inference")
    tasks = [_BANK.tasks[index] for index in indices]
    all_rows = [[] for _ in tasks]
    for group, seed, checkpoint_sha256, network, spec in _MODELS:
        for target, row in zip(all_rows, policy_episodes(tasks, network, spec), strict=True):
            target.append({**row, "group": group, "seed": seed, "model_sha256": checkpoint_sha256})
    for index, task, rows in zip(indices, tasks, all_rows, strict=True):
        truth = _PLANNING.assess(task.full_state())
        if not verify_robust(truth.state, truth.robust):
            raise ArithmeticError(f"R05 full-pair bound verification failed on {task.task_id}")
        full_ref = _PLANNING.storage.references[truth.state.key()]
        full_value = truth.robust.lower
        for row in rows:
            gap = full_value - Fraction(row["lower"])
            if row["status"] == "certified" and not 0 <= gap <= EPSILON:
                row.update(status="failed", failure_reason="full_pair_value_gap_failed")
            row.update(split=_SPLIT, bank=_BANK.dataset_id, index=index, task_id=task.task_id, family=task.family,
                       profile_id=task.profile_id, source=task.metadata.get("source"), prior=str(_BANK.probabilities[index]),
                       full_value=str(full_value), full_proof_ref=full_ref, full_gap=str(gap))
    return [row for rows in all_rows for row in rows]


def run_split(freeze, split, settings):
    entry = freeze["splits"][split]
    root = evaluation_root(freeze) / "splits" / split
    root.mkdir(parents=True, exist_ok=True)
    ledger, status = root / "episodes.jsonl", root / "evaluation.json"
    progress = read_json(status) if status.is_file() else {
        "freeze_id": freeze["freeze_id"], "bank": entry["id"], "split": split, "started_utc": utc(),
        "planned_tasks": entry["size"], "planned_episodes": 10 * entry["size"], "committed_tasks": 0,
        "committed_episodes": 0, "certified_episodes": 0, "ledger_bytes": 0, "ledger_sha256": sha256(b"").hexdigest(),
        "complete": False}
    if (progress["freeze_id"], progress["bank"], progress["split"]) != (freeze["freeze_id"], entry["id"], split):
        raise ValueError("Evaluation resume scope changed")
    if progress["complete"]:
        if digest(ledger) != progress["ledger_sha256"] or digest(cache_path(freeze, split)) != progress["proofs_sha256"]:
            raise ValueError("Completed R05 holdout output changed")
        return progress
    progress.setdefault("worker_attempts", []).append({"started_utc": utc(), "cpu_workers": settings["workers"]})
    if ledger.is_file():
        with ledger.open("r+b") as stream:
            raw = stream.read(progress["ledger_bytes"])
            if len(raw) != progress["ledger_bytes"] or sha256(raw).hexdigest() != progress["ledger_sha256"]:
                raise ValueError("A committed R05 holdout ledger prefix changed")
            stream.truncate(progress["ledger_bytes"])
    elif progress["ledger_bytes"]:
        raise ValueError("A committed R05 holdout ledger is missing")
    EvaluationCache(freeze, split).database.close()
    size = settings["tasks_per_block"]
    with ledger.open("ab") as stream, ProcessPoolExecutor(max_workers=settings["workers"], mp_context=get_context("spawn"),
                                                          initializer=setup_worker, initargs=(freeze, split)) as pool:
        blocks = [tuple(range(start, min(start + size, entry["size"])))
                  for start in range(progress["committed_tasks"], entry["size"], size)]
        for indices, rows in zip(blocks, pool.map(evaluate_block, blocks), strict=True):
            if len(rows) != 10 * len(indices) or {row["index"] for row in rows} != set(indices):
                raise ValueError("An evaluation worker returned an incomplete model/task denominator")
            progress["committed_tasks"] += len(indices)
            progress["committed_episodes"] += len(rows)
            progress["certified_episodes"] += sum(row["status"] == "certified" for row in rows)
            progress["ledger_bytes"] = commit_rows(stream, rows)
            progress["ledger_sha256"] = digest(ledger)
            save(status, progress)
            if progress["committed_tasks"] % 32 == 0 or progress["committed_tasks"] == entry["size"]:
                print(f"R05 {split}: {progress['committed_episodes']}/{progress['planned_episodes']} episodes, "
                      f"{progress['certified_episodes']} certified", flush=True)
    cache = EvaluationCache(freeze, split)
    try:
        if cache.database.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
            raise ValueError("A writer still holds the R05 evaluation proof database")
    finally:
        cache.database.close()
    progress.update(complete=True, finished_utc=utc(), proofs_sha256=digest(cache_path(freeze, split)))
    save(status, progress)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test-id", "test-conditional", "test-ood", "external-test"))
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    freeze = read_frozen()
    settings = read_json(local_path(CONFIG))["evaluation"]
    worker_limit = min(settings["workers"], os.cpu_count() or 1)
    settings["workers"] = min(16, worker_limit) if args.workers is None else args.workers
    if not 1 <= settings["workers"] <= worker_limit:
        raise ValueError("Evaluation CPU workers exceed the registered host capacity")
    with FileLock(evaluation_root(freeze) / "evaluation.lock", timeout=0):
        for split in [args.split] if args.split else freeze["split_order"]:
            run_split(freeze, split, settings)


if __name__ == "__main__":
    main()
