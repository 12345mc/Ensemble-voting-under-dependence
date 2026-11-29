"""Evaluate all frozen non-learning baselines on validation only."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from hashlib import sha256
from time import perf_counter

from m8_training import CONFIG, WORK, load, save
from rl_query.benchmarks.general import GeneralFive
from rl_query.configuration import read_config
from rl_query.env import PublicPlanningService
from rl_query.experiments.benchmark import _seed, source_snapshot
from rl_query.experiments.runner import EpisodeRunner
from rl_query.policies.baselines import build_policy, policy_names
from rl_query.solver.certification import Certifier, verify_certificate
from rl_query.tasks import TaskSpec
from rl_query.tasks.model import task_payload
from rl_query.tasks.store import read_bank


BASELINES = tuple(name for name in policy_names() if name not in {"finite_dp", "optimal_fixed"})
RUNTIME = 8 * 3600


def evaluate_profile(job):
    dataset, profile, rows = job
    target = WORK / "validation" / f"{profile}.json"
    config = read_config(CONFIG)
    spec = GeneralFive().spec()
    start = perf_counter()
    snapshot = source_snapshot()
    if target.exists():
        cached = load(target)
        if cached["dataset"] != dataset or cached["source_sha256"] != snapshot:
            raise ValueError(f"Stale validation evidence for {profile}")
        prior_rows = cached["rows"]
    else:
        prior_rows = []
    completed = {(row["policy"], row["task"], row["repetition"]) for row in prior_rows}
    evidence = {"dataset": dataset, "profile": profile, "source_sha256": snapshot,
                "rows": prior_rows, "complete": False}
    planning = PublicPlanningService(Certifier(profile=spec.certificate_profile, **config["certification"]),
                                     spec.epsilon)
    runner = EpisodeRunner(planning, mode=config["mode"])
    for payload in rows:
        task = TaskSpec(**payload)
        for name in BASELINES:
            for repetition in range(10 if name == "random" else 1):
                if (name, task.task_id, repetition) in completed:
                    continue
                if perf_counter() - start >= RUNTIME:
                    save(target, evidence)
                    return profile, False
                policy = build_policy(name, planning)
                result = runner.run(task, policy, seed=_seed(config["seed"], repetition))
                if result.status == "certified":
                    final = result.final
                    if not verify_certificate(final.state, final.robust, spec.epsilon, final.certification):
                        raise ArithmeticError("Validation baseline produced an unverifiable certificate")
                prior_rows.append({
                    "task": task.task_id, "family": task.family, "policy": name, "repetition": repetition,
                    "status": result.status, "failure": result.failure_detail, "cost": result.cost,
                    "unresolved": result.unresolved_count, "hypothetical_calls": result.hypothetical_calls,
                    "seconds": result.seconds,
                })
            save(target, evidence)
    evidence["complete"] = True
    save(target, evidence)
    return profile, True


def assemble(bank, profiles):
    rows = defaultdict(lambda: defaultdict(list))
    ledgers = {}
    for profile in profiles:
        path = WORK / "validation" / f"{profile}.json"
        record = load(path)
        if not record["complete"] or record["dataset"] != bank.dataset_id:
            raise ValueError(f"Validation profile {profile} was not fully evaluated")
        for row in record["rows"]:
            rows[row["policy"]][row["task"]].append(row)
        ledgers[profile] = sha256(path.read_bytes()).hexdigest()
    weights = {task.task_id: weight for task, weight in zip(bank.tasks, bank.probabilities, strict=True)}
    metrics = {}
    for name in BASELINES:
        by_task = rows[name]
        repeats = 10 if name == "random" else 1
        assert set(by_task) == set(weights)
        assert all({entry["repetition"] for entry in entries} == set(range(repeats)) and len(entries) == repeats
                   for entries in by_task.values())
        all_rows = [row for entries in by_task.values() for row in entries]
        counts = Counter(row["status"] for row in all_rows)
        cost = None
        if counts == {"certified": len(all_rows)}:
            cost = sum(weights[task] * F(sum(row["cost"] for row in entries), repeats)
                       for task, entries in by_task.items())
        metrics[name] = {
            "mean_cost": cost, "statuses": dict(counts), "episodes": len(all_rows),
            "unresolved_states": sum(row["unresolved"] for row in all_rows),
            "hypothetical_calls": sum(row["hypothetical_calls"] for row in all_rows),
            "seconds": sum(row["seconds"] for row in all_rows),
        }
    return {"dataset_id": bank.dataset_id, "metrics": metrics, "ledger_sha256": ledgers,
            "all_certified": all(row["mean_cost"] is not None for row in metrics.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    config = read_config(CONFIG)
    bank = read_bank(config["training"]["validation_bank"], benchmark_id="general5", expected_split="validation")
    profiles = defaultdict(list)
    for task in bank.tasks:
        payload = task_payload(task, F(1))
        payload.pop("probability")
        profiles[task.profile_id].append(payload)
    save(WORK / "validation_resources.json", {"workers": args.workers, "seconds_per_attempt": RUNTIME,
                                              "dataset_id": bank.dataset_id, "profiles": sorted(profiles)})
    complete = True
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        futures = {pool.submit(evaluate_profile, (bank.dataset_id, profile, rows)): profile
                   for profile, rows in profiles.items()}
        for future in as_completed(futures):
            try:
                profile, status = future.result()
            except Exception as error:
                profile = futures[future]
                save(WORK / "validation_failures" / f"{profile}.json", {"profile": profile, "error": repr(error)})
                print(f"Validation profile {profile}: {error!r}", flush=True)
                complete = False
                continue
            print(f"Validation profile {profile}: {'complete' if status else 'budget reached'}", flush=True)
            complete = complete and status
    if not complete:
        return 1
    summary = assemble(bank, profiles)
    save(WORK / "validation_baselines.json", summary)
    print({name: metric["mean_cost"] for name, metric in summary["metrics"].items()})
    return 0 if summary["all_certified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
