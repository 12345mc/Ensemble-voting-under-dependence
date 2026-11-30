"""Evaluate all frozen non-learning baselines on validation only."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
import json
from time import perf_counter

from filelock import FileLock, Timeout

from m8_training import WORK, frozen_settings, load, save
from rl_query.benchmarks.general import GeneralFive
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


def drain_requested():
    return (WORK / "validation_drain.json").is_file()


def evaluate_profile(job):
    dataset, profile, rows = job
    if drain_requested():
        return profile, False
    target = WORK / "validation" / f"{profile}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(target.with_suffix(".lock"), timeout=0)
    try:
        with lock:
            return profile, evaluate_locked_profile(dataset, profile, rows, target)
    except Timeout:
        print(f"Validation profile {profile} is running in another worker", flush=True)
        return profile, False


def evaluate_locked_profile(dataset, profile, rows, target):
    config, _, _ = frozen_settings()
    spec = GeneralFive().spec()
    start = perf_counter()
    snapshot = source_snapshot()
    if target.exists():
        cached = load(target)
        if cached["dataset"] != dataset or cached["source_sha256"] != snapshot:
            raise ValueError(f"Stale validation evidence for {profile}")
        if cached["complete"]:
            return True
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
                if drain_requested() or perf_counter() - start >= RUNTIME:
                    save(target, evidence)
                    return False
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
    return True


def assemble(bank, profiles):
    rows = defaultdict(lambda: defaultdict(list))
    ledgers = {}
    snapshot = source_snapshot()
    task_profiles = {task.task_id: task.profile_id for task in bank.tasks}
    if set(profiles) != set(task_profiles.values()):
        raise ValueError("Validation profiles disagree with the frozen task bank")
    for profile in profiles:
        path = WORK / "validation" / f"{profile}.json"
        raw = path.read_bytes()
        record = json.loads(raw)
        if (not record["complete"] or record["dataset"] != bank.dataset_id
                or record["profile"] != profile or record["source_sha256"] != snapshot):
            raise ValueError(f"Validation profile {profile} is incomplete or disagrees with the frozen run")
        for row in record["rows"]:
            if row["policy"] not in BASELINES or task_profiles.get(row["task"]) != profile:
                raise ValueError(f"Unexpected policy or task in validation profile {profile}")
            rows[row["policy"]][row["task"]].append(row)
        ledgers[profile] = sha256(raw).hexdigest()
    weights = {task.task_id: weight for task, weight in zip(bank.tasks, bank.probabilities, strict=True)}
    metrics = {}
    for name in BASELINES:
        by_task = rows[name]
        repeats = 10 if name == "random" else 1
        if set(by_task) != set(weights) or any(
            {entry["repetition"] for entry in entries} != set(range(repeats)) or len(entries) != repeats
            for entries in by_task.values()
        ):
            raise ValueError(f"Validation coverage or repetitions disagree for {name}")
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


def run_profiles(dataset, profiles, workers, attempts_per_profile):
    def committed(profile):
        path = WORK / "validation" / f"{profile}.json"
        return len(load(path)["rows"]) if path.is_file() else 0

    complete = True
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
        futures = {}

        def submit(profile, attempt):
            before = committed(profile)
            future = pool.submit(evaluate_profile, (dataset, profile, profiles[profile]))
            futures[future] = profile, attempt, before

        for profile in profiles:
            submit(profile, 1)
        while futures:
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in finished:
                profile, attempt, before = futures.pop(future)
                try:
                    _, status = future.result()
                except Exception as error:
                    save(WORK / "validation_failures" / f"{profile}.json",
                         {"profile": profile, "attempt": attempt, "error": repr(error)})
                    print(f"Validation profile {profile}: {error!r}", flush=True)
                    complete = False
                    continue
                if not status and not drain_requested() and attempt < attempts_per_profile and committed(profile) > before:
                    print(f"Validation profile {profile}: continuing after attempt {attempt}", flush=True)
                    submit(profile, attempt + 1)
                    continue
                print(f"Validation profile {profile}: {'complete' if status else 'pending'}", flush=True)
                complete = status and complete
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--profile", nargs="+", help="Run only these frozen validation profiles")
    parser.add_argument("--attempts-per-profile", type=int, default=1, help="Bounded continuation after a saved partial run")
    parser.add_argument("--drain", action="store_true", help="Stop starting work and save in-flight results at a safe boundary")
    args = parser.parse_args()
    if args.drain:
        if not drain_requested():
            save(WORK / "validation_drain.json", {"requested_utc": datetime.now(timezone.utc).isoformat()})
        print("Validation drain requested.", flush=True)
        return 0
    if drain_requested():
        print("Validation is draining. No profiles started.", flush=True)
        return 2
    if args.workers <= 0 or args.attempts_per_profile <= 0:
        parser.error("Worker and attempt counts must be positive")
    config, _, _ = frozen_settings()
    bank = read_bank(config["training"]["validation_bank"], benchmark_id="general5", expected_split="validation")
    profiles = defaultdict(list)
    for task in bank.tasks:
        payload = task_payload(task, F(1))
        payload.pop("probability")
        profiles[task.profile_id].append(payload)
    selected = dict(profiles)
    resources = WORK / "validation_resources.json"
    if args.profile is not None:
        if unknown := set(args.profile) - profiles.keys():
            parser.error(f"Unknown frozen validation profiles: {', '.join(sorted(unknown))}")
        selected = {profile: rows for profile, rows in profiles.items() if profile in args.profile}
        scope = sha256(",".join(sorted(selected)).encode("ascii")).hexdigest()[:12]
        resources = WORK / f"validation_resources-{scope}.json"
    save(resources, {"workers": args.workers, "seconds_per_attempt": RUNTIME, "attempts_per_profile": args.attempts_per_profile,
                     "dataset_id": bank.dataset_id, "profiles": sorted(selected)})
    if not run_profiles(bank.dataset_id, selected, args.workers, args.attempts_per_profile):
        return 1
    if args.profile is not None:
        return 0
    summary = assemble(bank, profiles)
    save(WORK / "validation_baselines.json", summary)
    print({name: metric["mean_cost"] for name, metric in summary["metrics"].items()})
    return 0 if summary["all_certified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
