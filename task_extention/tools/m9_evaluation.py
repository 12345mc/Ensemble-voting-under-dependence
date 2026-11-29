"""Evaluate frozen policies and baselines through the shared certified runner."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from m8_training import CONFIG, EXTENSION, load, save
from m8_validation import BASELINES
from rl_query.benchmarks.general import default_registry
from rl_query.configuration import read_config
from rl_query.core import EdgeIndex
from rl_query.env import PublicPlanningService
from rl_query.experiments.benchmark import RUNS, _record_episode, _seed, source_snapshot, verify_run
from rl_query.experiments.evaluation import Evaluator
from rl_query.experiments.evidence import encode
from rl_query.experiments.runner import EpisodeRunner
from rl_query.policies.baselines import build_policy
from rl_query.policies.dp import FinitePriorDP, optimize_fixed
from rl_query.solver.certification import Certifier
from rl_query.tasks import TaskBank, TaskSpec
from rl_query.tasks.model import task_payload
from rl_query.tasks.store import read_bank


WORK = EXTENSION / "artifacts/m9"
LIMIT = 8 * 3600
GENERAL_SPLITS = ("test-id", "test-conditional", "test-ood")
REFERENCES = ("r3_table1", "hidden_triple5")
REFERENCE_BASELINES = ("random", "fixed", "strong3", "triangle", "finite_dp", "optimal_fixed")


def checkpoint_policy(model, job):
    from rl_query.learning.trainer import load_policy

    path = EXTENSION / model["inference"]
    if sha256(path.read_bytes()).hexdigest() != model["sha256"]:
        raise ValueError(f"Frozen policy checksum disagrees for {model['label']}")
    policy, meta = load_policy(path)
    if (meta["n"] != job["n"] or meta["mode"] != job["mode"]
            or meta["epsilon"] != job["epsilon"] or meta["certification"] != job["certification"]
            or meta["certificate_profile"] != job["profile_type"]
            or meta["validation_bank"] != model["validation_bank"]):
        raise ValueError(f"Frozen policy protocol disagrees for {model['label']}")
    return policy


def run_group(job):
    key = job["key"]
    path = WORK / "jobs" / f"{key}.json"
    snapshot = source_snapshot()
    if path.exists():
        prior = load(path)
        if prior["job"] != job["identity"] or prior["source_sha256"] != snapshot:
            raise ValueError(f"Stale evidence for evaluation job {key}")
        if prior["complete"]:
            return prior
    else:
        prior = {"segments": [], "completed": [], "segment_episodes": {}}
    complete = {tuple(item) for item in prior["completed"]}
    spec = default_registry().get(job["benchmark"]).spec()
    planning = PublicPlanningService(Certifier(profile=spec.certificate_profile, **job["certification"]),
                                     spec.epsilon)
    runner = EpisodeRunner(planning, mode=job["mode"])
    evaluator = Evaluator(spec.epsilon)
    tasks = [(TaskSpec(**row), F(weight)) for row, weight in job["tasks"]]
    policies = {model["label"]: checkpoint_policy(model, job) for model in job["models"]}
    dp = None
    fixed_order = None
    if "finite_dp" in job["baselines"]:
        bank = TaskBank.create(job["split"], [task for task, _ in tasks], [weight for _, weight in tasks])
        dp = FinitePriorDP(bank, planning)
        dp.solve()
        _, fixed_order, _ = optimize_fixed(bank, planning)
    labels = (*job["baselines"], *policies)
    expected = {(task.task_id, label, repetition)
                for task, _ in tasks for label in labels for repetition in range(10 if label == "random" else 1)}
    run_id = f"{job['benchmark']}-{uuid4().hex}"
    directory = RUNS / run_id
    directory.mkdir(parents=True)
    proofs = directory / "proofs"
    proofs.mkdir()
    config = {
        "run_id": run_id, "benchmark_id": job["benchmark"], "dataset_id": job["dataset"],
        "split": job["split"], "cert_mode": job["mode"], "cert_epsilon": spec.epsilon,
        "certification": job["certification"], "policies": labels, "seed": job["seed"],
        "checkpoint_sha256": {model["label"]: model["sha256"] for model in job["models"]},
        "scope": key,
    }
    save(directory / "effective_config.json", config)
    save(directory / "provenance.json", {"source_sha256": snapshot, "job_sha256": job["identity"]})
    prior["segments"].append(run_id)
    segment_episodes = dict(prior.get("segment_episodes", {}))
    written = 0

    def record():
        segment_episodes[run_id] = written
        result = {
            "job": job["identity"], "source_sha256": snapshot, "segments": prior["segments"],
            "segment_episodes": segment_episodes,
            "completed": sorted(complete), "complete": complete == expected, "expected": len(expected),
            "key": key, "dataset": job["dataset"], "split": job["split"],
        }
        save(path, result)
        return result

    cache = {}
    start = perf_counter()
    with ExitStack() as stack:
        files = {name: stack.enter_context((directory / f"{name}.jsonl").open("xb"))
                 for name in ("episodes", "transitions", "solver_stats")}
        for task, _ in tasks:
            for label in labels:
                for repetition in range(10 if label == "random" else 1):
                    identity = (task.task_id, label, repetition)
                    if identity in complete:
                        continue
                    if perf_counter() - start >= LIMIT:
                        for stream in files.values():
                            stream.flush()
                        return record()
                    policy = policies.get(label)
                    if policy is None:
                        policy = build_policy(label, planning, dp=dp, fixed_order=fixed_order)
                    result = runner.run(task, policy, seed=_seed(job["seed"], repetition))
                    gap = evaluator.measure(task, result)
                    _record_episode(files, cache, proofs, config, policy, label, result, gap,
                                    len(EdgeIndex(spec.n).edges), repetition)
                    complete.add(identity)
                    written += 1
                for stream in files.values():
                    stream.flush()
                record()
    replayed = verify_run(run_id)
    save(directory / "summary.json", {"run": run_id, "proofs_replayed": replayed})
    return record()


def case(benchmark, bank, config, models, baselines, *, grouped=True):
    spec = benchmark.spec()
    groups = defaultdict(list)
    for task, weight in zip(bank.tasks, bank.probabilities, strict=True):
        payload = task_payload(task, weight)
        payload.pop("probability")
        groups[task.profile_id if grouped else "prior"].append((payload, str(weight)))
    for tag, rows in groups.items():
        key = f"{spec.benchmark_id}-{bank.split}-{tag}"
        job = {
            "key": key, "benchmark": spec.benchmark_id, "dataset": bank.dataset_id, "split": bank.split,
            "n": spec.n, "epsilon": str(spec.epsilon), "profile_type": spec.certificate_profile,
            "mode": config["mode"], "certification": config.get("certification", {}),
            "seed": config.get("seed", 20261129), "baselines": baselines, "models": models, "tasks": rows,
        }
        job["identity"] = sha256(encode(job)).hexdigest()
        yield job


def reference_jobs(registry):
    archive = load(EXTENSION / "artifacts/verification/G06/reference.json")
    for name in REFERENCES:
        rows = [row for row in archive["training_runs"] if row["benchmark"] == name]
        selected = min(rows, key=lambda row: F(row["best"]["mean_cost"]))
        benchmark = registry.get(name)
        bank = benchmark.build_bank("development", seed=20261129, config={})
        model = {"label": "graph_dqn", "inference": selected["best"]["path"], "sha256": selected["policy_sha256"],
                 "validation_bank": selected["provenance"]["validation_bank"]}
        yield from case(benchmark, bank, {"mode": "exact"}, [model], REFERENCE_BASELINES, grouped=False)


def formal_jobs(registry, external):
    gate_path = EXTENSION / "docs/gates/G08.json"
    gate = load(gate_path) if gate_path.is_file() else {}
    if (gate.get("subgates", {}).get("conservative", {}).get("status") != "PASS"
            or gate.get("accepted_protocol") != "conservative-R"):
        raise ValueError("Formal test banks require a passing M8 conservative freeze")
    archive = load(EXTENSION / "artifacts/verification/G08/reference.json")
    config = read_config(CONFIG)
    digest = sha256(CONFIG.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if archive["config_sha256"] != digest or config["mode"] != "conservative":
        raise ValueError("The evaluation configuration disagrees with G08")
    models = [{**model, "label": f"graph_dqn_s{model['seed']}", "validation_bank": archive["validation_bank"]}
              for model in archive["models"]]
    if external:
        config = read_config(EXTENSION / "configs/external_openml.json")
        bank = read_bank(config["dataset"]["expected_dataset_id"], benchmark_id=config["benchmark_id"],
                         expected_split="external-test")
        yield from case(registry.get(config["benchmark_id"]), bank, config, models, BASELINES)
        return
    banks = load(EXTENSION / "artifacts/verification/G07/pilot_manifest.json")["datasets"]
    for split in GENERAL_SPLITS:
        bank = read_bank(banks[split]["dataset_id"], benchmark_id="general5", expected_split=split)
        yield from case(registry.get("general5"), bank, config, models, BASELINES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("references", "main", "external"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    registry = default_registry()
    try:
        jobs = list(reference_jobs(registry) if args.scope == "references"
                    else formal_jobs(registry, external=args.scope == "external"))
    except ValueError as error:
        parser.error(str(error))
    save(WORK / f"{args.scope}_plan.json", {
        "scope": args.scope, "workers": args.workers, "seconds_per_attempt": LIMIT,
        "jobs": [{key: job[key] for key in ("key", "identity", "dataset", "benchmark", "split")} for job in jobs],
    })
    success = True
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        futures = {pool.submit(run_group, job): job["key"] for job in jobs}
        for future in as_completed(futures):
            try:
                status = future.result()
            except Exception as error:
                key = futures[future]
                save(WORK / "failures" / f"{key}.json", {"key": key, "error": repr(error)})
                print(f"{key}: {error!r}", flush=True)
                success = False
                continue
            print(f"{status['key']}: {len(status['completed'])}/{status['expected']} episodes", flush=True)
            success = status["complete"] and success
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
