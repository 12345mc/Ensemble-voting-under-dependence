"""Run the frozen M8 search, formal training and validation-only selection."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from rl_query.configuration import read_config
from rl_query.experiments.benchmark import source_snapshot
from rl_query.experiments.evidence import encode


EXTENSION = Path(__file__).resolve().parents[1]
CONFIG = EXTENSION / "configs/general5_main.json"
WORK = EXTENSION / "artifacts/m8"
EVIDENCE = EXTENSION / "artifacts/verification/G08"
RUNTIME = 5 * 3600


def load(path):
    return json.loads(path.read_bytes())


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(encode(payload))
    temporary.replace(path)


def run_file(seed, hidden, lr):
    return WORK / f"seed-{seed}_hidden-{hidden}_lr-{lr:g}.json"


def smoke_run(config):
    from rl_query.benchmarks.general import GeneralFive
    from rl_query.learning.experiment import train
    from rl_query.learning.trainer import TrainingOptions
    from rl_query.tasks import TaskBank
    from rl_query.tasks.store import read_bank

    plan = config["training"]
    training = read_bank(plan["train_bank"], benchmark_id="general5", training=True)
    frozen = read_bank(plan["validation_bank"], benchmark_id="general5", expected_split="validation")
    validation = TaskBank.create("validation", frozen.tasks[:4])
    result = train(GeneralFive(), training, validation, seed=808, interactions=1100, validation_every=1100,
                   mode=config["mode"], certification=config["certification"],
                   options=TrainingOptions(**plan["options"]), validation_seeds=tuple(plan["validation_seeds"]))
    assert result["status"] == "completed" and result["gradient_steps"] > 0
    save(WORK / "smoke.json", result)
    return True


def trial(job):
    from rl_query.benchmarks.general import GeneralFive
    from rl_query.learning.experiment import TRAINING_RUNS, train
    from rl_query.learning.trainer import TrainingOptions
    from rl_query.tasks.store import read_bank

    seed, hidden, lr = job
    config = read_config(CONFIG)
    plan = config["training"]
    train_data = read_bank(plan["train_bank"], benchmark_id="general5", training=True)
    validation = read_bank(plan["validation_bank"], benchmark_id="general5", expected_split="validation")
    path = run_file(*job)
    previous = load(path) if path.exists() else None
    if previous and previous["status"] == "completed":
        return previous
    resume = TRAINING_RUNS / previous["run_id"] / "last.pt" if previous else None
    result = train(
        GeneralFive(), train_data, validation, seed=seed, interactions=plan["interactions"],
        validation_every=plan["validation_every"], device=plan["device"], mode=config["mode"],
        certification=config["certification"],
        options=TrainingOptions(**dict(plan["options"], hidden=hidden, lr=lr)),
        validation_seeds=tuple(plan["validation_seeds"]), runtime_budget=RUNTIME, resume=resume,
    )
    if previous:
        result["previous_runs"] = [*previous.get("previous_runs", []), previous["run_id"]]
    save(path, result)
    return result


def run_trials(jobs, workers, label):
    smoke = load(WORK / "smoke.json")
    if smoke["status"] != "completed" or smoke["gradient_steps"] <= 0:
        raise ValueError("M8 requires a successful general-five training smoke")
    jobs = tuple(jobs)
    save(WORK / f"training_resources_{label}.json", {
        "workers": workers, "cpu_threads_per_trial": 1, "runtime_seconds_per_attempt": RUNTIME,
        "planned_jobs": jobs, "smoke_run": smoke["run_id"], "prior": "G07 frozen trial grid",
    })
    success = True
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as pool:
        futures = {pool.submit(trial, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                row = future.result()
            except Exception as error:
                save(WORK / f"{run_file(*job).stem}-failure.json", {"job": job, "reason": repr(error)})
                print(f"{job}: {error!r}", flush=True)
                success = False
                continue
            print(f"{job}: {row['status']} at {row['interactions']} interactions", flush=True)
            success = success and row["status"] == "completed"
    return success


def search_rows(plan):
    grid = plan["validation_search"]
    rows = []
    for hidden, lr in product(grid["hidden"], grid["lr"]):
        results = [load(run_file(seed, hidden, lr)) for seed in grid["seed_subset"]]
        if any(row["status"] != "completed" for row in results):
            raise ValueError("The frozen hyperparameter grid is incomplete")
        average = sum(F(row["best"]["mean_cost"]) for row in results) / len(results)
        rows.append({"hidden": hidden, "lr": lr, "mean_validation_cost": average,
                     "runs": [row["run_id"] for row in results]})
    return rows


def winning_grid(plan):
    grid = search_rows(plan)
    return min(grid, key=lambda row: (row["mean_validation_cost"], row["hidden"], row["lr"])), grid


def verify_trial(row, plan, config):
    provenance = row["provenance"]
    if (row["status"] != "completed" or row["interactions"] < plan["interactions"]
            or provenance["source_sha256"] != source_snapshot()
            or (provenance["training_bank"], provenance["validation_bank"])
            != (plan["train_bank"], plan["validation_bank"])
            or provenance["mode"] != config["mode"] or provenance["certification"] != config["certification"]):
        raise ValueError("Training result disagrees with the frozen run scope")
    runs = EXTENSION / "artifacts/training"
    log_hashes = {}
    statuses = Counter()
    unresolved = 0
    observations = []
    for run_id in (*row.get("previous_runs", []), row["run_id"]):
        log = runs / run_id / "episodes.jsonl"
        raw = log.read_bytes()
        log_hashes[run_id] = sha256(raw).hexdigest()
        for line in raw.splitlines():
            episode = json.loads(line)
            statuses[episode["status"]] += 1
            unresolved += episode["unresolved"]
            observations.append(episode)
    if (len(observations) != row["episodes"] or observations[-1]["interactions"] != row["interactions"]
            or sum(episode["cost"] for episode in observations) != row["attempted_queries"]):
        raise ValueError("Training ledger disagrees with run summary")
    checkpoint = EXTENSION / row["best"]["path"]
    last = runs / row["run_id"] / "last.pt"
    if (sha256(checkpoint.read_bytes()).hexdigest() != row["policy_sha256"]
            or sha256(last.read_bytes()).hexdigest() != row["checkpoint_sha256"]):
        raise ValueError("Frozen inference or recovery checkpoint failed its checksum")
    return {"episode_logs_sha256": log_hashes, "statuses": dict(statuses), "unresolved_states": unresolved,
            "inference": row["best"]["path"], "last": last.relative_to(EXTENSION).as_posix()}


def freeze(config):
    plan = config["training"]
    winner, grid = winning_grid(plan)
    baseline = load(WORK / "validation_baselines.json")
    if baseline["dataset_id"] != plan["validation_bank"] or not baseline["all_certified"]:
        raise ValueError("Cannot select a baseline without complete frozen validation results")
    selected_baseline = min(baseline["metrics"], key=lambda name: (F(baseline["metrics"][name]["mean_cost"]), name))
    models = []
    for seed in plan["seeds"]:
        row = load(run_file(seed, winner["hidden"], winner["lr"]))
        if row["provenance"]["seed"] != seed:
            raise ValueError(f"Formal checkpoint was associated with the wrong seed {seed}")
        models.append({"seed": seed, "training": row, "sha256": row["policy_sha256"],
                       **verify_trial(row, plan, config)})
    grid_evidence = []
    for item in grid:
        for seed in plan["validation_search"]["seed_subset"]:
            row = load(run_file(seed, item["hidden"], item["lr"]))
            grid_evidence.append({"seed": seed, "training": row, **verify_trial(row, plan, config)})
    save(EVIDENCE / "reference.json", {
        "protocol": "conservative-R", "train_bank": plan["train_bank"], "validation_bank": plan["validation_bank"],
        "config_sha256": sha256(CONFIG.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "winner": winner, "grid": grid, "grid_evidence": grid_evidence,
        "strongest_validation_baseline": selected_baseline,
        "validation_baselines": baseline, "models": models, "smoke": load(WORK / "smoke.json"),
    })
    save(EVIDENCE / "summary.json", {"protocol": "conservative-R", "seeds": plan["seeds"],
                                      "strongest_validation_baseline": selected_baseline,
                                      "interactions_by_seed": {m["seed"]: m["training"]["interactions"] for m in models}})
    print(f"Frozen {len(models)} trained checkpoints; strongest validation baseline {selected_baseline}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "search", "formal", "pipeline", "freeze"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = read_config(CONFIG)
    plan = config["training"]
    if args.action == "smoke":
        return 0 if smoke_run(config) else 1
    if args.action == "freeze":
        return 0 if freeze(config) else 1
    if args.action in ("search", "pipeline"):
        grid = plan["validation_search"]
        jobs = product(grid["seed_subset"], grid["hidden"], grid["lr"])
        complete = run_trials(jobs, args.workers, "search")
        if args.action == "search" or not complete:
            return 0 if complete else 1
    winner, _ = winning_grid(plan)
    jobs = ((seed, winner["hidden"], winner["lr"]) for seed in plan["seeds"])
    return 0 if run_trials(jobs, args.workers, "formal") else 1


if __name__ == "__main__":
    raise SystemExit(main())
