"""Run the frozen M8 search, formal training and validation-only selection."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
from io import BytesIO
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


def frozen_evidence(stage, name):
    gate_path = EXTENSION / "docs/gates" / f"{stage}.json"
    gate = load(gate_path) if gate_path.is_file() else {}
    if (gate.get("subgates", {}).get("conservative", {}).get("status") != "PASS"
            or gate.get("accepted_protocol") != "conservative-R"):
        raise ValueError(f"This run requires an accepted conservative freeze at {stage}")
    relative = f"artifacts/verification/{stage}/{name}"
    path = EXTENSION / relative
    checksums = [row["sha256"] for row in gate.get("evidence", ()) if row["path"] == relative]
    if len(checksums) != 1 or not path.is_file():
        raise ValueError(f"Missing uniquely recorded frozen evidence: {relative}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksums[0]:
        raise ValueError(f"Frozen evidence checksum differs: {relative}")
    return json.loads(raw)


def configuration_hash(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frozen_settings():
    from rl_query.benchmarks.general import GeneralFive

    profile = frozen_evidence("G07", "reference.json")
    pilot = frozen_evidence("G07", "pilot_manifest.json")
    if configuration_hash(CONFIG) != profile["normalized_config_sha256"][CONFIG.name]:
        raise ValueError("The main configuration disagrees with the G07 protocol")
    config = read_config(CONFIG)
    plan = config["training"]
    if (config["mode"] != "conservative" or any(plan[f"{split}_bank"] != pilot["datasets"][split]["dataset_id"]
            for split in ("train", "validation"))):
        raise ValueError("Training mode or task banks disagree with the G07 protocol")
    spec = GeneralFive().spec()
    cert = profile["certification"]
    if (spec.certificate_profile != cert["profile"] or spec.epsilon != F(cert["epsilon"])
            or any(cert[key] != value for key, value in config["certification"].items())):
        raise ValueError("Certification profile or tolerance disagrees with the G07 protocol")
    return config, profile, pilot


def run_file(seed, hidden, lr):
    return WORK / f"seed-{seed}_hidden-{hidden}_lr-{lr:g}.json"


def episode_prefix(path, count):
    raw = path.read_bytes() if path.is_file() else b""
    lines = raw[:raw.rfind(b"\n") + 1].splitlines(keepends=True)
    if len(lines) < count:
        raise ValueError(f"Training checkpoint extends beyond its episode log: {path}")
    return raw, b"".join(lines[:count])


def recovery_chain(runs, job, config, options):
    import torch

    seed, _, _ = job
    plan = config["training"]
    scope = {
        "seed": seed, "options": asdict(options), "mode": config["mode"],
        "certification": config["certification"], "source_sha256": source_snapshot(), "device": plan["device"],
        "training_bank": plan["train_bank"], "validation_bank": plan["validation_bank"],
        "validation_every": plan["validation_every"], "validation_seeds": list(plan["validation_seeds"]),
    }
    candidates = {}
    for directory in sorted(runs.glob(f"general5-{seed}-*")):
        if not directory.is_dir() or directory.resolve() != directory:
            continue
        evidence = directory / "provenance.json"
        checkpoint = directory / "last.pt"
        execution = directory / "execution.json"
        if not (evidence.is_file() and checkpoint.is_file() and execution.is_file()):
            continue
        metadata = load(evidence)
        if any(metadata.get(key) != value for key, value in scope.items()):
            continue
        settings = load(execution)
        if settings["requested_interactions"] != plan["interactions"]:
            continue
        raw = checkpoint.read_bytes()
        digest = sha256(raw).hexdigest()
        state = torch.load(BytesIO(raw), weights_only=False, map_location="cpu")
        if state["kind"] != "training" or encode(state["provenance"]) != encode(metadata):
            raise ValueError(f"Training checkpoint provenance is inconsistent: {checkpoint}")
        candidates[digest] = {
            "run_id": directory.name, "checkpoint_sha256": digest,
            "parent": settings["resumed_checkpoint_sha256"],
            "interactions": state["interactions"], "episodes": state["episodes"],
            "attempted_queries": state["attempted_queries"], "gradient_steps": state["gradient_steps"],
            "best_at_recovery": state["best"],
        }
    if not candidates:
        return []

    head = max(candidates.values(), key=lambda row: (row["interactions"], row["episodes"], row["run_id"]))
    chain = [head]
    while chain[-1]["parent"] is not None:
        parent = chain[-1]["parent"]
        if parent not in candidates or parent in {item["checkpoint_sha256"] for item in chain}:
            raise ValueError(f"Training checkpoint lineage is incomplete: {head['run_id']}")
        chain.append(candidates[parent])
    chain.reverse()
    episodes = 0
    queries = 0
    counters = (0, 0)
    for segment in chain:
        count = segment["episodes"] - episodes
        if count < 0:
            raise ValueError(f"Training checkpoint counters regress: {segment['run_id']}")
        _, prefix = episode_prefix(runs / segment["run_id"] / "episodes.jsonl", count)
        rows = [json.loads(line) for line in prefix.splitlines()]
        queries += sum(row["cost"] for row in rows)
        if rows:
            counters = rows[-1]["interactions"], rows[-1]["gradients"]
        if (queries != segment["attempted_queries"]
                or counters != (segment["interactions"], segment["gradient_steps"])):
            raise ValueError(f"Training checkpoint and episode ledger disagree: {segment['run_id']}")
        segment["committed_episodes"] = count
        segment["episode_prefix_sha256"] = sha256(prefix).hexdigest()
        episodes = segment["episodes"]
    return chain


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


def replay_validation(config, seed, hidden, lr, run_ids):
    import torch

    from rl_query.benchmarks.general import GeneralFive
    from rl_query.env import PublicPlanningService
    from rl_query.experiments.runner import EpisodeRunner
    from rl_query.learning.experiment import TRAINING_RUNS, validate
    from rl_query.learning.trainer import DoubleDQNTrainer, TrainingOptions
    from rl_query.solver.certification import Certifier
    from rl_query.tasks.store import read_bank

    plan = config["training"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = GeneralFive().spec()
    bank = read_bank(plan["validation_bank"], benchmark_id=spec.benchmark_id, expected_split="validation")
    planning = PublicPlanningService(Certifier(profile=spec.certificate_profile, **config["certification"]), spec.epsilon)
    runner = EpisodeRunner(planning, mode=config["mode"])
    grid = plan["validation_search"]
    if seed not in plan["seeds"] or any(width not in grid["hidden"] for width in hidden) or lr not in grid["lr"]:
        raise ValueError("Validation replay must use a seed and options from the frozen training grid")
    base = {"source_sha256": source_snapshot(), "dataset_id": bank.dataset_id, "seed": seed,
            "mode": config["mode"], "certification": config["certification"],
            "validation_seeds": list(plan["validation_seeds"]), "device": plan["device"], "torch": torch.__version__}
    output = WORK / "validation_replays"

    def record(name, trainer, identity):
        path = output / f"{name}.json"
        if path.exists():
            if load(path)["identity"] != identity:
                raise ValueError(f"Stale validation replay evidence: {path}")
            return
        outcome = validate(runner, bank, trainer, plan["validation_seeds"])
        save(path, {"identity": identity, "validation": {"interactions": trainer.interactions,
                                                        "gradient_steps": trainer.gradient_steps, **outcome}})
        print(f"{name}: replayed {outcome['episodes']} validation episodes at {trainer.interactions} interactions",
              flush=True)

    for width in hidden:
        options = TrainingOptions(**dict(plan["options"], hidden=width, lr=lr))
        trainer = DoubleDQNTrainer(spec.n, options, seed=seed, device=plan["device"], provenance={})
        # The optimizer learning rate does not affect the untrained network's predictions.
        record(f"initial-{seed}-{width}", trainer, {**base, "hidden": width, "kind": "initial"})
    for run_id in run_ids:
        directory = TRAINING_RUNS / run_id
        if not run_id.startswith(f"{spec.benchmark_id}-{seed}-") or directory.resolve().parent != TRAINING_RUNS:
            raise ValueError(f"Replay requires an existing training run for seed {seed}: {run_id}")
        metadata = load(directory / "provenance.json")
        options = TrainingOptions(**metadata["options"])
        chain = recovery_chain(TRAINING_RUNS, (seed, options.hidden, options.lr), config, options)
        segment = next((item for item in chain if item["run_id"] == run_id), None)
        if segment is None:
            raise ValueError(f"Replay checkpoint is outside the current frozen training lineage: {run_id}")
        checkpoint = directory / "last.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        trainer = DoubleDQNTrainer(spec.n, options, seed=seed, device=plan["device"], provenance=state["provenance"])
        trainer.restore(checkpoint)
        record(run_id, trainer, {**base, "hidden": options.hidden, "kind": "checkpoint",
                                 "checkpoint_sha256": segment["checkpoint_sha256"]})


def trial(job):
    from rl_query.benchmarks.general import GeneralFive
    from rl_query.learning.experiment import TRAINING_RUNS, train
    from rl_query.learning.trainer import TrainingOptions
    from rl_query.tasks.store import read_bank

    seed, hidden, lr = job
    config, _, _ = frozen_settings()
    plan = config["training"]
    train_data = read_bank(plan["train_bank"], benchmark_id="general5", training=True)
    validation = read_bank(plan["validation_bank"], benchmark_id="general5", expected_split="validation")
    path = run_file(*job)
    previous = load(path) if path.exists() else None
    if previous and previous["status"] == "completed":
        return previous
    options = TrainingOptions(**dict(plan["options"], hidden=hidden, lr=lr))
    chain = recovery_chain(TRAINING_RUNS, job, config, options)
    if previous and not chain:
        raise ValueError(f"No compatible recovery checkpoint for the recorded trial {job}")
    resume = TRAINING_RUNS / chain[-1]["run_id"] / "last.pt" if chain else None
    if resume:
        print(f"{job}: resuming {resume.parent.name} at {chain[-1]['interactions']} interactions", flush=True)
    result = train(
        GeneralFive(), train_data, validation, seed=seed, interactions=plan["interactions"],
        validation_every=plan["validation_every"], device=plan["device"], mode=config["mode"],
        certification=config["certification"],
        options=options,
        validation_seeds=tuple(plan["validation_seeds"]), runtime_budget=RUNTIME, resume=resume,
    )
    if chain:
        result["previous_runs"] = [segment["run_id"] for segment in chain]
        result["recovery_segments"] = chain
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


def validation_curve(row, config, validation_size, observations):
    plan = config["training"]
    provenance = row["provenance"]
    expected_count = validation_size * len(plan["validation_seeds"])
    interactions = sorted({episode["interactions"] for episode in observations})
    by_interaction = {episode["interactions"]: episode["gradients"] for episode in observations}
    by_interaction[0] = 0
    required = {0, row["interactions"]}
    for threshold in range(plan["validation_every"], plan["interactions"] + 1, plan["validation_every"]):
        required.add(next(point for point in interactions if point >= threshold))
    curve = {}

    def add(point, evidence):
        at = point["interactions"]
        if at not in required:
            raise ValueError(f"Off-schedule validation observation at {at}: {row['run_id']}")
        statuses = point["statuses"]
        if (point["episodes"] != expected_count or sum(statuses.values()) != expected_count
                or point["gradient_steps"] != by_interaction[at]
                or (point["mean_cost"] is not None) != (statuses == {"certified": expected_count})):
            raise ValueError(f"Invalid validation accounting at {at}: {row['run_id']}")
        if at in curve:
            fields = ("mean_cost", "episodes", "actual_queries", "statuses", "unresolved_states")
            if any(point[key] != curve[at]["validation"][key] for key in fields):
                raise ValueError(f"Conflicting validation observations at {at}: {row['run_id']}")
            return
        curve[at] = {"validation": {key: value for key, value in point.items() if key != "path"}, **evidence}

    for point in row["validation"]:
        add(point, {"kind": "run_summary", "run_id": row["run_id"]})
    recovery = row.get("recovery_segments", ())
    for segment in recovery:
        run_id = segment["run_id"]
        archive = EXTENSION / "artifacts/training" / run_id / "summary.json"
        if archive.is_file():
            prior = load(archive)
            if prior["provenance"] != provenance or prior["checkpoint_sha256"] != segment["checkpoint_sha256"]:
                raise ValueError(f"Archived validation summary disagrees with the recovery checkpoint: {run_id}")
            for point in prior["validation"]:
                add(point, {"kind": "run_summary", "run_id": run_id, "sha256": sha256(archive.read_bytes()).hexdigest()})
        if segment["best_at_recovery"] is not None:
            add(segment["best_at_recovery"], {"kind": "checkpoint_best", "run_id": run_id,
                                              "sha256": segment["checkpoint_sha256"]})

    seed = provenance["seed"]
    width = provenance["options"]["hidden"]
    identity = {"source_sha256": provenance["source_sha256"], "dataset_id": plan["validation_bank"], "seed": seed,
                "mode": config["mode"], "certification": config["certification"], "hidden": width,
                "validation_seeds": list(plan["validation_seeds"]), "device": plan["device"], "torch": provenance["torch"]}
    replays = {0: (f"initial-{seed}-{width}", {**identity, "kind": "initial"})}
    for segment in recovery:
        if segment["interactions"]:
            replays[segment["interactions"]] = (segment["run_id"], {**identity, "kind": "checkpoint",
                                                                   "checkpoint_sha256": segment["checkpoint_sha256"]})
    for at in sorted(required - curve.keys()):
        if at not in replays:
            raise ValueError(f"No checkpoint available to verify validation at {at}: {row['run_id']}")
        name, expected = replays[at]
        path = WORK / "validation_replays" / f"{name}.json"
        if not path.is_file():
            raise ValueError(f"Missing validation replay at {at}: {path}")
        raw = path.read_bytes()
        replay = json.loads(raw)
        if replay["identity"] != expected or replay["validation"]["interactions"] != at:
            raise ValueError(f"Validation replay disagrees with the frozen scope: {path}")
        add(replay["validation"], {"kind": "validation_replay", "name": name, "sha256": sha256(raw).hexdigest()})
    best = min((item["validation"] for item in curve.values()
                if item["validation"]["gradient_steps"] and item["validation"]["mean_cost"] is not None),
               key=lambda item: (F(item["mean_cost"]), item["interactions"]))
    if best != {key: value for key, value in row["best"].items() if key != "path"}:
        raise ValueError(f"Selected checkpoint disagrees with earliest best validation: {row['run_id']}")
    return [curve[at] for at in sorted(curve)]


def verify_trial(row, config, validation_size, job):
    from rl_query.learning.trainer import TrainingOptions

    plan = config["training"]
    seed, hidden, lr = job
    options = asdict(TrainingOptions(**dict(plan["options"], hidden=hidden, lr=lr)))
    provenance = row["provenance"]
    if (row["status"] != "completed" or row["interactions"] < plan["interactions"]
            or row["requested_interactions"] != plan["interactions"] or provenance["seed"] != seed
            or provenance["options"] != options or provenance["hyperparameters"] != options
            or provenance["device"] != plan["device"] or provenance["validation_every"] != plan["validation_every"]
            or provenance["validation_seeds"] != list(plan["validation_seeds"])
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
    unsaved_attempts = {}
    recovery = row.get("recovery_segments", ())
    segments = {segment["run_id"]: segment for segment in recovery}
    if recovery:
        if list(segments) != row["previous_runs"]:
            raise ValueError("Training recovery segments disagree with the declared run lineage")
        parent = None
        for segment in recovery:
            prior = runs / segment["run_id"]
            if (load(prior / "execution.json")["resumed_checkpoint_sha256"] != parent
                    or sha256((prior / "last.pt").read_bytes()).hexdigest() != segment["checkpoint_sha256"]):
                raise ValueError(f"Saved training checkpoint lineage changed: {segment['run_id']}")
            parent = segment["checkpoint_sha256"]
        if load(runs / row["run_id"] / "execution.json")["resumed_checkpoint_sha256"] != parent:
            raise ValueError("Final training run disagrees with the recovered checkpoint lineage")
    for run_id in (*row.get("previous_runs", []), row["run_id"]):
        log = runs / run_id / "episodes.jsonl"
        if run_id in segments:
            segment = segments[run_id]
            raw, prefix = episode_prefix(log, segment["committed_episodes"])
            if sha256(prefix).hexdigest() != segment["episode_prefix_sha256"]:
                raise ValueError(f"Committed training prefix changed: {run_id}")
            tail = raw[len(prefix):]
            complete_tail = tail[:tail.rfind(b"\n") + 1]
            dropped = [json.loads(line) for line in complete_tail.splitlines()]
            unsaved_attempts[run_id] = {
                "episodes": len(dropped), "statuses": dict(Counter(item["status"] for item in dropped)),
                "queries": sum(item["cost"] for item in dropped),
                "unresolved_states": sum(item["unresolved"] for item in dropped),
                "incomplete_log_bytes": len(tail) - len(complete_tail),
            }
        else:
            raw = prefix = log.read_bytes()
        log_hashes[run_id] = sha256(raw).hexdigest()
        for line in prefix.splitlines():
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
            "unresolved_fraction": F(unresolved, len(observations) + row["attempted_queries"]),
            "unsaved_attempts": unsaved_attempts,
            "inference": row["best"]["path"], "last": last.relative_to(EXTENSION).as_posix(),
            "verified_validation_curve": validation_curve(row, config, validation_size, observations)}


def freeze(config):
    from m8_validation import assemble
    from rl_query.tasks.store import read_bank

    plan = config["training"]
    protocol = frozen_evidence("G07", "reference.json")
    winner, grid = winning_grid(plan)
    validation = read_bank(plan["validation_bank"], benchmark_id="general5", expected_split="validation")
    profiles = dict.fromkeys(task.profile_id for task in validation.tasks)
    baseline = assemble(validation, profiles)
    summary = WORK / "validation_baselines.json"
    if summary.exists() and encode(load(summary)) != encode(baseline):
        raise ValueError("Saved baseline summary disagrees with the frozen validation ledgers")
    if not baseline["all_certified"]:
        raise ValueError("Cannot select a baseline without complete frozen validation results")
    selected_baseline = min(baseline["metrics"], key=lambda name: (F(baseline["metrics"][name]["mean_cost"]), name))
    models = []
    for seed in plan["seeds"]:
        job = seed, winner["hidden"], winner["lr"]
        row = load(run_file(*job))
        models.append({"seed": seed, "training": row, "sha256": row["policy_sha256"],
                       **verify_trial(row, config, len(validation.tasks), job)})
    grid_evidence = []
    for item in grid:
        for seed in plan["validation_search"]["seed_subset"]:
            job = seed, item["hidden"], item["lr"]
            row = load(run_file(*job))
            grid_evidence.append({"seed": seed, "training": row, **verify_trial(row, config, len(validation.tasks), job)})
    save(EVIDENCE / "reference.json", {
        "protocol": "conservative-R", "train_bank": plan["train_bank"], "validation_bank": plan["validation_bank"],
        "config_sha256": configuration_hash(CONFIG),
        "source_sha256": source_snapshot(), "g07_source_sha256": protocol["source_sha256"],
        "g07_certification_sha256": protocol["certification_sha256"],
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
    parser.add_argument("action", choices=("smoke", "search", "formal", "pipeline", "freeze", "replay-validation"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--initial-width", type=int, nargs="+", default=[])
    parser.add_argument("--replay-run", nargs="+", default=[])
    args = parser.parse_args()
    config, _, _ = frozen_settings()
    plan = config["training"]
    if args.action == "replay-validation":
        if args.seed is None or not (args.initial_width or args.replay_run):
            parser.error("Replay requires --seed with --initial-width or --replay-run")
        replay_validation(config, args.seed, args.initial_width, plan["validation_search"]["lr"][0], args.replay_run)
        return 0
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
