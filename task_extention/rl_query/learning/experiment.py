"""Train from a train bank and select checkpoints using validation episodes."""

from collections import Counter
from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from ..env import PublicPlanningService
from ..experiments.benchmark import source_snapshot
from ..experiments.evidence import encode
from ..experiments.runner import EpisodeRunner
from ..solver.certification import Certifier
from .trainer import DoubleDQNTrainer, TrainingOptions


EXTENSION = Path(__file__).resolve().parents[2]
TRAINING_RUNS = EXTENSION / "artifacts/training"


def validate(runner, bank, trainer, seeds):
    weighted_cost = F(0)
    statuses = Counter()
    unresolved = 0
    actual_queries = 0
    seconds = 0.0
    hits = runner.planning.assess.cache_info().hits
    for seed in seeds:
        policy = trainer.policy()
        for task, weight in zip(bank.tasks, bank.probabilities, strict=True):
            episode = runner.run(task, policy, seed=seed)
            statuses[episode.status] += 1
            weighted_cost += weight * episode.cost
            actual_queries += episode.cost
            unresolved += episode.unresolved_count
            seconds += episode.seconds
    total = len(bank.tasks) * len(seeds)
    mean = weighted_cost / len(seeds) if statuses["certified"] == total else None
    return {"mean_cost": mean, "statuses": dict(statuses), "episodes": total, "actual_queries": actual_queries,
            "unresolved_states": unresolved, "seconds": seconds,
            "assessment_cache_hits": runner.planning.assess.cache_info().hits - hits}


def train(benchmark, training, validation, *, seed, interactions, validation_every, device="cpu", mode="exact",
          certification=None, options=None, validation_seeds=(9181, 9182), resume=None, runtime_budget=None):
    if (training.split, validation.split) != ("train", "validation"):
        raise ValueError("Training requires train and validation banks")
    if any(type(value) is not int or value <= 0 for value in (interactions, validation_every)):
        raise ValueError("Training and validation intervals must be positive integers")
    if not validation_seeds or training.dataset_id == validation.dataset_id:
        raise ValueError("Validation requires its own bank ID and at least one seed")
    if runtime_budget is not None and runtime_budget <= 0:
        raise ValueError("Runtime budget must be positive")
    benchmark.validate(training)
    benchmark.validate(validation)
    if device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "cpu":
        torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = benchmark.spec()
    options = options or TrainingOptions()
    provenance = {
        "benchmark": spec.benchmark_id, "benchmark_version": spec.version,
        "training_bank": training.dataset_id, "validation_bank": validation.dataset_id,
        "certificate_profile": spec.certificate_profile, "epsilon": str(spec.epsilon),
        "mode": mode, "certification": dict(certification or {}), "source_sha256": source_snapshot(),
        "validation_every": validation_every, "validation_seeds": tuple(validation_seeds),
        "hyperparameters": asdict(options), "seed": seed,
    }
    provenance["config_sha256"] = sha256(encode(provenance)).hexdigest()
    trainer = DoubleDQNTrainer(spec.n, options, seed=seed, device=device,
                               provenance=provenance)
    if resume is not None:
        trainer.restore(resume)
    run_id = f"{spec.benchmark_id}-{seed}-{uuid4().hex}"
    directory = TRAINING_RUNS / run_id
    if directory.resolve() != directory:
        raise ValueError("Training path escaped through a link")
    directory.mkdir(parents=True)
    (directory / "provenance.json").write_bytes(encode(trainer.provenance))
    (directory / "execution.json").write_bytes(encode({
        "requested_interactions": interactions, "runtime_budget_seconds": runtime_budget,
        "resumed_checkpoint_sha256": sha256(Path(resume).read_bytes()).hexdigest() if resume else None,
    }))
    runner = EpisodeRunner(PublicPlanningService(Certifier(profile=spec.certificate_profile,
                                                          **(certification or {})), spec.epsilon), mode=mode)
    validation_runner = EpisodeRunner(PublicPlanningService(Certifier(profile=spec.certificate_profile,
                                                                     **(certification or {})), spec.epsilon),
                                      mode=mode)
    weights = np.array([float(weight) for weight in training.probabilities])
    attempts = Counter()
    unresolved = 0
    history = []
    start = perf_counter()
    last_checkpoint = directory / "last.pt"

    def check_validation():
        outcome = validate(validation_runner, validation, trainer, validation_seeds)
        row = {"interactions": trainer.interactions, "gradient_steps": trainer.gradient_steps, **outcome}
        history.append(row)
        cost = row["mean_cost"]
        if (trainer.gradient_steps and cost is not None
                and (trainer.best is None or cost < trainer.best["mean_cost"])):
            path = directory / "best.pt"
            trainer.best = {**row, "path": path.relative_to(EXTENSION).as_posix()}
            trainer.save_policy(path)
        trainer.next_validation = (trainer.interactions // validation_every + 1) * validation_every
        trainer.save(last_checkpoint)
        print(f"{spec.benchmark_id} seed={seed} queries={trainer.interactions} "
              f"updates={trainer.gradient_steps} validation={cost}", flush=True)

    if trainer.next_validation == 0:
        check_validation()
    with (directory / "episodes.jsonl").open("xb") as log:
        max_episodes = trainer.episodes + max(500, 10 * max(0, interactions - trainer.interactions))
        while trainer.interactions < interactions and trainer.episodes < max_episodes:
            if runtime_budget is not None and perf_counter() - start >= runtime_budget:
                break
            index = int(trainer.rng.choice(len(weights), p=weights))
            episode_seed = int(trainer.rng.integers(0, 2**63))
            episode = runner.run(training.tasks[index], trainer.policy(training=True), seed=episode_seed)
            losses = trainer.observe_episode(episode)
            attempts[episode.status] += 1
            unresolved += episode.unresolved_count
            log.write(encode({"task": episode.task_id, "seed": episode_seed, "status": episode.status,
                              "failure": episode.failure_detail, "cost": episode.cost,
                              "unresolved": episode.unresolved_count, "interactions": trainer.interactions,
                              "attempted_queries": trainer.attempted_queries, "gradients": trainer.gradient_steps,
                              "episode_seconds": episode.seconds,
                              "mean_loss": float(np.mean(losses)) if losses else None}))
            if trainer.interactions >= trainer.next_validation:
                log.flush()
                check_validation()
    if trainer.interactions >= interactions and (not history or history[-1]["interactions"] != trainer.interactions):
        check_validation()
    trainer.save(last_checkpoint)
    status = "completed" if trainer.interactions >= interactions and trainer.best is not None else "blocked"
    summary = {
        "run_id": run_id, "status": status, "requested_interactions": interactions,
        "interactions": trainer.interactions, "attempted_queries":
        trainer.attempted_queries, "episodes": trainer.episodes, "gradient_steps": trainer.gradient_steps,
        "attempt_statuses": dict(attempts), "best": trainer.best, "validation": history,
        "unresolved_states": unresolved, "assessment_cache": runner.planning.assess.cache_info()._asdict(),
        "seconds": perf_counter() - start,
        "checkpoint_sha256": sha256(last_checkpoint.read_bytes()).hexdigest(),
        "policy_sha256": sha256((EXTENSION / trainer.best["path"]).read_bytes()).hexdigest() if trainer.best else None,
        "provenance": trainer.provenance,
    }
    (directory / "summary.json").write_bytes(encode(summary))
    return summary
