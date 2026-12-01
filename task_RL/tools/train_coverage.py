"""Run one bounded five-model R02 training trial and verify its checkpoints."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from filelock import FileLock
from audit_inputs import save
from rl_stage2.adapters.legacy import BANKS, CERTIFICATION, EPSILON, ROOT, digest, load_bank, local_path, read_json
from rl_stage2.data.schedule import TaskSchedule
from rl_stage2.env.workers import RolloutWaves
from rl_stage2.learning.batches import BatchGather, ColumnReplay
from rl_stage2.learning.learner import Learner

CONFIG = "configs/n5/coverage.json"
RESOURCES = "configs/n5/frozen_resources.json"
RUNTIME_PROFILE = "configs/performance/r02_resources.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_torch(path, payload):
    target = local_path(path)
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            torch.save(payload, stream)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def code_sha():
    inputs = [Path(__file__), *local_path("rl_stage2").rglob("*.py")]
    combined = hashlib.sha256()
    for path in sorted(inputs):
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        combined.update(path.relative_to(ROOT).as_posix().encode("utf-8") + b"\0" + raw + b"\0")
    return combined.hexdigest()


def scope_for(config, profile, runtime, variant, seed, *, smoke):
    source = read_json(local_path(RESOURCES))
    if source["architecture_sha256"] != digest(local_path("ARCHITECTURE.md")):
        raise ValueError("Regenerate the approved resource index for the current architecture")
    return {"schema_version": 1, "stage": "RL2", "phase": "R02-smoke" if smoke else "R02", "protocol_id": config["protocol_id"],
            "protocol": config["protocol"], "n": 5, "seed": seed, "variant": variant, "parent_checkpoint": None,
            "legacy_roots": source["old_roots"], "new_code_sha256": code_sha(), "config_sha256": digest(local_path(CONFIG)),
            "architecture_sha256": source["architecture_sha256"], "resource_index_sha256": digest(local_path(RESOURCES)),
            "performance_selection_sha256": digest(local_path("configs/performance/profile.json")), "banks": BANKS,
            "resource_profile": runtime,
            "certification": {"profile": "general", "epsilon": str(EPSILON), "budget": CERTIFICATION,
                              "legacy_source_sha256": source["legacy_source_sha256"]},
            "model": config["model"], "feature_schema": config["feature_schema"], "reward_schema": config["reward_schema"],
            "replay": config["replay"], "budget": config["budget"], "learner": config["learner"],
            "device": profile["online"]["device"], "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                               "--format=csv,noheader"], text=True).strip()}


def commit_rows(log, items):
    for item in items:
        log.write((json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii"))
    log.flush()
    os.fsync(log.fileno())
    return log.tell()


def proof_rows(path, length):
    with path.open("rb") as stream:
        raw = stream.read(length)
    if len(raw) != length or (raw and not raw.endswith(b"\n")):
        raise ValueError(f"Committed ledger prefix is unavailable: {path}")
    return (json.loads(raw_row) for raw_row in raw.splitlines())


class Trial:
    def __init__(self, root, scope, config, runtime, bank, validation, *, smoke):
        self.root = root
        self.scope = scope
        self.config = config
        self.fit = config["learner"]
        self.batch = config["replay"]["batch"]
        self.warm = config["replay"]["warmup"]
        self.budget = config["budget"]
        self.device = scope["device"]
        self.workers = runtime["cpu_workers"] if not smoke else 1
        self.actor_batch = runtime["public_actor_batch"] if not smoke else 2
        self.validation = validation
        self.validation_limit = 4 if smoke else len(validation["tasks"])
        self.schedule = TaskSchedule(bank, seed=scope["seed"], variant=scope["variant"])
        self.rng = np.random.default_rng(scope["seed"] ^ 0xA52)
        self.learner = Learner(None, self.device, lr=self.fit["lr"], target_sync=self.fit["target_sync"])
        self.replay = ColumnReplay(config["replay"]["capacity"])
        self.storage = None
        self.visits = Counter()
        self.families = Counter()
        self.queries = self.episodes = self.zero = self.wave = self.unresolved = 0
        self.seconds = 0.0
        self.checkpoints = []
        self.ledger_sizes = {}
        self.finished = False
        self.started = utc()
        self.clock = perf_counter()
        self.last = root / "last.pt"

    def elapsed(self):
        return self.seconds + perf_counter() - self.clock

    def restore(self):
        if not self.last.is_file():
            return
        state = torch.load(self.last, map_location="cpu", weights_only=True)
        if state["scope"] != self.scope or state["kind"] != "rl2-training":
            raise ValueError("Training checkpoint has a different protocol, model, code or dataset")
        self.learner.load_state_dict(state["learner"])
        self.replay = ColumnReplay.from_state_dict(state["replay"])
        self.schedule.load_state_dict(state["schedule"])
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device=self.device)
        for name in ("queries", "episodes", "zero", "wave", "unresolved", "seconds", "checkpoints", "ledger_sizes",
                     "started", "finished"):
            setattr(self, name, state[name])
        self.visits = Counter(state["visits"])
        self.families = Counter(state["families"])
        self.restore_extras(state.get("trial_extras", {}))
        self.clock = perf_counter()

    def snapshot(self):
        state = {name: getattr(self, name) for name in (
            "scope", "queries", "episodes", "zero", "wave", "unresolved", "checkpoints", "ledger_sizes",
            "started", "finished")}
        state.update(kind="rl2-training", visits=dict(self.visits), families=dict(self.families),
                     seconds=self.elapsed(), learner=self.learner.state_dict(), replay=self.replay.state_dict(),
                     schedule=self.schedule.state_dict(), rng=self.rng.bit_generator.state,
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.device),
                     trial_extras=self.snapshot_extras())
        atomic_torch(self.last, state)
        self.status()

    def status(self):
        save(self.root / "status.json", {"scope": self.scope, "run_id": self.root.name, "status": "completed" if self.finished else "running",
                                        "queries": self.queries, "episodes": self.episodes, "zero_cost": self.zero,
                                        "gradient_updates": self.learner.steps, "unique_tasks": len(self.visits),
                                        "family_episodes": self.families, "unresolved": self.unresolved,
                                        "elapsed_seconds": self.elapsed(), "started_utc": self.started,
                                        "last_update_utc": utc(), "checkpoints": self.checkpoints})

    def update_target(self, queries):
        tick = self.fit["update_every"]
        goal = (queries // tick - (self.warm + tick - 1) // tick + 1) * self.fit["updates_per_interval"]
        return min(self.budget["updates"], max(0, goal))

    def restore_extras(self, extras):
        if extras:
            raise ValueError("Unexpected extra training state")

    def snapshot_extras(self):
        return {}

    def update_until(self, target):
        if self.storage is None:
            self.storage = BatchGather(self.replay, self.batch, self.device)
        loss = None
        while self.learner.steps < target:
            positions = self.rng.choice(len(self.replay), self.batch, replace=False)
            loss = self.learner.update(self.storage.gather(positions))
        torch.cuda.synchronize()
        return loss

    def handle_wave(self, workers, milestone, ledger):
        count = min(workers.max_tasks, max(1, (milestone - self.queries) // 10))
        jobs = self.schedule.next(count)
        exploration = 1 - 0.95 * min(1.0, self.queries / self.config["exploration_steps"])
        self.wave += 1
        start = perf_counter()
        episodes = workers.run(self.learner.online, "train", jobs, version=self.wave, exploration=exploration)
        rollout_seconds = perf_counter() - start
        rows = []
        for (index, seed), episode in zip(jobs, episodes, strict=True):
            task = self.schedule.bank.tasks[index]
            if episode.task != task.task_id or not 0 <= len(episode.queries) <= 10:
                raise ValueError("Rollout result diverged from the scheduled task")
            self.visits[episode.task] += 1
            self.families[episode.family] += 1
            self.queries += len(episode.queries)
            self.unresolved += episode.unresolved
            self.episodes += 1
            self.zero += not episode.queries
            rows.append({"task": episode.task, "index": index, "seed": seed, "family": episode.family,
                         "profile": episode.profile, "status": "certified", "epoch": self.schedule.epoch,
                         "queries": episode.queries, "actual_queries": len(episode.queries),
                         "unresolved": episode.unresolved, "wave": self.wave, "proof_ref": episode.proof_ref})
        self.replay.extend([row for episode in episodes for row in episode.transitions])
        before = self.learner.steps
        start = perf_counter()
        loss = None
        if len(self.replay) >= max(self.batch, self.warm):
            loss = self.update_until(self.update_target(min(milestone, self.queries)))
        seconds = perf_counter() - start
        rows[-1]["wave_accounting"] = {"queries": self.queries, "updates": self.learner.steps,
                                       "updates_this_wave": self.learner.steps - before, "rollout_seconds": rollout_seconds,
                                       "learner_seconds": seconds, "unique_tasks": len(self.visits),
                                       "exploration": exploration, "cpu_policy_version": self.wave,
                                       "last_loss": float(loss) if loss is not None else None}
        self.ledger_sizes[Path(ledger.name).name] = commit_rows(ledger, rows)
        self.snapshot()
        if self.wave % 10 == 0 or self.queries >= milestone or len(self.visits) == len(self.schedule.bank.tasks):
            print(f"{self.root.name} wave {self.wave}: queries {self.queries}, updates {self.learner.steps}, "
                  f"unique tasks {len(self.visits)}, elapsed {self.elapsed():.1f}s", flush=True)

    def evaluate(self, workers, milestone):
        validation_path = self.root / f"validation-{milestone}.json"
        inference = self.root / f"policy-{milestone}.pt"
        relative = inference.relative_to(ROOT).as_posix()
        if not inference.is_file():
            atomic_torch(inference, {"kind": "rl2-inference", "scope": self.scope, "queries": self.queries,
                                     "updates": self.learner.steps, "online": self.learner.online.state_dict()})
        checksum = digest(inference)
        draft = read_json(validation_path) if validation_path.is_file() else {
            "schema_version": 1, "hash": checksum, "rows": [], "complete": False, "bank": self.validation["dataset_id"]}
        if draft["hash"] != checksum or draft["bank"] != self.validation["dataset_id"]:
            raise ValueError("Validation belongs to a different model or bank")
        started = perf_counter()
        total = self.validation_limit
        while len(draft["rows"]) < total:
            if self.elapsed() >= self.budget["wall_seconds"]:
                return False
            self.wave += 1
            offset = len(draft["rows"])
            indices = range(offset, min(offset + workers.max_tasks, total))
            episodes = workers.run(self.learner.online, "validation", [(i, 9181) for i in indices], version=self.wave)
            for i, episode in zip(indices, episodes, strict=True):
                if episode.task != self.validation["tasks"][i]["id"]:
                    raise ValueError("Validation result arrived out of order")
                draft["rows"].append({"index": i, "id": episode.task, "status": "certified",
                                      "cost": episode.cost, "unresolved": episode.unresolved, "proof_ref": episode.proof_ref})
            save(validation_path, draft)
        weights = [Fraction(task["weight"]) for task in self.validation["tasks"][:total]]
        mean = sum(row["cost"] * w for row, w in zip(draft["rows"], weights, strict=True)) / sum(weights)
        draft.update(complete=True, cost=str(mean), certified=total, last_attempt_seconds=perf_counter() - started)
        save(validation_path, draft)
        self.checkpoints.append({"budget": milestone, "queries": self.queries, "updates": self.learner.steps,
                                 "cost": str(mean), "certified": total, "model": relative, "hash": checksum,
                                 "validation": validation_path.relative_to(ROOT).as_posix(),
                                 "validation_sha256": digest(validation_path), "unique_tasks": len(self.visits),
                                 "elapsed_seconds": self.elapsed()})
        print(f"{self.root.name} {milestone}: certified {total}, mean {mean}, "
              f"{self.learner.steps} updates, unique {len(self.visits)}", flush=True)
        self.snapshot()
        return True

    def run(self):
        parent = digest(self.last) if self.last.is_file() else None
        self.restore()
        if self.finished:
            print(f"{self.root.name} already complete", flush=True)
            return
        attempt = uuid4().hex
        ledger_path = self.root / f"attempt-{attempt}.jsonl"
        save(self.root / f"attempt-{attempt}.json",
             {"run_id": self.root.name, "started_utc": utc(), "parent_checkpoint_sha256": parent, "scope": self.scope})
        self.snapshot()
        tasks_per_worker = self.actor_batch
        with ledger_path.open("xb") as ledger:
            for milestone in self.budget["checkpoints"][len(self.checkpoints):]:
                if self.queries < milestone:
                    with RolloutWaves(self.workers, tasks_per_worker=tasks_per_worker) as workers:
                        while self.queries < milestone and self.elapsed() < self.budget["wall_seconds"]:
                            self.handle_wave(workers, milestone, ledger)
                if self.queries < milestone:
                    raise TimeoutError(f"{self.root.name} exhausted its wall budget at {self.queries} queries")
                with RolloutWaves(self.workers, tasks_per_worker=tasks_per_worker, split="validation") as evaluator:
                    if not self.evaluate(evaluator, milestone):
                        raise TimeoutError(f"{self.root.name} exhausted its wall budget during validation")
        if self.scope["variant"] == "coverage" and self.validation_limit > 4 and len(self.visits) != len(self.schedule.bank.tasks):
            raise ValueError("Coverage candidate did not visit every frozen training task")
        self.finished = True
        self.snapshot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("coverage", "replacement"), required=True)
    parser.add_argument("--seed", choices=(11, 22), type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if read_json(local_path("docs/gates/RG01.json"))["status"] != "PASS":
        raise ValueError("R02 requires RG01=PASS")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    config = read_json(local_path(CONFIG))
    profile = read_json(local_path("configs/performance/profile.json"))
    required_keys = {"protocol_id", "protocol", "stage", "seeds", "variants", "model", "feature_schema",
                     "reward_schema", "replay", "learner", "budget", "exploration_steps", "checkpoint_waves"}
    if (set(config) != required_keys or config["protocol_id"] != "RL2-20261130" or config["protocol"] != "A5-C"
            or config["stage"] != "R02" or args.seed not in config["seeds"] or args.variant not in config["variants"]
            or config["model"] != {"name": "graph", "n": 5, "width": 32, "layers": 2}):
        raise ValueError("R02 configuration does not match the frozen GraphNet experiment")
    if profile["online"] != {"device": "cuda", "replay_path": "pinned-cuda", "batch": 128, "update_to_data": 1}:
        raise ValueError("Obtain a complete R01 online profile before R02")
    if args.smoke:
        config.update(replay=dict(config["replay"], warmup=8, batch=8, capacity=256),
                      budget={"checkpoints": [24], "updates": 24, "wall_seconds": 180})
        runtime = {"cpu_workers": 1, "public_actor_batch": 2}
    else:
        runtime = read_json(local_path(RUNTIME_PROFILE))
        if (runtime["protocol_id"] != config["protocol_id"] or runtime["gpu_batch"] != config["replay"]["batch"]
                or runtime["utd"] != 1 or runtime["max_cpu_waves_in_flight"] != 1
                or runtime["profile_sha256"] != digest(local_path("artifacts/verification/RG02/resources.json"))):
            raise ValueError("Run the approved resource probe before launching R02")
    scope = scope_for(config, profile, runtime, args.variant, args.seed, smoke=args.smoke)
    bank = load_bank("train")
    validation = read_json(local_path(RESOURCES))["validation_index"]
    if validation["dataset_id"] != BANKS["validation"] or len(validation["tasks"]) != 384:
        raise ValueError("Validation cost index disagrees with the approved bank")
    name = f"r02-{'smoke-resource-' if args.smoke else ''}{args.variant}-{args.seed}"
    root = local_path(f"artifacts/runs/n5/A5-C/{name}")
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "run.lock", timeout=0):
        Trial(root, scope, config, runtime, bank, validation, smoke=args.smoke).run()


if __name__ == "__main__":
    main()
