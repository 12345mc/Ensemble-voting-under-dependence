"""Train, validate, and checkpoint the five formally selected R05 A5-C policies."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
import subprocess
from time import perf_counter

from train_ablation import EVIDENCE, BANKS, RUNS, PilotLearner, PilotSpec, local_path, read_json, verify_validation_shard
from train_coverage import atomic_torch, code_sha, commit_rows, digest, load_bank, save, utc
from r05_training_data import CombinedReplay, run_block, setup_worker
from rl_stage2.data.schedule import TaskSchedule
from rl_stage2.env.cache import AssessmentCache
from filelock import FileLock
import numpy as np
import torch

CONFIG = "configs/n5/formal.json"
RESOURCES = "configs/n5/frozen_resources.json"
EVIDENCE_ROOT = "artifacts/verification/RG05"
SEEDS = (11, 22, 33, 44, 55)


def configuration():
    config = read_json(local_path(CONFIG))
    if any(read_json(local_path(f"docs/gates/RG{stage:02d}.json"))["status"] != "PASS" for stage in range(5)):
        raise ValueError("Formal training requires RG00–RG04")
    selection = read_json(local_path("artifacts/verification/RG04/ablation.json"))
    spec = PilotSpec(**config["model"])
    if (not selection["complete"] or selection["selected"] != config["selected_candidate"]
            or selection["selected_spec"] != spec.resolved() or tuple(config["seeds"]) != SEEDS):
        raise ValueError("Formal configuration differs from the validation-selected A5")
    return config, spec


def trainer_hash():
    hashes = [code_sha(), *(digest(local_path(f"tools/{name}")) for name in (
        "train_n5_final.py", "r05_training_data.py", "train_ablation.py", "build_ablation_data.py"))]
    return sha256("\n".join(hashes).encode("ascii")).hexdigest()


def mixed_update_budget(queries, budget, warmup):
    if queries < warmup:
        return 0
    return min(budget["mixed_updates"], (queries - warmup) * budget["mixed_updates"] // (budget["online_queries"] - warmup))


def gather_wave(pool, snapshot, jobs, *, block_size, version, exploration=0.0):
    pending = [pool.submit(run_block, jobs[start:start + block_size], snapshot, version, exploration)
               for start in range(0, len(jobs), block_size)]
    return [future.result() for future in pending]


class FinalTrial:
    def __init__(self, scope, config, spec, bank, validation, archive):
        self.scope = scope
        self.config = config
        self.spec = spec
        self.seed = scope["seed"]
        self.budget = config["budget"]
        self.rollout = config["rollout"]
        self.root = local_path(f"{RUNS}/{scope['run_id']}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.last = self.root / "last.pt"
        self.ledger = self.root / "episodes.jsonl"
        self.validation = validation
        self.schedule = TaskSchedule(bank, seed=self.seed, variant="coverage")
        self.rng = np.random.default_rng(self.seed ^ 0xA52)
        self.stream = torch.cuda.Stream()
        self.progress = {"queries": 0, "episodes": 0, "wave": 0, "unresolved": 0, "zero": 0, "ledger_bytes": 0,
                         "ledger_sha256": sha256(b"").hexdigest(), "cpu_rollout_seconds": 0.0, "gpu_update_seconds": 0.0,
                         "cpu_validation_seconds": 0.0, "started_utc": utc(), "validation": [], "complete": False}
        self.visits, self.family_visits = Counter(), Counter()
        self.state_time, self.clock = 0.0, perf_counter()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(self.seed)
            self.learner = PilotLearner(spec, "cuda")
            self.torch_rng = torch.get_rng_state()
            self.cuda_rng = torch.cuda.get_rng_state()
            self.replay = CombinedReplay(archive, self.budget["online_queries"] + 9, "cuda")
            self.restore()
        self.stream.synchronize()

    def relative(self, path):
        return path.relative_to(local_path(".")).as_posix()

    def elapsed(self):
        return self.state_time + perf_counter() - self.clock

    def guard_wall(self):
        if self.elapsed() >= self.budget["wall_seconds_per_seed"]:
            raise TimeoutError(f"{self.root.name} exhausted its registered wall time")

    def restore(self):
        if not self.last.is_file():
            if self.ledger.exists() and self.ledger.stat().st_size:
                raise ValueError("A preexisting nonempty ledger has no matching R05 checkpoint")
            return
        restored = torch.load(self.last, map_location="cpu", weights_only=True)
        if restored["kind"] != "rl2-r05-training" or restored["scope"] != self.scope:
            raise ValueError("R05 checkpoint scope or code identity changed")
        self.learner.load_state_dict(restored["learner"])
        self.replay.restore_online(restored["online_replay"])
        self.schedule.load_state_dict(restored["schedule"])
        self.rng.bit_generator.state = restored["rng"]
        self.torch_rng, self.cuda_rng = restored["torch_rng"], restored["cuda_rng"]
        self.progress = restored["progress"]
        self.visits.update(restored["visits"])
        self.family_visits.update(restored["family_visits"])
        self.state_time, self.clock = restored["elapsed_seconds"], perf_counter()
        committed = self.progress["ledger_bytes"]
        if self.ledger.is_file():
            with self.ledger.open("r+b") as stream:
                prefix = stream.read(committed)
                if len(prefix) != committed or sha256(prefix).hexdigest() != self.progress["ledger_sha256"]:
                    raise ValueError("R05 committed episode ledger prefix changed")
                stream.truncate(committed)
        elif committed:
            raise ValueError("R05 committed ledger is missing")
        if self.replay.size - self.replay.offline != self.progress["queries"]:
            raise ValueError("R05 restored replay and query counts disagree")

    def snapshot(self):
        self.stream.synchronize()
        atomic_torch(self.last, {"kind": "rl2-r05-training", "scope": self.scope, "elapsed_seconds": self.elapsed(),
                                "progress": self.progress, "visits": dict(self.visits), "family_visits": dict(self.family_visits),
                                "learner": self.learner.state_dict(), "online_replay": self.replay.online_state(),
                                "schedule": self.schedule.state_dict(), "rng": self.rng.bit_generator.state,
                                "torch_rng": self.torch_rng, "cuda_rng": self.cuda_rng})
        return self.write_status()

    def write_status(self):
        status = {"scope": self.scope, **self.progress, "gradient_updates": self.learner.steps,
                  "unique_tasks": len(self.visits), "family_episodes": dict(self.family_visits),
                  "elapsed_seconds": self.elapsed(), "last_update_utc": utc(), "last": self.relative(self.last)}
        if self.progress["complete"]:
            status["last_sha256"] = digest(self.last)
        save(self.root / "status.json", status)
        return status

    def weights(self):
        return {name: tensor.detach().cpu() for name, tensor in self.learner.online.state_dict().items()}

    @staticmethod
    def serialize(weights):
        buffer = BytesIO()
        torch.save(weights, buffer)
        return buffer.getvalue()

    def update_to(self, end, *, mixed):
        limit = self.config["replay"]["update_block"]
        while self.learner.steps < end:
            self.guard_wall()
            start = perf_counter()
            for batch in self.replay.batches(self.rng, min(limit, end - self.learner.steps), mixed=mixed):
                loss = self.learner.update(batch)
            self.stream.synchronize()
            self.progress["gpu_update_seconds"] += perf_counter() - start
            if not mixed:
                self.snapshot()
                if self.learner.steps % 2500 == 0 or self.scope["smoke"]:
                    print(f"{self.root.name}: offline {self.learner.steps}/{end} updates, loss {float(loss):.6f}", flush=True)

    def train_wave(self, pool, checkpoint, stream):
        self.guard_wall()
        n = self.progress["queries"]
        jobs = self.schedule.next(min(self.rollout["tasks_per_wave"], max(1, (checkpoint - n) // 10)))
        exploration = 1 - 0.95 * min(1.0, n / self.rollout["exploration_queries"])
        self.progress["wave"] += 1
        version = (self.seed, "train", self.progress["wave"])
        start = perf_counter()
        results = gather_wave(pool, self.serialize(self.weights()), jobs, block_size=self.rollout["tasks_per_block"],
                              version=version, exploration=exploration)
        self.progress["cpu_rollout_seconds"] += perf_counter() - start
        rows = [row for block, _ in results for row in block]
        added = sum(row["cost"] for row in rows)
        for (index, seed), row in zip(jobs, rows, strict=True):
            task = self.schedule.bank.tasks[index]
            if (row["index"], row["id"], row["seed"], row["policy_version"]) != (index, task.task_id, seed, version):
                raise ValueError("R05 work returned a different task or policy version")
            self.visits[row["id"]] += 1
            self.family_visits[row["family"]] += 1
            row["epoch"] = self.schedule.epoch
        for _, replay in results:
            self.replay.extend(replay)
        self.progress["queries"] += added
        self.progress["episodes"] += len(rows)
        self.progress["zero"] += sum(not row["cost"] for row in rows)
        self.progress["unresolved"] += sum(row["unresolved"] for row in rows)
        if self.replay.size - self.replay.offline != self.progress["queries"]:
            raise ValueError("Online accepted queries and replay transitions disagree")
        target = mixed_update_budget(min(checkpoint, self.progress["queries"]), self.budget,
                                     self.config["replay"]["warmup_queries"])
        self.update_to(self.budget["offline_updates"] + target, mixed=True)
        rows[-1]["accounting"] = {"queries": self.progress["queries"], "updates": self.learner.steps,
                                  "coverage": len(self.visits), "exploration": exploration}
        self.progress["ledger_bytes"] = commit_rows(stream, rows)
        self.progress["ledger_sha256"] = digest(self.ledger)
        self.snapshot()
        if self.progress["wave"] % 5 == 0 or self.progress["queries"] >= checkpoint:
            print(f"{self.root.name}: {self.progress['queries']} queries, {self.learner.steps} updates, "
                  f"{len(self.visits)} tasks, {self.elapsed():.1f}s", flush=True)

    def validate(self, pool, milestone):
        path = self.root / f"validation-{milestone}.json"
        inference = self.root / f"policy-{milestone}.pt"
        weights = self.weights()
        if not inference.is_file():
            atomic_torch(inference, {"kind": "rl2-r05-inference", "scope": self.scope, "options": asdict(self.spec),
                                     "queries": self.progress["queries"], "updates": self.learner.steps, "online": weights})
        else:
            state = torch.load(inference, map_location="cpu", weights_only=True)
            if (state["scope"] != self.scope or state["queries"] != self.progress["queries"]
                    or state["updates"] != self.learner.steps):
                raise ValueError("R05 validation would mix different checkpoints")
            torch.testing.assert_close(state["online"], weights, atol=0, rtol=0)
        checksum = digest(inference)
        draft = read_json(path) if path.is_file() else {"bank": self.validation["dataset_id"], "hash": checksum, "rows": []}
        if (draft["bank"], draft["hash"]) != (self.validation["dataset_id"], checksum):
            raise ValueError("R05 validation draft lost its frozen identity")
        verify_validation_shard(draft, self.validation)
        payload = self.serialize(weights)
        start = perf_counter()
        total = len(self.validation["tasks"])
        for offset in range(len(draft["rows"]), total, self.rollout["tasks_per_wave"]):
            self.guard_wall()
            jobs = [(i, 9181) for i in range(offset, min(total, offset + self.rollout["tasks_per_wave"]))]
            results = gather_wave(pool, payload, jobs, block_size=self.rollout["tasks_per_block"],
                                  version=(self.seed, "validation", milestone))
            for rows, replay in results:
                if replay is not None:
                    raise ValueError("Validation observations cannot enter train replay")
                draft["rows"].extend(rows)
            verify_validation_shard(draft, self.validation)
            save(path, draft)
        weights_total = sum(Fraction(row["weight"]) for row in self.validation["tasks"])
        mean = verify_validation_shard(draft, self.validation) / weights_total
        draft.update(cost=str(mean), complete=True, certified=total)
        save(path, draft)
        self.progress["cpu_validation_seconds"] += perf_counter() - start
        self.progress["validation"].append({"checkpoint": milestone, "queries": self.progress["queries"],
                                            "updates": self.learner.steps, "cost": str(mean), "certified": total,
                                            "model": self.relative(inference), "model_sha256": checksum,
                                            "validation": self.relative(path), "validation_sha256": digest(path)})
        self.snapshot()
        print(f"{self.root.name}: checkpoint {milestone}, certified {total}, mean {mean}", flush=True)

    def run(self, train_pool, validation_pool):
        with torch.cuda.stream(self.stream):
            if self.progress["complete"]:
                status_path = self.root / "status.json"
                if status_path.is_file():
                    status = read_json(status_path)
                    if status["complete"]:
                        if digest(self.last) != status["last_sha256"] or status["scope"] != self.scope:
                            raise ValueError("Completed R05 status or checkpoint changed")
                        return status
                return self.write_status()
            self.update_to(self.budget["offline_updates"], mixed=False)
            with self.ledger.open("ab") as ledger:
                for checkpoint in self.budget["validation_checkpoints"][len(self.progress["validation"]):]:
                    while self.progress["queries"] < checkpoint:
                        self.train_wave(train_pool, checkpoint, ledger)
                    self.validate(validation_pool, checkpoint)
            if not self.scope["smoke"] and len(self.visits) != len(self.schedule.bank.tasks):
                raise ValueError("Formal R05 seed did not cover every frozen training task")
            if self.learner.steps != self.budget["offline_updates"] + self.budget["mixed_updates"]:
                raise ValueError("Formal R05 seed did not complete the registered updates")
            self.progress["selected"] = min(self.progress["validation"], key=lambda row: (Fraction(row["cost"]), row["checkpoint"]))
            self.progress.update(complete=True, finished_utc=utc())
            return self.snapshot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="exercise both streams, resume and full train/validation isolation on tiny budgets")
    args = parser.parse_args()
    config, spec = configuration()
    bank = load_bank("train")
    validation = read_json(local_path(RESOURCES))["validation_index"]
    if len(bank.tasks) != 1536 or len(validation["tasks"]) != 384 or validation["dataset_id"] != BANKS["validation"]:
        raise ValueError("Frozen R05 train or validation bank changed")
    seeds = SEEDS
    if args.smoke:
        seeds = SEEDS[:2]
        config["budget"].update(offline_updates=20, mixed_updates=20, online_queries=96,
                                validation_checkpoints=[96], wall_seconds_per_seed=300)
        config["rollout"].update(train_workers=4, validation_workers=2, tasks_per_wave=16, tasks_per_block=4)
        config["replay"].update(warmup_queries=64)
        validation["tasks"] = validation["tasks"][:8]
    archive = read_json(local_path(EVIDENCE))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    runtime = {"device": "cuda", "model": torch.cuda.get_device_name(), "torch": str(torch.__version__),
               "cuda": torch.version.cuda, "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                                                 "--format=csv,noheader"], text=True).strip()}
    input_hash = trainer_hash()
    config_hash = digest(local_path(CONFIG))
    prefix = "r05-smoke" if args.smoke else "r05-final"
    workers = config["rollout"]
    results = []
    for split in ("train", "validation"):
        AssessmentCache(split).database.close()
    with FileLock(local_path(f"{RUNS}/r05-trainer.lock"), timeout=0), ThreadPoolExecutor(max_workers=workers["parallel_seeds"]) as runs, \
            ProcessPoolExecutor(max_workers=workers["train_workers"], mp_context=get_context("spawn"), initializer=setup_worker,
                                initargs=("train", asdict(spec))) as train_pool, \
            ProcessPoolExecutor(max_workers=workers["validation_workers"], mp_context=get_context("spawn"), initializer=setup_worker,
                                initargs=("validation", asdict(spec))) as validation_pool:
        for offset in range(0, len(seeds), workers["parallel_seeds"]):
            trials = []
            for seed in seeds[offset:offset + workers["parallel_seeds"]]:
                scope = {"kind": "rl2-r05", "phase": "R05", "protocol": "A5-C", "protocol_id": config["protocol_id"],
                         "banks": BANKS, "seed": seed, "smoke": args.smoke, "run_id": f"{prefix}-{seed}", "model": spec.resolved(),
                         "configuration_sha256": config_hash, "trainer_sha256": input_hash, "archive_id": archive["archive_id"],
                         "runtime": runtime, "budget": config["budget"], "rollout": workers, "replay": config["replay"]}
                trials.append(FinalTrial(scope, config, spec, bank, validation, archive))
            pending = [runs.submit(trial.run, train_pool, validation_pool) for trial in trials]
            results.extend(future.result() for future in pending)
            save(f"{EVIDENCE_ROOT}/{'smoke' if args.smoke else 'training'}.json", {"complete": len(results) == len(seeds),
                 "phase": "R05", "seeds": list(seeds), "trainer_sha256": input_hash, "trials": results})


if __name__ == "__main__":
    main()
