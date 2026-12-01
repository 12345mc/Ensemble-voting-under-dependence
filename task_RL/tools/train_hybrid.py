"""Pretrain on verified public records, then run a matched hybrid RL trial."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_coverage import CONFIG as COVERAGE_CONFIG, RUNTIME_PROFILE, Trial, scope_for
from verify_offline import read_arrays
from rl_stage2.adapters.legacy import BANKS, digest, load_bank, local_path, read_json
from rl_stage2.env.workers import RolloutWaves
from rl_stage2.learning.batches import ColumnReplay
from rl_stage2.learning.hybrid import MixedReplay, new_counts

from filelock import FileLock
import torch

CONFIG = "configs/n5/hybrid.json"
OFFLINE = "artifacts/verification/RG03/offline.json"
VERIFIED = "artifacts/verification/RG03/replayed.json"


class HybridTrial(Trial):
    def __init__(self, root, scope, config, runtime, bank, validation, offline, hybrid):
        super().__init__(root, scope, config, runtime, bank, validation, smoke=False)
        self.offline_updates = hybrid["offline_updates"]
        self.mixer = MixedReplay(offline, self.batch, self.device, balanced=scope["strategy"] == "stratified")
        self.sample_counts = new_counts()
        self.update_seconds = {"offline": 0.0, "mixed": 0.0}

    def restore_extras(self, extras):
        self.sample_counts = {source: Counter(entries) for source, entries in extras["sample_counts"].items()}
        self.update_seconds = dict(extras["update_seconds"])

    def snapshot_extras(self):
        return {"sample_counts": {key: dict(values) for key, values in self.sample_counts.items()},
                "update_seconds": self.update_seconds}

    def update_target(self, queries):
        return min(self.budget["updates"], self.offline_updates + super().update_target(queries))

    def update_until(self, target):
        offline = self.learner.steps < self.offline_updates
        mode = "offline" if offline else "mixed"
        if not offline:
            self.mixer.update_online(self.replay)
        start = perf_counter()
        loss = None
        while self.learner.steps < target:
            sample = (self.mixer.sample_offline(self.rng, self.sample_counts) if offline
                      else self.mixer.sample_mixed(self.rng, self.sample_counts))
            loss = self.learner.update(sample)
        torch.cuda.synchronize()
        self.update_seconds[mode] += perf_counter() - start
        return loss

    def run(self):
        self.restore()
        if self.finished:
            print(f"{self.root.name} already complete", flush=True)
            return
        if self.learner.steps < self.offline_updates:
            while self.learner.steps < self.offline_updates:
                if self.elapsed() >= self.budget["wall_seconds"]:
                    raise TimeoutError("R03 pilot exhausted its wall cap in pretraining")
                last = min(self.offline_updates, self.learner.steps + 500)
                self.update_until(last)
                self.snapshot()
                if last % 2000 == 0:
                    print(f"{self.root.name}: {last} offline updates at {self.elapsed():.1f}s", flush=True)
        if not self.checkpoints:
            with RolloutWaves(self.workers, tasks_per_worker=self.actor_batch, split="validation") as evaluator:
                if not self.evaluate(evaluator, 0):
                    raise TimeoutError("R03 pilot exhausted its wall cap during pretraining validation")
        super().run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("uniform", "stratified"), required=True)
    parser.add_argument("--seed", choices=(11, 22), type=int, required=True)
    args = parser.parse_args()
    if read_json(local_path("docs/gates/RG02.json"))["status"] != "PASS":
        raise ValueError("R03 requires completed and accepted R02")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    settings = read_json(local_path(CONFIG))
    if ((settings["stage"], settings["protocol"], settings["source_bank"]) != ("R03", "A5-C", "train")
            or settings["offline_online_ratio"] != [1, 1] or settings["depth_weights"] != [25, 35, 25, 15]
            or args.seed not in settings["seeds"] or args.strategy not in settings["strategies"]):
        raise ValueError("Hybrid configuration differs from the tested sampler contract")
    manifest = read_json(local_path(OFFLINE))
    verified = read_json(local_path(VERIFIED))
    if ((manifest["bank"], manifest["offline_id"]) != (BANKS["train"], verified["offline_id"])
            or verified["independent_replays"] != 200 or verified["errors"] != 0):
        raise ValueError("Independent offline replay is missing or failed")
    offline = ColumnReplay(manifest["transitions"])
    offline.append(read_arrays(manifest))
    config = read_json(local_path(COVERAGE_CONFIG))
    config["budget"] = {"checkpoints": [0, settings["online_interactions"]], "updates": settings["total_updates"],
                        "wall_seconds": settings["wall_seconds"]}
    profile = read_json(local_path("configs/performance/profile.json"))
    runtime = read_json(local_path(RUNTIME_PROFILE))
    bank = load_bank("train")
    validation = read_json(local_path("configs/n5/frozen_resources.json"))["validation_index"]
    scope = scope_for(config, profile, runtime, "coverage", args.seed, smoke=False)
    scope.update(phase="R03", strategy=args.strategy, config_sha256=digest(local_path(CONFIG)),
                 offline_id=manifest["offline_id"], hybrid_entry_sha256=digest(Path(__file__)),
                 replay={**config["replay"], "strategy": args.strategy, "offline_online_ratio": [1, 1]})
    root = local_path(f"artifacts/runs/n5/A5-C/r03-{args.strategy}-{args.seed}")
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "run.lock", timeout=0):
        HybridTrial(root, scope, config, runtime, bank, validation, offline, settings).run()


if __name__ == "__main__":
    main()
