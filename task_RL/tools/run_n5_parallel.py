"""Resume all five R05 seeds on independent streams and share the host worker capacity."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context, parent_process
import os
from pathlib import Path
import subprocess
from threading import BoundedSemaphore, Thread

from train_n5_final import CONFIG, EVIDENCE, EVIDENCE_ROOT, RESOURCES, SEEDS, FinalTrial, configuration, trainer_hash
from train_ablation import BANKS, RUNS, load_bank, local_path, read_json, save
from train_coverage import digest, utc
from r05_training_data import setup_worker
from rl_stage2.env.cache import AssessmentCache
from filelock import FileLock
import torch


class SharedSlots:
    """Cap total active CPU blocks across separate train and validation pools."""

    def __init__(self, pool, slots):
        self.pool, self.slots = pool, slots

    def submit(self, *args):
        self.slots.acquire()
        try:
            future = self.pool.submit(*args)
        except BaseException:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        return future


def resident_worker(split, options):
    parent = parent_process()

    def exit_with_parent():
        parent.join()
        os._exit(0)

    if parent is not None:
        Thread(target=exit_with_parent, daemon=True).start()
    setup_worker(split, options)


def main():
    config, spec = configuration()
    archive = read_json(local_path(EVIDENCE))
    frozen = read_json(local_path(RESOURCES))["validation_index"]
    bank = load_bank("train")
    if (len(bank.tasks), len(frozen["tasks"]), frozen["dataset_id"]) != (1536, 384, BANKS["validation"]):
        raise ValueError("The frozen train or validation bank changed")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    runtime = {"device": "cuda", "model": torch.cuda.get_device_name(), "torch": str(torch.__version__),
               "cuda": torch.version.cuda, "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                                                "--format=csv,noheader"], text=True).strip()}
    input_hash = trainer_hash()
    config_hash = digest(local_path(CONFIG))
    capacity = min(20, os.cpu_count() or 1)
    validation_workers = min(4, max(1, capacity // 5))
    training_workers = min(12, max(1, capacity - validation_workers))
    slots = BoundedSemaphore(capacity)
    scheduler = {"started_utc": utc(), "code_sha256": digest(Path(__file__)), "trainer_sha256": input_hash,
                 "concurrent_seeds": len(SEEDS), "cuda_processes": 1, "streams_per_running_seed": 1,
                 "max_active_cpu_blocks_across_splits": capacity, "train_workers": training_workers,
                 "validation_workers": validation_workers}
    for split in ("train", "validation"):
        AssessmentCache(split).database.close()
    with FileLock(local_path(f"{RUNS}/r05-trainer.lock"), timeout=0), ThreadPoolExecutor(max_workers=len(SEEDS)) as executor, \
            ProcessPoolExecutor(max_workers=training_workers, mp_context=get_context("spawn"), initializer=resident_worker,
                                initargs=("train", asdict(spec))) as train_pool, \
            ProcessPoolExecutor(max_workers=validation_workers, mp_context=get_context("spawn"), initializer=resident_worker,
                                initargs=("validation", asdict(spec))) as validation_pool:
        trials = []
        for seed in SEEDS:
            scope = {"kind": "rl2-r05", "phase": "R05", "protocol": "A5-C", "protocol_id": config["protocol_id"],
                     "banks": BANKS, "seed": seed, "smoke": False, "run_id": f"r05-final-{seed}", "model": spec.resolved(),
                     "configuration_sha256": config_hash, "trainer_sha256": input_hash, "archive_id": archive["archive_id"],
                     "runtime": runtime, "budget": config["budget"], "rollout": config["rollout"], "replay": config["replay"]}
            trials.append(FinalTrial(scope, config, spec, bank, frozen, archive))
        scheduler["restart_positions"] = [{"seed": trial.seed, "queries": trial.progress["queries"],
                                            "updates": trial.learner.steps, "wave": trial.progress["wave"],
                                            "validation_checkpoints": len(trial.progress["validation"])} for trial in trials]
        path = local_path(f"{EVIDENCE_ROOT}/scheduler.json")
        previous = read_json(path) if path.is_file() else None
        history = previous.get("attempts", [previous]) if previous else []
        save(path, {"current": scheduler, "attempts": [*history, scheduler]})
        print(f"R05 concurrent seeds {list(SEEDS)}, one CUDA process, "
              f"{training_workers} train and {validation_workers} validation CPU workers", flush=True)
        train, validation = SharedSlots(train_pool, slots), SharedSlots(validation_pool, slots)
        pending = {executor.submit(trial.run, train, validation): trial.seed for trial in trials}
        finished = {}
        for future in as_completed(pending):
            seed = pending[future]
            finished[seed] = future.result()
            save(f"{EVIDENCE_ROOT}/training.json", {"complete": len(finished) == len(SEEDS), "phase": "R05", "seeds": list(SEEDS),
                 "trainer_sha256": input_hash, "trials": [finished[key] for key in sorted(finished)]})
            print(f"R05 formal seed {seed} complete ({len(finished)}/{len(SEEDS)})", flush=True)


if __name__ == "__main__":
    main()
