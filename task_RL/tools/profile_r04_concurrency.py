"""Compare paired R04 CUDA updates without changing the formal trials or checkpoints."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import median
import subprocess
from threading import Thread
from time import perf_counter, process_time

from train_ablation import EVIDENCE, FIELDS, RUNS, FrozenBatches, digest, local_path, read_json, save
from rl_stage2.learning.ablation import PilotLearner, PilotSpec
import numpy as np
import torch

MODES = ("sequential_eager", "sequential_packed", "dual_stream_packed")
SEEDS = (11, 22)
STEPS = 500
BATCH = 128
WARMUP = 24


@dataclass
class Job:
    learner: PilotLearner
    rng: np.random.Generator
    stream: torch.cuda.Stream


def packed_batches(archive, rng, spec):
    indices = np.stack([rng.choice(archive.count, BATCH, replace=False) for _ in range(STEPS)])
    successor = "three" if spec.nstep == 3 else "one"
    reward = "shaped" if spec.alpha else "unshaped"
    rows, positions = np.nonzero(~archive.arrays[f"{successor}_terminal"][indices])
    offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=STEPS))]
    device_indices = torch.from_numpy(indices).to(archive.device)
    device_positions = torch.from_numpy(positions).to(archive.device)
    for index, lo, hi in zip(device_indices.unbind(), offsets[:-1], offsets[1:], strict=True):
        batch = {f"cur_{name}": archive.cache[f"cur_{name}"].index_select(0, index) for name in FIELDS}
        batch.update({f"next_{name}": archive.cache[f"{successor}_{name}"].index_select(0, index) for name in FIELDS})
        batch["active"] = device_positions[lo:hi]
        batch["returns"] = archive.cache[f"{successor}_{reward}"].index_select(0, index)
        batch["actions"] = archive.cache["actions"].index_select(0, index)
        yield batch


def prepare(checkpoint, archive, spec, stream):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        learner = PilotLearner(spec, "cuda")
        learner.load_state_dict(deepcopy(checkpoint["learner"]))
        rng = np.random.default_rng()
        rng.bit_generator.state = checkpoint["rng"]
        for _ in range(WARMUP):
            learner.update(archive.draw(rng, BATCH, spec))
    stream.synchronize()
    return Job(learner, rng, stream)


def update(job, archive, spec, packed):
    with torch.cuda.stream(job.stream):
        rows = packed_batches(archive, job.rng, spec) if packed else (
            archive.draw(job.rng, BATCH, spec) for _ in range(STEPS)
        )
        for row in rows:
            loss = job.learner.update(row)
    job.stream.synchronize()
    return loss


def sample_gpu(lines, samples):
    for line in lines:
        try:
            activity, memory, watts = (float(value) for value in line.split(","))
        except ValueError:
            continue
        samples.append((perf_counter(), activity, memory, watts))


def measure(mode, checkpoints, archive, spec, workers, samples):
    parallel = mode == "dual_stream_packed"
    streams = [torch.cuda.Stream() if parallel else torch.cuda.current_stream() for _ in checkpoints]
    jobs = [prepare(checkpoint, archive, spec, stream) for checkpoint, stream in zip(checkpoints, streams, strict=True)]
    start, cpu_start = perf_counter(), process_time()
    if parallel:
        pending = [workers.submit(update, job, archive, spec, True) for job in jobs]
        losses = [future.result() for future in pending]
    else:
        losses = [update(job, archive, spec, mode == "sequential_packed") for job in jobs]
    end, cpu_seconds = perf_counter(), process_time() - cpu_start
    states = [({name: tensor.cpu().reshape(-1).view(torch.uint8) for name, tensor in job.learner.online.state_dict().items()},
               loss.cpu().reshape(-1).view(torch.uint8),
               job.rng.bit_generator.state) for job, loss in zip(jobs, losses, strict=True)]
    elapsed = end - start
    window = [list(sample[1:]) for sample in samples if start + 0.75 <= sample[0] <= end]
    return {"mode": mode, "seconds": elapsed, "process_cpu_seconds": cpu_seconds, "updates_per_second": STEPS * len(jobs) / elapsed,
            "gpu_samples": window}, states


def bitwise_match(states, reference):
    for (weights, loss, rng), (expected_weights, expected_loss, expected_rng) in zip(states, reference, strict=True):
        if rng != expected_rng or not torch.equal(loss, expected_loss) or weights.keys() != expected_weights.keys():
            return False
        if any(not torch.equal(value, expected_weights[name]) for name, value in weights.items()):
            return False
    return True


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    manifest = read_json(local_path(EVIDENCE))
    archive = FrozenBatches(manifest, "cuda")
    trials = [read_json(local_path(f"{RUNS}/r04-a3-{seed}/status.json")) for seed in SEEDS]
    spec = PilotSpec(certified_features=True)
    checkpoints = []
    for seed, trial in zip(SEEDS, trials, strict=True):
        path = local_path(trial["last"])
        if (not trial["complete"] or trial["scope"]["seed"] != seed or trial["scope"]["model"] != spec.resolved()
                or digest(path) != trial["last_sha256"]):
            raise ValueError("A completed A3 source checkpoint did not match")
        checkpoints.append(torch.load(path, map_location="cpu", weights_only=True))

    samples, windows = [], []
    with subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                           "--format=csv,noheader,nounits", "--loop-ms=500"], stdout=subprocess.PIPE,
                          text=True, creationflags=subprocess.CREATE_NO_WINDOW) as monitor:
        receiver = Thread(target=sample_gpu, args=(monitor.stdout, samples), daemon=True)
        receiver.start()
        try:
            with ThreadPoolExecutor(max_workers=2) as workers:
                for rotation in range(len(MODES)):
                    order = MODES[rotation:] + MODES[:rotation]
                    outcomes = {mode: measure(mode, checkpoints, archive, spec, workers, samples) for mode in order}
                    reference = outcomes[MODES[0]][1]
                    for mode in order:
                        result, states = outcomes[mode]
                        result["bitwise_matched"] = bitwise_match(states, reference)
                        windows.append(result)
                        print(f"{mode}, {result['updates_per_second']:.2f} updates/s, "
                              f"{len(result['gpu_samples'])} GPU samples, bitwise matched {result['bitwise_matched']}", flush=True)
        finally:
            if monitor.poll() is None:
                monitor.terminate()
            receiver.join(timeout=5)

    scores = {mode: median(row["updates_per_second"] for row in windows if row["mode"] == mode) for mode in MODES}
    matches = {mode: all(row["bitwise_matched"] for row in windows if row["mode"] == mode) for mode in MODES}
    save("artifacts/verification/RG04/gpu-concurrency-profile.json", {
        "schema_version": 1, "measured_utc": datetime.now(timezone.utc).isoformat(),
        "archive_id": manifest["archive_id"], "source_checkpoint_hashes": [row["last_sha256"] for row in trials],
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "case": "A3", "seeds": SEEDS,
        "batch": BATCH, "warmup_per_seed": WARMUP, "updates_per_seed_per_window": STEPS,
        "gpu_sample_columns": ["activity_percent", "allocated_MiB", "watts"],
        "scope": "CUDA updates after the formal training batch, excluding validation and writes",
        "median_combined_updates_per_second": scores, "final_weights_loss_and_rng_bitwise_match": matches, "windows": windows,
    })


if __name__ == "__main__":
    main()
