"""Compare legacy and optimized DDQN on a common, checked transition shard."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from audit_inputs import save
from rl_stage2.adapters.legacy import activate_legacy, digest, load_old_policy, local_path, read_json
from rl_stage2.learning.batches import BatchGather, ColumnReplay
from rl_stage2.learning.learner import Learner, double_targets

activate_legacy()
from rl_query.core.observation import Observation
from rl_query.learning.replay import Transition
from rl_query.learning.trainer import DoubleDQNTrainer, TrainingOptions, double_dqn_targets


def checkpoint_weights():
    model = read_json(local_path("artifacts/imports/manifest.json"))["checkpoints"][0]
    policy, _ = load_old_policy(model["path"], model["sha256"], seed=model["seed"])
    return policy.network.state_dict()


def old_rows(shard):
    return [Transition(Observation(shard["node"][i], shard["edge"][i], shard["global_features"][i], shard["mask"][i]),
                       int(shard["actions"][i]), float(shard["rewards"][i]),
                       Observation(shard["next_node"][i], shard["next_edge"][i], shard["next_global"][i],
                                   shard["next_mask"][i]), bool(shard["terminal"][i]))
            for i in range(len(shard["actions"]))]


def correctness():
    from rl_stage2.adapters.legacy import EPSILON
    from rl_query.core import InformationState
    from rl_query.core.observation import make_observation

    if not torch.cuda.is_available():
        raise RuntimeError("R01 requires an available CUDA device")
    cap = torch.cuda.get_device_capability()
    print(f"Correctness checks on {torch.cuda.get_device_name()}, capability {cap}", flush=True)
    matrix = torch.ones((64, 64), device="cuda", requires_grad=True)
    (matrix @ matrix).sum().backward()
    torch.testing.assert_close(matrix.grad, torch.full_like(matrix, 128))
    start = InformationState((EPSILON * 75,) * 5)
    after = start.reveal((0, 1), EPSILON * 50)
    obs = make_observation(start, max(start.p), EPSILON)
    next_obs = make_observation(after, max(start.p), EPSILON)
    terminal = make_observation(after, max(start.p), EPSILON, done=True)
    replay = ColumnReplay(8)
    replay.extend([Transition(obs, 0, -1.0, next_obs, False), Transition(obs, 0, -1.0, terminal, True)] * 4)
    weights = checkpoint_weights()
    cpu, gpu = Learner(weights, "cpu"), Learner(weights, "cuda")
    cpu_batch = BatchGather(replay, 8, "cpu").gather(np.arange(8))
    pin = BatchGather(replay, 8, "cuda")
    cuda_batch = pin.gather(np.arange(8))
    predictions = {}
    choices = {}
    ties = 0
    for name, learner, batch in (("cpu", cpu, cpu_batch), ("cuda", gpu, cuda_batch)):
        successor = batch["next_node"], batch["next_edge"], batch["next_global"]
        with torch.no_grad():
            values = learner.online(batch["node"], batch["edge"], batch["global_features"])
            masked = values.masked_fill(~batch["mask"], -torch.inf)
            legal = masked.argmax(1)
            assert batch["mask"].gather(1, legal[:, None]).all()
            choices[name] = legal.cpu()
            predictions[name] = values.cpu()
        targets = double_targets(learner.online, learner.target, successor, batch["next_mask"],
                                 batch["rewards"], batch["terminal"])
        old = double_dqn_targets(learner.online, learner.target, successor, batch["next_mask"],
                                 batch["rewards"], batch["terminal"])
        torch.testing.assert_close(targets, old, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(targets[batch["terminal"]], batch["rewards"][batch["terminal"]])
    torch.testing.assert_close(predictions["cpu"], predictions["cuda"], rtol=1e-5, atol=1e-6)
    for row, (host, device) in enumerate(zip(choices["cpu"], choices["cuda"], strict=True)):
        if host != device:
            torch.testing.assert_close(predictions["cpu"][row, host], predictions["cpu"][row, device],
                                       rtol=1e-5, atol=1e-6)
            ties += 1
    loss_cpu, loss_cuda = cpu.update(cpu_batch), gpu.update(cuda_batch)
    torch.testing.assert_close(loss_cpu, loss_cuda.cpu(), rtol=1e-5, atol=1e-6)
    buffer = BytesIO()
    torch.save({"trainer": gpu.state_dict(), "replay": replay.state_dict()}, buffer)
    buffer.seek(0)
    restored = torch.load(buffer, map_location="cpu", weights_only=True)
    learner = Learner(weights, "cuda")
    learner.load_state_dict(restored["trainer"])
    next_batch = BatchGather(ColumnReplay.from_state_dict(restored["replay"]), 8, "cuda").gather(np.arange(7, -1, -1).copy())
    gpu_loss = gpu.update(pin.gather(np.arange(7, -1, -1).copy()))
    resumed_loss = learner.update(next_batch)
    torch.testing.assert_close(gpu_loss, resumed_loss, rtol=0, atol=0)
    for first, second in zip(gpu.online.parameters(), learner.online.parameters(), strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    evidence = {"matrix_backward": True, "legal_actions": True, "terminal_bootstrap_zero": True,
                "cuda_restore_bitwise_next_update": True, "cpu_cuda_near_ties": ties,
                "cpu_cuda_logit_max_abs": float((predictions["cpu"] - predictions["cuda"]).abs().max()),
                "loss_cpu": float(loss_cpu), "loss_cuda": float(loss_cuda),
                "device": torch.cuda.get_device_name(), "arch": cap, "torch": str(torch.__version__),
                "cuda_runtime": torch.version.cuda}
    save("artifacts/verification/RG01/correctness.json", evidence)
    print(json.dumps(evidence), flush=True)


@torch.inference_mode()
def compare_real_observations(shard):
    """Check sampled train histories as well as the tied numerical fixture."""
    count = min(128, len(shard["actions"]))
    indices = np.linspace(0, len(shard["actions"]) - 1, count, dtype=np.intp)
    components = [torch.from_numpy(shard[name][indices]) for name in ("node", "edge", "global_features")]
    mask = torch.from_numpy(shard["mask"][indices])
    weights = checkpoint_weights()
    cpu = Learner(weights, "cpu").online.eval()
    cuda = Learner(weights, "cuda").online.eval()
    host = cpu(*components)
    device = cuda(*(value.cuda() for value in components)).cpu()
    torch.testing.assert_close(host, device, rtol=1e-5, atol=1e-6)
    first = host.masked_fill(~mask, -torch.inf).argmax(1)
    second = device.masked_fill(~mask, -torch.inf).argmax(1)
    if not mask.gather(1, second[:, None]).all():
        raise ArithmeticError("CUDA selected a masked edge")
    differences = first != second
    if differences.any():
        torch.testing.assert_close(host[differences, first[differences]], host[differences, second[differences]],
                                   rtol=1e-5, atol=1e-6)
    return {"states": count, "legal_cuda_actions": count, "near_ties": int(differences.sum()),
            "cpu_cuda_logit_max_abs": float((host - device).abs().max())}


class Timeline:
    def __init__(self):
        self.events = {}

    def __call__(self, boundary):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events[boundary] = event

    def durations(self):
        spans = (("h2d", "h2d-start", "h2d-end"), ("forward", "forward-start", "target-start"),
                 ("target", "target-start", "backward-start"), ("backward", "backward-start", "optimizer-start"),
                 ("optimizer", "optimizer-start", "optimizer-end"))
        return {name: self.events[before].elapsed_time(self.events[after]) for name, before, after in spans}


def throughput(shard, path, batch_size, seed, repetitions_steps):
    device = "cpu" if path == "reference-cpu" else "cuda"
    weights = checkpoint_weights()
    legacy = path in {"reference-cpu", "legacy-cuda"}
    rng = np.random.default_rng(seed)
    if legacy:
        opts = TrainingOptions(hidden=32, batch=batch_size, warmup=max(batch_size, 1000))
        runner = DoubleDQNTrainer(5, opts, seed=seed, device=device, provenance={})
        runner.online.load_state_dict(weights)
        runner.target.load_state_dict(weights)
        for transition in old_rows(shard):
            runner.replay.add(transition)

        def update(mark):
            return runner.update()
    else:
        replay = ColumnReplay(len(shard["actions"]))
        replay.append(shard)
        gather = BatchGather(replay, batch_size, device, resident=path == "resident-cuda")
        runner = Learner(weights, device)

        def update(mark):
            indexes = rng.choice(len(replay), batch_size, replace=batch_size > len(replay))
            return runner.update(gather.gather(indexes, for_profile=mark), mark=mark)

    cuda = device == "cuda"
    for _ in range(24):
        update(None)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    observed = []
    for step in range(repetitions_steps):
        timeline = Timeline() if cuda and not legacy and step % 20 == 0 else None
        loss = update(timeline)
        if timeline is not None:
            observed.append(timeline)
    launch_seconds = perf_counter() - start
    if cuda:
        torch.cuda.synchronize()
    wall = perf_counter() - start
    stages = defaultdict(list)
    for timeline in observed:
        for stage, milliseconds in timeline.durations().items():
            stages[stage].append(milliseconds)
    measurements = {name: mean(samples) for name, samples in stages.items()}
    return {"path": path, "device": device, "batch_size": batch_size, "replicate": seed,
            "updates": repetitions_steps, "seconds": wall, "host_launch_seconds": launch_seconds,
            "updates_per_second": repetitions_steps / wall, "samples_per_second": batch_size * repetitions_steps / wall,
            "updates_with_timing": len(observed), "mean_event_ms": measurements,
            "device_interval_fraction": (sum(measurements.values()) * repetitions_steps / (1000 * wall)
                                         if measurements else None),
            "peak_vram_bytes": torch.cuda.max_memory_allocated() if cuda else 0, "final_loss": float(loss),
            "sample_with_replacement": len(shard["actions"]) < batch_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    correctness()
    if args.correctness_only:
        return
    shard_path = local_path("artifacts/profiles/r01_transitions.npz")
    first = read_json(local_path("artifacts/verification/RG01/rollout-1.json"))
    if digest(shard_path) != first["shard_sha256"]:
        raise ValueError("Training shard digest differs from rollout evidence")
    with np.load(shard_path, allow_pickle=False) as data:
        shard = {name: value.copy() for name, value in data.items()}
    observed = compare_real_observations(shard)
    print(f"CPU/CUDA comparison on public training histories: {observed}", flush=True)
    scope = {
        "shard_sha256": first["shard_sha256"],
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "code_sha256": {name: digest(local_path(name)) for name in
                        ("tools/profile_learner.py", "rl_stage2/learning/batches.py", "rl_stage2/learning/learner.py")},
    }
    output = local_path("artifacts/verification/RG01/learner.json")
    prior = read_json(output) if output.is_file() else {"scope": scope, "timings": []}
    if prior["scope"] != scope:
        raise ValueError("Previous throughput windows have a different device, shard or code identity")
    timings = prior["timings"]
    recorded = {(row["path"], row["batch_size"], row["replicate"]) for row in timings}
    paths = [("reference-cpu", 128), ("legacy-cuda", 128), ("pinned-cuda", 128), ("resident-cuda", 128)]
    paths.extend((path, size) for size in (256, 512, 1024) for path in ("pinned-cuda", "resident-cuda"))
    for path, size in paths:
        for rep in (1, 2, 3):
            if (path, size, rep) in recorded:
                continue
            row = throughput(shard, path, size, rep, 500)
            timings.append(row)
            print(f"{path} batch {size} repeat {rep}: {row['updates_per_second']:.1f} updates/sec", flush=True)
            save(output, {"complete": False, "scope": scope, "timings": timings})
    hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True).strip()
    save(output,
         {"complete": True, "scope": scope, "shard_sha256": first["shard_sha256"], "hardware": hardware, "timings": timings,
          "shared_real_observations": observed,
          "event_fraction_note": "CUDA event intervals sampled every 20 updates, not measured SM occupancy"})


if __name__ == "__main__":
    main()
