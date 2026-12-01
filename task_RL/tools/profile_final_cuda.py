"""Repeat frozen CUDA recovery and profile equal-budget mixed-size updates."""

import gc
import os
from statistics import median
from time import perf_counter

import torch

from audit_inputs import save
from rl_stage2.adapters.legacy import digest, local_path, read_json
from train_coverage import utc
from train_n5_final import EVIDENCE, EVIDENCE_ROOT, configuration
from train_structural import Trial
from verify_n5_training import verify_next_update

PROFILE = "artifacts/verification/RG09/cuda.json"
WARMUP = 24
STEPS = 600


def check_a5_recovery():
    config, spec = configuration()
    archive = read_json(local_path(EVIDENCE))
    results = []
    torch.use_deterministic_algorithms(True)
    for status in read_json(local_path(f"{EVIDENCE_ROOT}/training.json"))["trials"]:
        path = local_path(status["last"])
        if digest(path) != status["last_sha256"]:
            raise ValueError("R05 recovery checkpoint does not match its completed ledger")
        state = torch.load(path, map_location="cpu", weights_only=True)
        verify_next_update(state, archive, spec, config["budget"]["online_queries"] + 9)
        results.append({"seed": status["scope"]["seed"], "checkpoint": status["last"], "bitwise": True})
    torch.use_deterministic_algorithms(False)
    print(f"R05: {len(results)} restored CUDA next updates bitwise", flush=True)
    return results


def mixed_window(checkpoint, capture):
    trial = Trial("mixed", 11, False, "cuda", True)
    trial.restore(checkpoint)
    sizes = tuple(trial.updates)
    for updater in trial.updates.values():
        updater.capture = capture

    def update(count):
        expected = trial.learner.steps + count
        for _ in range(count):
            n = sizes[trial.learner.steps % len(sizes)]
            trial.updates[n].run(trial.sample)
        torch.cuda.synchronize()
        if trial.learner.steps != expected:
            raise ArithmeticError("CUDA benchmark exceeded its update window")

    start = perf_counter()
    update(WARMUP)
    warmup = perf_counter() - start
    start = perf_counter()
    update(STEPS)
    seconds = perf_counter() - start
    weights = {name: value.cpu() for name, value in trial.learner.online.state_dict().items()}
    losses = {size: trial.updates[size].loss.item() for size in sizes}
    rng = trial.sample.bit_generator.state
    del trial
    gc.collect()
    return {"seconds": seconds, "updates_per_second": STEPS / seconds, "warmup_seconds": warmup,
            "loss": losses}, weights, rng


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    start = utc()
    a5 = check_a5_recovery()
    source = local_path("artifacts/runs/structural/mixed-11/last.pt")
    windows = []
    for index in range(3):
        ordered = (False, True) if index % 2 == 0 else (True, False)
        results = {capture: mixed_window(source, capture) for capture in ordered}
        eager, eager_weights, eager_rng = results[False]
        graph, graph_weights, graph_rng = results[True]
        if eager_rng != graph_rng:
            raise ValueError("CUDA benchmark used different replay samples")
        delta = max((eager_weights[k] - graph_weights[k]).abs().max().item() for k in eager_weights)
        loss_delta = max(abs(loss - graph["loss"][size]) for size, loss in eager["loss"].items())
        weights_close = all(torch.allclose(eager_weights[k], graph_weights[k], atol=1e-5, rtol=1e-4)
                            for k in eager_weights)
        if not all(torch.isfinite(tensor).all() for weights in (eager_weights, graph_weights)
                   for tensor in weights.values()):
            raise ArithmeticError("Mixed-size CUDA benchmark produced non-finite weights")
        windows.append({"order": ["graph" if v else "eager" for v in ordered], "eager": eager, "graph": graph,
                        "max_weight_abs_difference": delta, "max_loss_abs_difference": loss_delta,
                        "weights_close_atol_1e_5_rtol_1e_4": weights_close})
        print(f"Mixed window {index + 1}: eager {eager['seconds']:.3f}s, graph {graph['seconds']:.3f}s, "
              f"max abs weight difference {delta:.3g}", flush=True)
    summary = {mode: {key: median(row[mode][key] for row in windows)
                      for key in ("seconds", "updates_per_second", "warmup_seconds")}
               for mode in ("eager", "graph")}
    save(PROFILE, {"started_utc": start, "finished_utc": utc(), "device": torch.cuda.get_device_name(),
                   "torch": str(torch.__version__), "cuda": torch.version.cuda, "a5_recovery": a5,
                   "mixed": {"checkpoint": str(source.relative_to(local_path("."))).replace("\\", "/"),
                             "checkpoint_sha256": digest(source), "warmup_updates": WARMUP,
                             "updates_per_window": STEPS, "windows": windows, "medians": summary}})


if __name__ == "__main__":
    main()
