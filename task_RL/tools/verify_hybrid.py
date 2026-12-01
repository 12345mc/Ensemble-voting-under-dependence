"""Verify matched R03 trials, data identity and source sampling counts."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_hybrid import CONFIG, OFFLINE, VERIFIED
from train_coverage import code_sha, proof_rows
from audit_inputs import save
from rl_stage2.adapters.legacy import BANKS, digest, load_bank, local_path, read_json
from rl_stage2.learning.batches import ColumnReplay
from rl_stage2.learning.hybrid import MixedReplay, new_counts
from rl_stage2.learning.learner import Learner
from verify_coverage import proof_index
from verify_offline import read_arrays
import numpy as np
import torch


def verify_mixed_resume(final, offline, *, balanced):
    def restore():
        replay = ColumnReplay.from_state_dict(final["replay"])
        learner = Learner(None, "cuda")
        learner.load_state_dict(deepcopy(final["learner"]))
        sampler = MixedReplay(offline, 128, "cuda", balanced=balanced)
        sampler.update_online(replay)
        rng = np.random.default_rng()
        rng.bit_generator.state = final["rng"]
        counts = new_counts()
        return learner, sampler.sample_mixed(rng, counts), counts

    first, first_batch, first_counts = restore()
    second, second_batch, second_counts = restore()
    if first_counts != second_counts:
        raise ValueError("Restored mixed replay changed sample allocation")
    for key in first_batch:
        torch.testing.assert_close(first_batch[key], second_batch[key], atol=0, rtol=0)
    torch.testing.assert_close(first.update(first_batch), second.update(second_batch), atol=0, rtol=0)
    for a, b in zip(first.online.parameters(), second.online.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def check_run(strategy, seed, config, offline, offline_id, train, validation, train_proofs, validation_proofs):
    root = local_path(f"artifacts/runs/n5/A5-C/r03-{strategy}-{seed}")
    final = torch.load(root / "last.pt", map_location="cpu", weights_only=True)
    scope = final["scope"]
    if (not final["finished"] or final["kind"] != "rl2-training" or scope["phase"] != "R03"
            or scope["new_code_sha256"] != code_sha() or scope["config_sha256"] != digest(local_path(CONFIG))
            or scope["offline_id"] != offline_id or scope["banks"] != BANKS or scope["strategy"] != strategy
            or scope["hybrid_entry_sha256"] != digest(local_path("tools/train_hybrid.py"))
            or scope["device"] != "cuda" or scope["seed"] != seed):
        raise ValueError("Mismatched R03 checkpoint identity")
    expected_updates = config["total_updates"]
    if final["learner"]["steps"] != expected_updates:
        raise ValueError("R03 update budgets are unequal")
    draws = final["trial_extras"]["sample_counts"]
    expected_online = (expected_updates - config["offline_updates"]) * 64
    expected_offline = config["offline_updates"] * 128 + expected_online
    if draws["online"]["samples"] != expected_online or draws["offline"]["samples"] != expected_offline:
        raise ValueError("R03 replay allocation did not match the frozen 1:1 mixture")
    for counts in draws.values():
        if sum(counts[key] for key in ("early", "middle", "late", "terminal")) != counts["samples"]:
            raise ValueError("Replay strata do not reconcile with sampled rows")
    tasks = set()
    episodes = real_queries = 0
    for name, length in final["ledger_sizes"].items():
        if Path(name).name != name:
            raise ValueError("Trajectory ledger escaped its own run")
        for row in proof_rows(root / name, length):
            task = train.tasks[row["index"]]
            history = row["queries"]
            actions = {edge for edge, _ in history}
            if (task.task_id != row["task"] or row["status"] != "certified" or len(actions) != len(history)
                    or row["proof_ref"] not in train_proofs
                    or any(not 0 <= action < 10 or Fraction(q) != task.full_moments()[action] for action, q in history)):
                raise ValueError("R03 training trajectory disagrees with its train identity or certificate")
            tasks.add(row["task"])
            episodes += 1
            real_queries += len(history)
    if (len(tasks) != 1536 or episodes != final["episodes"] or real_queries != final["queries"]
            or not config["online_interactions"] <= real_queries <= config["online_interactions"] + 9):
        raise ValueError("Online budget or coverage does not reconcile with the trajectories")
    checkpoints = final["checkpoints"]
    if [(row["budget"], row["updates"]) for row in checkpoints] != [
        (0, config["offline_updates"]), (config["online_interactions"], expected_updates)
    ]:
        raise ValueError("Pretraining and fine-tuning milestones are incomplete")
    for point in checkpoints:
        path, evidence_path = [local_path(point[key]) for key in ("model", "validation")]
        if digest(path) != point["hash"] or digest(evidence_path) != point["validation_sha256"]:
            raise ValueError("R03 inference or validation checksum changed")
        inference = torch.load(path, map_location="cpu", weights_only=True)
        if inference["kind"] != "rl2-inference" or inference["scope"] != scope:
            raise ValueError("R03 inference provenance mismatch")
        Learner(inference["online"], "cpu")
        evidence = read_json(evidence_path)
        if not evidence["complete"] or evidence["bank"] != validation["dataset_id"] or len(evidence["rows"]) != 384:
            raise ValueError("R03 lacks complete paired validation")
        for row, task in zip(evidence["rows"], validation["tasks"], strict=True):
            if row["id"] != task["id"] or row["status"] != "certified" or row["proof_ref"] not in validation_proofs:
                raise ValueError("Incomplete or mismatched R03 validation proof")
        mean = sum(row["cost"] * Fraction(task["weight"]) for row, task in
                   zip(evidence["rows"], validation["tasks"], strict=True))
        if mean != Fraction(point["cost"]):
            raise ValueError("R03 reported cost differs from the paired ledger")
    verify_mixed_resume(final, offline, balanced=strategy == "stratified")
    result = {"strategy": strategy, "seed": seed, "updates": expected_updates, "episodes": episodes,
              "actual_queries": real_queries, "unique_train_tasks": len(tasks), "samples": draws,
              "wall_seconds": final["seconds"], "learner_seconds": final["trial_extras"]["update_seconds"],
              "last_sha256": digest(root / "last.pt"), "validation": checkpoints,
              "cuda_mixed_resume_next_update_bitwise": True}
    print(f"{strategy} {seed}: {real_queries} accepted and {expected_updates} updates; "
          f"final validated mean {checkpoints[-1]['cost']}", flush=True)
    return result


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    config = read_json(local_path(CONFIG))
    pilot = read_json(local_path(OFFLINE))
    independent = read_json(local_path(VERIFIED))
    if (pilot["bank"], pilot["offline_id"], pilot["transitions"]) != (BANKS["train"], independent["offline_id"], 2048):
        raise ValueError("The offline pilot identity changed")
    if independent["errors"] != 0 or independent["independent_replays"] != 200:
        raise ValueError("R03 requires 200 clean independent replays")
    offline = ColumnReplay(pilot["transitions"])
    offline.append(read_arrays(pilot))
    train = load_bank("train")
    validation = read_json(local_path("configs/n5/frozen_resources.json"))["validation_index"]
    before = read_json(local_path("artifacts/verification/RG02/coverage.json"))
    baseline = sum(Fraction(row["checkpoints"][-1]["cost"]) for row in before["new_trials"]
                   if row["variant"] == "coverage") / len(config["seeds"])
    train_proofs, validation_proofs = proof_index("train"), proof_index("validation")
    trials = [check_run(strategy, seed, config, offline, pilot["offline_id"], train, validation,
                        train_proofs, validation_proofs)
              for strategy in config["strategies"] for seed in config["seeds"]]
    scores = {strategy: sum(Fraction(run["validation"][-1]["cost"])
                            for run in trials if run["strategy"] == strategy) / len(config["seeds"])
              for strategy in config["strategies"]}
    scores["r02-coverage"] = baseline
    selected = min(scores, key=lambda strategy: (scores[strategy], strategy != "r02-coverage", strategy))
    evidence = {"schema_version": 1, "protocol": "A5-C", "train": train.dataset_id, "offline_id": pilot["offline_id"],
                "all_updates_matched": config["total_updates"], "trials": trials,
                "validation_means": {key: str(value) for key, value in scores.items()}, "selected": selected,
                "exact_subgate": "BLOCKED_MISSING_VERIFIABLE_FACE_CATALOGUE",
                "cost_label_subgate": "DEFERRED_PARTIAL_REACHABILITY_TABLE"}
    save("artifacts/verification/RG03/hybrid.json", evidence)
    print(f"Selected RL architecture/data path for R04: {selected}", flush=True)


if __name__ == "__main__":
    main()
