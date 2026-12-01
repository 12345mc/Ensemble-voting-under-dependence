"""Verify the completed R02 cohort, matched budgets, and full validation coverage."""

from collections import Counter
from fractions import Fraction
from io import BytesIO
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import numpy as np
from audit_inputs import save
from train_coverage import CONFIG, RESOURCES, code_sha, proof_rows
from rl_stage2.adapters.legacy import BANKS, digest, load_bank, local_path, read_json
from rl_stage2.env.cache import AssessmentCache
from rl_stage2.learning.batches import BatchGather, ColumnReplay
from rl_stage2.learning.learner import Learner

DIGEST_PATTERN = re.compile(r"[a-f0-9]{64}")


def proof_index(split):
    cache = AssessmentCache(split)
    try:
        return {proof for proof, in cache.database.execute("SELECT proof FROM assessment")}
    finally:
        cache.database.close()


def verify_resume(saved, batch):
    first = Learner(None, "cuda")
    first.load_state_dict(saved["learner"])
    replay = ColumnReplay.from_state_dict(saved["replay"])
    rng = np.random.default_rng()
    rng.bit_generator.state = saved["rng"]
    expected_indices = rng.choice(len(replay), batch, replace=False)
    buffer = BytesIO()
    torch.save({"learner": first.state_dict(), "replay": replay.state_dict(), "rng": saved["rng"]}, buffer)
    buffer.seek(0)
    recovered = torch.load(buffer, map_location="cpu", weights_only=True)
    second = Learner(None, "cuda")
    second.load_state_dict(recovered["learner"])
    second_replay = ColumnReplay.from_state_dict(recovered["replay"])
    rng.bit_generator.state = recovered["rng"]
    resumed_indices = rng.choice(len(second_replay), batch, replace=False)
    np.testing.assert_array_equal(expected_indices, resumed_indices)
    first_batch = BatchGather(replay, batch, "cuda").gather(expected_indices)
    second_batch = BatchGather(second_replay, batch, "cuda").gather(resumed_indices)
    torch.testing.assert_close(first.update(first_batch), second.update(second_batch), atol=0, rtol=0)
    for a, b in zip(first.online.parameters(), second.online.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def verify_trial(variant, seed, config, train, val, train_proofs, validation_proofs):
    path = local_path(f"artifacts/runs/n5/A5-C/r02-{variant}-{seed}")
    status = read_json(path / "status.json")
    if status["status"] != "completed":
        raise ValueError(f"Incomplete R02 trial {variant}:{seed}")
    final = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
    scope = final["scope"]
    if (not final["finished"] or final["kind"] != "rl2-training" or scope["phase"] != "R02"
            or scope["variant"] != variant or scope["seed"] != seed or scope["banks"] != BANKS
            or scope["device"] != "cuda" or scope["new_code_sha256"] != code_sha()
            or scope["architecture_sha256"] != digest(local_path("ARCHITECTURE.md"))):
        raise ValueError("Unexpected completed trial provenance")
    if (scope["config_sha256"] != digest(local_path(CONFIG))
            or scope["resource_index_sha256"] != digest(local_path(RESOURCES))):
        raise ValueError("Training code ran against a different frozen configuration")
    ids = set()
    episodes = queries = zero = unresolved = 0
    family = Counter()
    first_epoch = []
    for filename, length in final["ledger_sizes"].items():
        if Path(filename).name != filename:
            raise ValueError("Training ledger escaped its run root")
        for row in proof_rows(path / filename, length):
            task = train.tasks[row["index"]]
            if (row["status"] != "certified" or row["task"] != task.task_id or row["family"] != task.family
                    or row["actual_queries"] != len(row["queries"]) or not DIGEST_PATTERN.fullmatch(row["proof_ref"] or "")
                    or row["proof_ref"] not in train_proofs):
                raise ValueError("Uncertified, out-of-scope or malformed training ledger")
            actions = [a for a, _ in row["queries"]]
            if len(set(actions)) != len(actions) or not all(0 <= a < 10 for a in actions):
                raise ValueError("Training ledger contains an illegal real query")
            for action, q in row["queries"]:
                if Fraction(q) != task.full_moments()[action]:
                    raise ValueError("Oracle answer disagrees with the frozen train law")
            if row["epoch"] == 1:
                first_epoch.append(row["task"])
            ids.add(row["task"])
            episodes += 1
            queries += len(actions)
            zero += not actions
            unresolved += row["unresolved"]
            family[row["family"]] += 1
    if ((episodes, queries, zero, unresolved) != (final["episodes"], final["queries"], final["zero"], final["unresolved"])
            or len(ids) != status["unique_tasks"] or dict(family) != status["family_episodes"]):
        raise ValueError("Training totals do not reconcile with committed episode ledgers")
    if variant == "coverage" and (len(ids) != 1536 or len(first_epoch) != 1536 or len(set(first_epoch)) != 1536):
        raise ValueError("The first coverage epoch must visit every train task once")
    if not 30000 <= queries <= 30009 or not 0 < final["learner"]["steps"] <= config["budget"]["updates"]:
        raise ValueError("Completed training exceeded the episode boundary or update budget")
    checkpoints = final["checkpoints"]
    if [row["budget"] for row in checkpoints] != config["budget"]["checkpoints"]:
        raise ValueError("Expected all planned validation milestones")
    for recorded in checkpoints:
        model, ledger = (local_path(recorded[field]) for field in ("model", "validation"))
        if digest(model) != recorded["hash"] or digest(ledger) != recorded["validation_sha256"]:
            raise ValueError("Model or paired validation file checksum changed")
        inference = torch.load(model, map_location="cpu", weights_only=True)
        if (inference["kind"] != "rl2-inference" or inference["scope"] != scope
                or inference["updates"] != recorded["updates"] or inference["queries"] != recorded["queries"]):
            raise ValueError("Loaded inference checkpoint belongs to a different training point")
        Learner(inference["online"], "cpu")
        evidence = read_json(ledger)
        if not evidence["complete"] or evidence["bank"] != val["dataset_id"] or len(evidence["rows"]) != 384:
            raise ValueError("Model has incomplete validation coverage")
        for row, task in zip(evidence["rows"], val["tasks"], strict=True):
            if (row["id"] != task["id"] or row["status"] != "certified" or not 0 <= row["cost"] <= 10
                    or not DIGEST_PATTERN.fullmatch(row["proof_ref"] or "") or row["proof_ref"] not in validation_proofs):
                raise ValueError("Validation ledger does not reproduce the frozen task pairing")
        expected = sum(row["cost"] * Fraction(task["weight"]) for row, task in zip(evidence["rows"], val["tasks"], strict=True))
        if Fraction(recorded["cost"]) != expected:
            raise ValueError("Validation cost mismatch")
    verify_resume(final, config["replay"]["batch"])
    result = {"variant": variant, "seed": seed, "accepted": queries, "attempted": queries, "episodes": episodes,
              "updates": final["learner"]["steps"], "first_epoch_unique": len(set(first_epoch)), "unique": len(ids),
              "zero_cost": zero, "unresolved": unresolved, "families": dict(family),
              "wall_seconds": final["seconds"], "last_sha256": digest(path / "last.pt"), "checkpoints": checkpoints,
              "cuda_resume_next_update_bitwise": True}
    print(f"{variant} seed {seed}: coverage {len(ids)}/1536, queries {queries}, updates {result['updates']}", flush=True)
    return result


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = read_json(local_path(CONFIG))
    train = load_bank("train")
    val = read_json(local_path(RESOURCES))["validation_index"]
    old = read_json(local_path("artifacts/verification/RG02/legacy-replay.json"))
    if not old["complete"] or old["certified"] != 5 * len(val["tasks"]):
        raise ValueError("Original five policies require complete cost-matched replay")
    train_proofs, validation_proofs = proof_index("train"), proof_index("validation")
    rows = [verify_trial(variant, seed, config, train, val, train_proofs, validation_proofs)
            for variant in config["variants"] for seed in config["seeds"]]
    comparisons = []
    for seed in config["seeds"]:
        coverage, replacement = [next(r for r in rows if r["variant"] == name and r["seed"] == seed)
                                 for name in ("coverage", "replacement")]
        for a, b in zip(coverage["checkpoints"], replacement["checkpoints"], strict=True):
            if a["budget"] != b["budget"] or a["updates"] != b["updates"] or abs(a["queries"] - b["queries"]) > 9:
                raise ValueError("Coverage and replacement did not share matched training budgets")
            comparisons.append({"seed": seed, "budget": a["budget"], "updates_each": a["updates"],
                                "coverage_interactions": a["queries"], "replacement_interactions": b["queries"],
                                "coverage_wall": a["elapsed_seconds"], "replacement_wall": b["elapsed_seconds"],
                                "coverage_minus_replacement": str(Fraction(a["cost"]) - Fraction(b["cost"]))})
    evidence = {"schema_version": 1, "complete": True, "train": train.dataset_id, "validation": val["dataset_id"],
                "original_means": old["means"], "new_trials": rows, "matched_comparisons": comparisons}
    save("artifacts/verification/RG02/coverage.json", evidence)


if __name__ == "__main__":
    main()
