"""Independently verify the R04 data, checkpoint, matching, and selection contracts."""

from copy import deepcopy
from dataclasses import asdict
from fractions import Fraction
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_inputs import save
from build_ablation_data import EVIDENCE
from train_ablation import CONFIG, FrozenBatches, configuration, verify_validation_shard
from train_coverage import code_sha
from verify_coverage import proof_index
from rl_stage2.adapters.legacy import BANKS, digest, load_bank, local_path, read_json
from rl_stage2.learning.ablation import PilotLearner, PilotSpec, network_for, trajectory_return
import numpy as np
import torch


def verify_paths(archive, batches):
    source = read_json(local_path("artifacts/verification/RG03/offline.json"))
    if archive["source_offline_id"] != source["offline_id"] or archive["bank"] != source["bank"]:
        raise ValueError("R04 must preserve the accepted R03 train anchors")
    linked = local_path(source["audit"])
    audit = local_path(archive["audit"])
    if digest(linked) != source["audit_sha256"] or digest(audit) != archive["audit_sha256"]:
        raise ValueError("A trajectory source checksum changed")
    original = [json.loads(line) for line in linked.read_bytes().splitlines()]
    rows = [json.loads(line) for line in audit.read_bytes().splitlines()]
    if len(rows) != 2048:
        raise ValueError("Invalid R04 trajectory count")
    proofs = proof_index("train")
    train = {task.task_id: task for task in load_bank("train").tasks}
    for index, (anchor, row) in enumerate(zip(original, rows, strict=True)):
        if (any(row[key] != anchor[key] for key in ("task", "parent_key", "parent_ref", "prefix"))
                or row["one_terminal"] != anchor["terminated"]):
            raise ValueError("R04 substituted an unapproved anchor")
        full = row["prefix"] + row["consecutive"]
        if (row["parent_ref"] not in proofs or set(row["successor_refs"]) - proofs
                or row["consecutive"][0] != [anchor["action"], anchor["answer"]]
                or len({step[0] for step in full}) != len(full)
                or any(not 0 <= action < 10 or Fraction(q) != train[row["task"]].full_moments()[action]
                       for action, q in full)):
            raise ValueError("R04 sequence has an unverified or non-train action")
        if len(row["consecutive"]) != len(row["successor_refs"]) or len(row["gap_path"]) != len(row["consecutive"]) + 1:
            raise ValueError("R04 n-step fields are not aligned")
        gaps = [Fraction(gap) for gap in row["gap_path"]]
        length = len(row["consecutive"])
        for steps, name, terminated in ((1, "one", row["one_terminal"]), (length, "three", row["three_terminal"])):
            if (int(batches.arrays[f"{name}_unshaped"][index]) != -steps or
                bool(batches.arrays[f"{name}_terminal"][index]) != terminated or
                batches.arrays[f"{name}_shaped"][index] != np.float32(
                    trajectory_return(gaps[:steps + 1], steps=steps, terminal=terminated, alpha=5)
                )):
                raise ValueError("R04 trajectory return or bootstrap mismatches")
    return len(rows)


def verify_restored_step(spec, last, batches):
    def loaded():
        model = PilotLearner(spec, "cuda")
        model.load_state_dict(deepcopy(last["learner"]))
        rng = np.random.default_rng()
        rng.bit_generator.state = last["rng"]
        return model, batches.draw(rng, 128, spec)

    first, first_batch = loaded()
    second, second_batch = loaded()
    for name in first_batch:
        torch.testing.assert_close(first_batch[name], second_batch[name], atol=0, rtol=0)
    torch.testing.assert_close(first.update(first_batch), second.update(second_batch), atol=0, rtol=0)
    for a, b in zip(first.online.parameters(), second.online.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def inspect_trial(trial, seed, spec, case, parent, validation, config, archive, proofs, batches):
    scope = trial["scope"]
    if ((scope["case"], scope["seed"], scope["configuration_parent"], scope["banks"]) != (case, seed, parent, BANKS)
            or scope["runtime"]["device"] != "cuda"):
        raise ValueError("R04 trial identity changed")
    if (scope["model"] != spec.resolved() or scope["code_sha256"] != code_sha()
            or scope["archive_sha256"] != archive["archive_id"] or scope["config_sha256"] != digest(local_path(CONFIG))
            or scope["trainer_sha256"] != digest(local_path("tools/train_ablation.py"))):
        raise ValueError("R04 trial provenance differs from the frozen candidate")
    if (trial["updates"], trial["batch"], trial["new_online_queries"], trial["certified"]) != (
        config["budget"]["updates_per_seed"], config["budget"]["batch_size"], 0, 384
    ):
        raise ValueError("R04 trial does not share its matched budget or validation")
    paths = {key: local_path(trial[key]) for key in ("last", "inference", "validation")}
    for key, path in paths.items():
        if digest(path) != trial[f"{key}_sha256"]:
            raise ValueError("R04 model or ledger checksum changed")
    last = torch.load(paths["last"], map_location="cpu", weights_only=True)
    inference = torch.load(paths["inference"], map_location="cpu", weights_only=True)
    if (last["scope"] != scope or inference["scope"] != scope or inference["options"] != asdict(spec)
            or last["learner"]["steps"] != trial["updates"] or inference["updates"] != trial["updates"]):
        raise ValueError("R04 checkpoint does not resolve to this candidate")
    graph = network_for(spec)
    graph.load_state_dict(inference["online"], strict=True)
    if sum(parameter.numel() for parameter in graph.parameters()) != trial["parameters"]:
        raise ValueError("R04 model parameter count changed")
    for name, value in last["learner"]["online"].items():
        torch.testing.assert_close(value, inference["online"][name], atol=0, rtol=0)
    ledger = read_json(paths["validation"])
    if (not ledger["complete"] or ledger["bank"] != validation["dataset_id"] or len(ledger["rows"]) != 384
            or {row["proof_ref"] for row in ledger["rows"]} - proofs):
        raise ValueError("R04 validation is incomplete or contains unknown proofs")
    if verify_validation_shard(ledger, validation) != Fraction(trial["cost"]):
        raise ValueError("R04 reported validation mean does not follow paired records")
    verify_restored_step(spec, last, batches)


def main():
    if read_json(local_path("docs/gates/RG03.json"))["status"] != "PASS":
        raise ValueError("R04 verification requires accepted R03")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    config = configuration()
    archive = read_json(local_path(EVIDENCE))
    selection = read_json(local_path("artifacts/verification/RG04/ablation.json"))
    if not selection["complete"] or selection["offline_id"] != archive["archive_id"]:
        raise ValueError("R04 has not completed every planned experiment")
    batches = FrozenBatches(archive, "cuda")
    paths = verify_paths(archive, batches)
    validation = read_json(local_path("configs/n5/frozen_resources.json"))["validation_index"]
    proofs = proof_index("validation")
    base, selected, best = PilotSpec(), "R03-uniform", None
    trial_total = 0
    for stage, result in zip(config["stages"], selection["results"], strict=True):
        proposed = PilotSpec(**{**asdict(base), **stage["change"]})
        if ((result["case"], result["change"], result["spec"], result["parent"], result["prior_mean"]) !=
                (stage["id"], stage["change"], proposed.resolved(), selected, None if best is None else str(best))):
            raise ValueError("R04 ablations did not inherit the preceding selection")
        for seed, trial in zip(config["seeds"], result["trials"], strict=True):
            inspect_trial(trial, seed, proposed, stage["id"], selected, validation, config, archive, proofs, batches)
            trial_total += 1
        mean = sum(Fraction(trial["cost"]) for trial in result["trials"]) / len(config["seeds"])
        if best is None or mean < best:
            best, selected, base = mean, stage["id"], proposed
        if (str(mean), selected) != (result["mean"], result["selected_after"]):
            raise ValueError("R04 selection does not follow the validation ledger")
        print(f"Checked {stage['id']}: mean {mean}; selected {selected}", flush=True)
    if (selected, base.resolved(), str(best)) != (selection["selected"], selection["selected_spec"], selection["selected_cost"]):
        raise ValueError("R04 final selection differs from the verified chain")
    save("artifacts/verification/RG04/verified.json", {"schema_version": 1, "selected": selected,
         "selected_cost": str(best), "verified_train_paths": paths, "trial_count": trial_total,
         "certified_validation_episodes": 384 * trial_total, "cuda_restored_next_step_bitwise": trial_total,
         "research_outcome": "IMPROVED" if selected != "A2-reference" else "NO_IMPROVEMENT"})


if __name__ == "__main__":
    main()
