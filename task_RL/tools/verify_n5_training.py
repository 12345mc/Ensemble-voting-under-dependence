"""Independently verify R05 training, coverage, validation selection, and CUDA restore."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json

from train_n5_final import EVIDENCE, EVIDENCE_ROOT, RESOURCES, SEEDS, PilotLearner, configuration, trainer_hash
from r05_training_data import CombinedReplay
from train_ablation import BANKS, load_bank, local_path, read_json, save, verify_validation_shard
from train_coverage import digest
from verify_coverage import proof_index
from rl_stage2.data.schedule import TaskSchedule
from rl_query.core import EdgeIndex, InformationState
import numpy as np
import torch


def inspect_train_rows(status, state, bank, proofs):
    path = local_path(status["last"]).with_name("episodes.jsonl")
    raw = path.read_bytes()
    if (len(raw), sha256(raw).hexdigest()) != (status["ledger_bytes"], status["ledger_sha256"]):
        raise ValueError("R05 train ledger changed after completion")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != status["episodes"]:
        raise ValueError("R05 train episode denominator changed")
    edge_index = EdgeIndex(5)
    replay = {name: column.numpy() for name, column in state["online_replay"].items()}
    if any(len(column) != status["queries"] for column in replay.values()):
        raise ValueError("R05 online sample total differs from accepted queries")
    visits, depth, actions = Counter(), Counter(), Counter()
    states = set()
    cursor = 0
    for row in rows:
        task = bank.tasks[row["index"]]
        if (row["id"], row["family"], row["profile"], row["status"]) != (
            task.task_id, task.family, task.profile_id, "certified"
        ) or row["proof_ref"] not in proofs:
            raise ValueError("R05 training encountered a non-train row or an unknown terminal proof")
        queries = row["queries"]
        if len(queries) != row["cost"] or not 0 <= len(queries) <= 10:
            raise ValueError("R05 episode query cost differs from its trace")
        visits[row["id"]] += 1
        public = InformationState(task.public_marginals())
        oracle = task.full_moments()
        masks = []
        for action, value in queries:
            mask = np.array([edge in public.missing for edge in edge_index.edges])
            if not 0 <= action < 10 or not mask[action] or oracle[action] != Fraction(value):
                raise ValueError("R05 train transition is illegal or differs from the exact oracle")
            states.add(public.key())
            depth[len(public.observed)] += 1
            actions[action] += 1
            masks.append(mask)
            public = public.reveal(edge_index.to_edge(action), Fraction(value))
        for step, (action, _) in enumerate(queries):
            end = min(step + 3, len(queries))
            next_mask = masks[end] if end < len(queries) else np.zeros(10, dtype=bool)
            if (replay["actions"][cursor] != action or replay["returns"][cursor] != step - end
                    or not np.array_equal(replay["cur_mask"][cursor], masks[step])
                    or not np.array_equal(replay["next_mask"][cursor], next_mask)):
                raise ValueError("Online replay disagrees with contiguous queries or terminal handling")
            cursor += 1
    if cursor != status["queries"] or dict(visits) != state["visits"] or len(visits) != len(bank.tasks):
        raise ValueError("R05 training coverage or accepted query counts changed")
    schedule = TaskSchedule(bank, seed=status["scope"]["seed"], variant="coverage")
    by_wave = Counter(tuple(row["policy_version"]) for row in rows)
    scheduled = [item for count in by_wave.values() for item in schedule.next(count)]
    if scheduled != [(row["index"], row["seed"]) for row in rows] or schedule.state_dict() != state["schedule"]:
        raise ValueError("Training did not follow its registered deterministic covered schedule")
    return {"unique_tasks": len(visits), "unique_public_states": len(states),
            "actions": dict(sorted(actions.items())), "depth": dict(sorted(depth.items()))}


def verify_next_update(state, archive, spec, capacity):
    replay = CombinedReplay(archive, capacity, "cuda")
    replay.restore_online(state["online_replay"])
    losses, weights = [], []
    for _ in range(2):
        model = PilotLearner(spec, "cuda")
        model.load_state_dict(deepcopy(state["learner"]))
        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng"]
        batch = next(replay.batches(rng, 1, mixed=True))
        losses.append(model.update(batch).cpu())
        weights.append({key: value.cpu() for key, value in model.online.state_dict().items()})
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)


def verify_validation(status, config, validation, proofs):
    if [entry["checkpoint"] for entry in status["validation"]] != config["budget"]["validation_checkpoints"]:
        raise ValueError("R05 validation milestones did not all complete")
    for row in status["validation"]:
        path = local_path(row["validation"])
        model = local_path(row["model"])
        if (digest(path), digest(model)) != (row["validation_sha256"], row["model_sha256"]):
            raise ValueError("R05 validation evidence or model checkpoint changed")
        ledger = read_json(path)
        weights = torch.load(model, map_location="cpu", weights_only=True)
        if (not ledger["complete"] or ledger["bank"] != BANKS["validation"]
                or len(ledger["rows"]) != 384 or ledger["hash"] != row["model_sha256"]
                or {episode["proof_ref"] for episode in ledger["rows"]} - proofs
                or (weights["kind"], weights["scope"], weights["updates"], weights["queries"]) != (
                    "rl2-r05-inference", status["scope"], row["updates"], row["queries"]
                ) or verify_validation_shard(ledger, validation) != Fraction(row["cost"])):
            raise ValueError("R05 model lacks a matching, full weighted validation result")
    if status["selected"] != min(status["validation"], key=lambda row: (Fraction(row["cost"]), row["checkpoint"])):
        raise ValueError("R05 model selection changed after seeing validation")


def main():
    config, spec = configuration()
    evidence = read_json(local_path(f"{EVIDENCE_ROOT}/training.json"))
    if not evidence["complete"] or tuple(evidence["seeds"]) != SEEDS or evidence["trainer_sha256"] != trainer_hash():
        raise ValueError("R05 five-seed evidence is incomplete or belongs to a different trainer")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    budget = config["budget"]
    archive = read_json(local_path(EVIDENCE))
    train, evaluation = load_bank("train"), read_json(local_path(RESOURCES))["validation_index"]
    train_proofs, validation_proofs = proof_index("train"), proof_index("validation")
    report = []
    for seed, status in zip(SEEDS, evidence["trials"], strict=True):
        path = local_path(status["last"])
        if (not status["complete"] or status["scope"]["smoke"] or status["scope"]["seed"] != seed
                or status["gradient_updates"] != budget["offline_updates"] + budget["mixed_updates"]
                or not budget["online_queries"] <= status["queries"] <= budget["online_queries"] + 9
                or digest(path) != status["last_sha256"]):
            raise ValueError("A R05 formal run lacks the registered budget or checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["scope"] != status["scope"] or state["learner"]["steps"] != status["gradient_updates"]
                or not state["progress"]["complete"] or state["kind"] != "rl2-r05-training"):
            raise ValueError("R05 final training checkpoint identity differs")
        coverage = inspect_train_rows(status, state, train, train_proofs)
        verify_validation(status, config, evaluation, validation_proofs)
        verify_next_update(state, archive, spec, budget["online_queries"] + 9)
        report.append({"seed": seed, "queries": status["queries"], "episodes": status["episodes"],
                       "updates": status["gradient_updates"], "coverage": coverage, "selected": status["selected"],
                       "validation_episodes": 384 * len(status["validation"]), "cuda_next_update_bitwise": True})
        print(f"R05 seed {seed}: {coverage['unique_tasks']} tasks, {status['gradient_updates']} updates, "
              f"selected {status['selected']['checkpoint']} ({status['selected']['cost']})", flush=True)
    save(f"{EVIDENCE_ROOT}/verified-training.json", {
        "complete": True, "training_sha256": digest(local_path(f"{EVIDENCE_ROOT}/training.json")), "trials": report,
    })


if __name__ == "__main__":
    main()
