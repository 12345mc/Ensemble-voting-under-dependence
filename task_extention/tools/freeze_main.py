"""Freeze the general-five protocols and manifests using complete pilot evidence."""

from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil
import os
from pathlib import Path
import platform
import shutil
from statistics import mean

import numpy as np
import torch

from check_environment import memory
from main_pilot import EPSILON, odd_uniform_value
from rl_query.configuration import read_config
from rl_query.experiments.benchmark import source_snapshot
from rl_query.experiments.evidence import encode
from rl_query.solver.robust import RobustSolver
from rl_query.tasks import TaskBank, TaskSpec
from rl_query.tasks.generators import BASE_SEED, build_splits
from rl_query.tasks.store import read_bank, write_bank


EXTENSION = Path(__file__).resolve().parents[1]
EVIDENCE = EXTENSION / "artifacts/verification/G07"
PILOT = EXTENSION / "artifacts/pilot"
SIZES = {"pilot_size": 256, "train_profiles": 48, "held_profiles": 12,
         "tasks_per_profile": 32, "ood_size": 256}
TRAINING = {
    "device": "cpu", "interactions": 6000, "validation_every": 2000, "seeds": [11, 22, 33, 44, 55],
    "validation_seeds": [9181],
    "initial_interactions": 30000,
    "options": {"exploration_steps": 3000},
    "validation_search": {"seed_subset": [11, 22], "lr": [0.0001, 0.0003], "hidden": [32, 64],
                          "primary_reward": "negative_unit_query_cost",
                          "potential_shaping": "deferred_pending_separate_protocol"},
}
POLICIES = ("random", "fixed", "strong3", "triangle", "vwq", "product_myopic", "expected1",
            "lookahead2", "graph_dqn")


def quantiles(samples):
    ordered = sorted(samples)
    return {f"p{p}": ordered[ceil(p * len(ordered) / 100) - 1] for p in (50, 90, 95, 99)}


def profile_report(name, bank):
    path = PILOT / f"{name}.jsonl"
    data = path.read_bytes()
    meta = json.loads(path.with_suffix(".json").read_bytes())
    rows = [json.loads(line) for line in data.splitlines()]
    assert meta["pilot_id"] == bank.dataset_id and len(rows) == meta["tasks"]
    assert len({row["index"] for row in rows}) == meta["tasks"]
    assert all(bank.tasks[row["index"]].task_id == row["task_id"] for row in rows)
    visits = [visit for row in rows for visit in row["rollout"]]
    nonterminal = [visit for visit in visits if visit["result"] != "PASS"]
    unresolved = sum(visit["result"] == "UNRESOLVED" for visit in nonterminal)
    exact_nonterminal = 0
    exact_unresolved = 0
    for row in rows:
        for visit in row["rollout"]:
            if visit["result"] == "PASS":
                break
            exact_nonterminal += 1
            if visit["result"] == "UNRESOLVED":
                exact_unresolved += 1
                break
    assert all(row["rollout"][-1]["result"] == "PASS" and row["queries"] <= 10 for row in rows)
    assert unresolved == sum(row["unresolved"] for row in rows)
    archive = EVIDENCE / f"pilot-{name}.jsonl"
    archive.write_bytes(data)
    return {
        **meta, "sample_families": dict(Counter(row["family"] for row in rows)),
        "policy_tasks": dict(Counter(row["policy"] for row in rows)),
        "visits": len(visits), "unique_public_states": len({visit["state"] for visit in visits}),
        "nonterminal_visits": len(nonterminal), "unresolved": unresolved,
        "nonterminal_unresolved_rate": F(unresolved, len(nonterminal)),
        "episodes_with_unresolved": sum(bool(row["unresolved"]) for row in rows),
        "exact_shadow_nonterminal_visits": exact_nonterminal,
        "exact_shadow_first_unresolved": exact_unresolved,
        "terminal_pass_replayed": len(rows),
        "query_mean": F(sum(row["queries"] for row in rows), len(rows)),
        "robust_lp_reported": sum(visit["lp_robust"] for visit in visits),
        "certifier_lp_reported": sum(visit["lp_certificate_reported"] for visit in visits),
        "branch_nodes": sum(visit["nodes"] for visit in visits),
        "method_counts": dict(Counter(visit["method"] for visit in visits)),
        "cold_seconds": quantiles([visit["cold_seconds"] for visit in visits]),
        "warm_seconds": quantiles([visit["warm_seconds"] for visit in visits]),
        "mean_cold_seconds": mean(visit["cold_seconds"] for visit in visits),
        "stress_cases": dict(Counter(visit["case"] for row in rows for visit in row["stress"])),
        "cold_source": "First assessment in the task-local service with independent offline solver",
        "archive_sha256": sha256(data).hexdigest(), "archive": archive.name,
    }, rows


def stress_bank():
    path = EXTENSION.parent / "task_b2/part5/search_example.json"
    counts = json.loads(path.read_bytes())["counts"]
    assert sum(counts) == 76
    bits = np.array([[bool(code & (16 >> i)) for i in range(5)]
                     for code, count in enumerate(counts) for _ in range(count)])
    rng = np.random.default_rng(BASE_SEED)
    tasks = {}
    solver = RobustSolver()
    diagnostics = []
    for attempt in range(512):
        labels = bits.copy()
        swaps = 0 if attempt == 0 else 1 + (attempt - 1) % 4
        for _ in range(swaps):
            column = int(rng.integers(5))
            zeros, ones = np.flatnonzero(~labels[:, column]), np.flatnonzero(labels[:, column])
            labels[int(rng.choice(zeros)), column] = True
            labels[int(rng.choice(ones)), column] = False
        codes = labels @ np.array((16, 8, 4, 2, 1))
        law = tuple(F(int(count), len(labels)) for count in np.bincount(codes, minlength=32))
        task = TaskSpec.from_law(law, 5, "nonuniform_stress", metadata={
            "swaps": swaps, "source": "task_b2/part5/search_example.json",
            "generator": "star-preserve-marginals-swap-v1",
        })
        if task.equivalence_key in tasks:
            continue
        tasks[task.equivalence_key] = task
        result = solver.solve(task.full_state())
        odd = odd_uniform_value(result, solver.moments.build(task.full_state()))
        diagnostics.append({"task": task.task_id, "swaps": swaps, "value": result.exact_value, "odd_value": odd})
        if len(tasks) == 16:
            break
    assert len(tasks) == 16 and len({task.profile_id for task in tasks.values()}) == 1
    assert diagnostics[0]["value"] == F(37, 38) and diagnostics[0]["odd_value"] == F(18, 19)
    return TaskBank.create("nonuniform-stress", tasks.values()), diagnostics


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    banks = build_splits(BASE_SEED, **SIZES)
    pilot = banks["pilot"]
    conservative, rows = profile_report("conservative-g07", pilot)
    exact_initial, _ = profile_report("exact-probe-g07", pilot)
    exact_retry, _ = profile_report("exact-retry-g07", pilot)
    assert (conservative["tasks"], conservative["node_budget"], conservative["witness_budget"]) == (256, 16, 4)
    assert exact_initial["node_budget"] == 2000 and exact_retry["node_budget"] == 4000
    assert exact_initial["unresolved"] and exact_retry["unresolved"]
    gains = {
        "at_most_epsilon": sum(F(row["gain"]) <= EPSILON for row in rows),
        "above_epsilon": sum(F(row["gain"]) > EPSILON for row in rows),
        "strictly_nonuniform": sum(F(row["nonuniform_gain"]) > 0 for row in rows),
    }
    assert min(gains["at_most_epsilon"], gains["above_epsilon"]) * 100 >= len(pilot.tasks) * 15
    ordinary_keys = [task.equivalence_key for bank in banks.values() for task in bank.tasks]
    assert len(ordinary_keys) == len(set(ordinary_keys))
    profiles = {split: {task.profile_id for task in bank.tasks} for split, bank in banks.items()}
    assert profiles["test-conditional"] < profiles["train"]
    assert not profiles["train"] & (profiles["validation"] | profiles["test-id"])
    assert not profiles["validation"] & profiles["test-id"]
    stress, stress_diagnostics = stress_bank()
    assert all(task.equivalence_key not in set(ordinary_keys) for task in stress.tasks)
    dataset_manifests = {
        split: write_bank(bank, benchmark_id="general5", seed=BASE_SEED,
                          config={"pilot_size": SIZES["pilot_size"]} if split == "pilot" else SIZES)
        for split, bank in banks.items()
    }
    for split, manifest in dataset_manifests.items():
        assert read_bank(manifest["dataset_id"], benchmark_id="general5") == banks[split]
    stress_manifest = write_bank(stress, benchmark_id="general5", seed=BASE_SEED,
                                 config={"source": "star", "perturbations": [1, 2, 3, 4]})
    external = read_config(EXTENSION / "configs/external_openml.json")
    external_id = external["dataset"]["expected_dataset_id"]
    external_bank = read_bank(external_id, benchmark_id=external["benchmark_id"])
    assert external_bank.split == "external-test"
    protocol = {
        "schema_version": 1, "benchmark_id": "general5", "split": "train", "seed": BASE_SEED,
        "mode": "conservative", "dataset": SIZES, "certification": {"node_budget": 16, "witness_budget": 4},
        "training": {**TRAINING, "train_bank": banks["train"].dataset_id,
                     "validation_bank": banks["validation"].dataset_id},
    }
    path = EXTENSION / "configs/general5_main.json"
    path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    stress_path = EXTENSION / "configs/general5_nonuniform_stress.json"
    stress_path.write_text(json.dumps({
        "schema_version": 1, "benchmark_id": "general5", "split": "nonuniform-stress",
        "mode": protocol["mode"], "certification": protocol["certification"],
        "dataset": {"expected_dataset_id": stress.dataset_id},
    }, indent=2) + "\n", encoding="utf-8")
    assert read_bank(stress.dataset_id, benchmark_id="general5") == stress
    spec_paths = (path, stress_path, EXTENSION / "configs/external_openml.json")
    protocol_hashes = {spec.name: sha256(spec.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       for spec in spec_paths}
    games_between_validation = ceil(TRAINING["interactions"] / TRAINING["validation_every"]) + 1
    projected_states = TRAINING["interactions"] + (
        games_between_validation * len(banks["validation"].tasks) * (1 + conservative["query_mean"])
    )
    runtime = {
        "python": platform.python_version(), "system": platform.platform(), "logical_cpus": os.cpu_count(),
        "ram": memory(), "torch": str(torch.__version__),
        "numeric_versions": {name: version(name) for name in ("numpy", "scipy")},
        "workspace_free_bytes": shutil.disk_usage(EXTENSION).free,
        "conservative_projected_cold_states_per_seed": projected_states,
        "projected_seconds_per_seed_at_p50": float(projected_states) * conservative["cold_seconds"]["p50"],
        "projected_seconds_per_seed_at_p95": float(projected_states) * conservative["cold_seconds"]["p95"],
        "projection_scope": "General-five training and validation solver only; assumes all visits cold",
    }
    source_hash = source_snapshot()
    certification = {"profile": "general", "epsilon": EPSILON, "source_sha256": source_hash,
                     **protocol["certification"]}
    (EVIDENCE / "reference.json").write_bytes(encode({
        "profiles": {"conservative": conservative, "exact_initial": exact_initial, "exact_retry": exact_retry},
        "stress_diagnostics": stress_diagnostics, "training_budget": TRAINING, "runtime": runtime,
        "base_reward": -1, "discount": 1, "tolerance": EPSILON, "external_frozen_bank": external_id,
        "source_sha256": source_hash, "normalized_config_sha256": protocol_hashes,
        "certification": certification, "certification_sha256": sha256(encode(certification)).hexdigest(),
        "policies": POLICIES, "random_repeats_per_task": 10,
        "hypothesis": "Graph DQN lowers mean query cost against the strongest validation-selected baseline and Expected1",
        "statistics": {"paired": True, "cluster": "marginal_profile", "bootstrap": 2000, "confidence": 0.95},
    }))
    (EVIDENCE / "pilot_manifest.json").write_bytes(encode({
        "datasets": dataset_manifests, "nonuniform_stress": stress_manifest, "external_test": external_id,
    }))
    (EVIDENCE / "summary.json").write_bytes(encode({
        "protocol": "conservative", "exact": "BLOCKED", "conservative": "PASS",
        "pilot_tasks": len(rows), "gains": gains, "stress_tasks": len(stress.tasks),
        "bank_sizes": {split: len(bank.tasks) for split, bank in banks.items()},
        "initial_unresolved": exact_initial["unresolved"], "retry_unresolved": exact_retry["unresolved"],
        "conservative_unresolved": conservative["unresolved"], "conservative_visits": conservative["visits"],
        "training_interactions": TRAINING["interactions"], "training_seed_count": len(TRAINING["seeds"]),
    }))
    print(f"Exact unresolved: {exact_initial['unresolved']} at 2000 nodes, {exact_retry['unresolved']} at 4000")
    print(f"Conservative: {len(rows)} certified pilot episodes; {gains}; {len(stress.tasks)} stress tasks")
    print(f"Training frozen at {TRAINING['interactions']} accepted interactions per seed under conservative-R")


if __name__ == "__main__":
    main()
