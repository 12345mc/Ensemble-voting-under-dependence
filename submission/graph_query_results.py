"""Recompute the frozen five- and seven-classifier results from exRL observations."""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "task_b2/research_extension/graph_results"
SEEDS = (11, 22, 33, 44, 55)


def profile_interval(rows, delta, prior, seed):
    """Resample full marginal profiles with their original task weights (Appendix E)."""
    profiles = [row["profile_id"] for row in rows]
    _, membership = np.unique(profiles, return_inverse=True)
    mass = np.bincount(membership, weights=prior)
    savings = np.bincount(membership, weights=prior * delta)
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(mass), size=(2000, len(mass)))
    estimates = savings[sample].sum(axis=1) / mass[sample].sum(axis=1)
    return np.quantile(estimates, [.025, .975])


def frozen_five():
    banks = defaultdict(list)
    with (DATA / "n5-costs.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            banks[row["split"]].append(row)

    print("Frozen Graph Double DQN: mean queries over five matched seeds")
    print("Split                Tasks    Legacy   Revised    Saving    95% profile interval")
    family_savings = {}
    splits = [("test-id", 384, 20261201), ("test-conditional", 384, 20261202),
              ("test-ood", 256, 20261203), ("external-test", 20, None)]
    for split, count, bootstrap_seed in splits:
        rows = banks[split]
        if len(rows) != count or len({row["task_id"] for row in rows}) != count:
            raise ValueError(f"Incomplete or duplicate tasks in {split}")
        weights = [Fraction(row["weight"]) for row in rows]
        if min(weights) <= 0 or sum(weights) != 1:
            raise ValueError(f"Invalid task weights in {split}")
        prior = np.array(weights, dtype=float)
        old, new = (np.array([[int(row[f"{group}_{s}"]) for s in SEEDS] for row in rows])
                    for group in ("old", "new"))
        delta = (old - new).mean(axis=1)
        old_mean, new_mean = prior @ old.mean(axis=1), prior @ new.mean(axis=1)
        interval = "descriptive"
        if bootstrap_seed is not None:
            lo, hi = profile_interval(rows, delta, prior, bootstrap_seed)
            interval = f"[{lo:.3f}, {hi:.3f}]"
        print(f"{split:19s} {count:4d} {old_mean:9.4f} {new_mean:9.4f}"
              f" {prior @ delta:9.3f}    {interval}")
        if split == "test-id":
            print(f"  ID: {old_mean:.3f} to {new_mean:.3f}; "
                  f"{(old-new).sum()} fewer queries across {old.size} matched episodes.")
        if split in ("test-id", "test-ood"):
            families = np.array([row["family"] for row in rows])
            for family in sorted(set(families)):
                mask = families == family
                family_savings[family, split] = np.average(delta[mask], weights=prior[mask])
    print("Paired saving by family       ID    Shifted")
    for family in ("F1", "F2", "F3", "F4"):
        print(f"{family:24s} {family_savings[family, 'test-id']:7.3f}"
              f" {family_savings[family, 'test-ood']:10.3f}")


def episode_mean(evaluation, locations):
    episodes = evaluation["episodes"]
    tasks = {row["task"] for row in episodes}
    if len(episodes) != len(locations) or tasks != locations or evaluation["certified"] != len(tasks):
        raise ValueError("A checkpoint does not cover every hidden location exactly once")
    for row in episodes:
        actions = row["actions"]
        if (row["cost"] != len(actions) or len(set(actions)) != len(actions)
                or row["proof"] != "zero_triangle" or Fraction(row["prior"]) != Fraction(1, len(tasks))):
            raise ValueError(f"Unexpected hidden-triple record for task {row['task']}")
    cost = Fraction(sum(row["cost"] for row in episodes), len(tasks))
    if cost != Fraction(evaluation["mean"]):
        raise ValueError("Per-location costs disagree with the recorded checkpoint mean")
    return cost


def transfer_seven():
    data = json.loads((DATA / "training.json").read_text(encoding="utf-8"))
    zero_shot = data["zero_shot"]
    locations = {row["task"] for row in zero_shot[0]["evaluation"]["episodes"]}
    if len(locations) != 35 or sorted(row["seed"] for row in zero_shot) != list(SEEDS):
        raise ValueError("Expected five paired seeds and all 35 hidden triples")
    costs = defaultdict(list)
    reached = {"direct": [], "transfer": []}
    target = Fraction(44, 5)
    zero = {row["seed"]: episode_mean(row["evaluation"], locations) for row in zero_shot}
    costs["transfer", 0] = list(zero.values())
    for variant in reached:
        runs = data["trials"][variant]
        if sorted(r["scope"]["seed"] for r in runs) != list(SEEDS):
            raise ValueError(f"Missing or duplicate {variant} seed")
        for run in runs:
            observed = []
            if variant == "transfer":
                observed.append((0, 0, zero[run["scope"]["seed"]]))
            for checkpoint in sorted(run["checkpoints"], key=lambda c: c["budget"]):
                cost = episode_mean(checkpoint["validation"]["b3_hidden_7"], locations)
                costs[variant, checkpoint["budget"]].append(cost)
                observed.append((checkpoint["budget"], checkpoint["queries"], cost))
            reached[variant].append(next((budget, queries) for budget, queries, cost in observed
                                         if cost <= target))

    print("Uniform hidden triple: mean evaluation queries +/- sample SD across five seeds")
    print("Target budget        Scratch          Fine-tuning")
    for budget in (0, 10000, 25000, 50000):
        columns = []
        for variant in ("direct", "transfer"):
            values = costs[variant, budget]
            columns.append(f"{float(mean(values)):.3f} +/- {stdev(values):.3f}" if values else "   ---")
        print(f"{budget:8d}       {columns[0]:17s}{columns[1]}")
    source_queries = sum(max(c["queries"] for c in run["checkpoints"])
                         for run in data["trials"]["pretrain"])
    scratch, transfer = (sum(queries for _, queries in reached[variant]) for variant in ("direct", "transfer"))
    print("Actual training queries to the first observed checkpoint with mean cost <= 8.8:")
    for variant, hits in reached.items():
        print(f"  First observed budgets ({variant}):", ", ".join(str(b) for b, _ in hits))
    print(f"  Scratch: {scratch:,} target queries")
    print(f"  Fine-tuning: {transfer:,} target + {source_queries:,} source = "
          f"{transfer + source_queries:,} total")
