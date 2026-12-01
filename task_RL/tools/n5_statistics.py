"""Compute pre-frozen paired R05 effects and profile-cluster confidence intervals."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import json
from statistics import stdev

from freeze_n5 import EVIDENCE_ROOT, evaluation_root, read_frozen
from train_ablation import local_path, read_json, save
from train_coverage import digest
import numpy as np


def weighted(tasks, name):
    return sum(task["weight"] * task[name] for task in tasks) / sum(task["weight"] for task in tasks)


def quantile(tasks, name, level):
    goal = level * sum(task["weight"] for task in tasks)
    cumulative = F(0)
    for task in sorted(tasks, key=lambda row: row[name]):
        cumulative += task["weight"]
        if cumulative >= goal:
            return task[name]
    raise ValueError("Weighted quantile requires a nonempty frozen task split")


def bootstrap(tasks, settings, split_number):
    clusters = defaultdict(list)
    for task in tasks:
        clusters[task["profile_id"]].append(task)
    parts = [clusters[cluster] for cluster in sorted(clusters)]
    masses = np.asarray([float(sum(task["weight"] for task in rows)) for rows in parts])
    totals = np.asarray([float(sum(task["weight"] * task["delta"] for task in rows)) for rows in parts])
    rng = np.random.default_rng(settings["seed"] + split_number)
    draw = rng.integers(len(parts), size=(settings["replicates"], len(parts)))
    estimates = totals[draw].sum(axis=1) / masses[draw].sum(axis=1)
    alpha = (1 - settings["ci"]) / 2
    lower, upper = np.quantile(estimates, [alpha, 1 - alpha], method="linear")
    return {"unit": "profile_id", "clusters": len(parts), "replicates": settings["replicates"],
            "seed": settings["seed"] + split_number, "ci": settings["ci"], "lower": float(lower), "upper": float(upper)}


def pair_tasks(episodes, seeds):
    paired = defaultdict(dict)
    for row in episodes:
        paired[row["index"]][(row["group"], row["seed"])] = row
    tasks = []
    for index in sorted(paired):
        rows = paired[index]
        old, new = ([rows[(group, seed)]["actual_cost"] for seed in seeds] for group in ("old", "new"))
        meta = rows[("old", seeds[0])]
        n = len(seeds)
        task = {"index": index, "task_id": meta["task_id"], "family": meta["family"], "profile_id": meta["profile_id"],
                "source": meta["source"], "weight": F(meta["prior"]), "old_per_seed": dict(zip(seeds, old)),
                "new_per_seed": dict(zip(seeds, new)), "old_mean": F(sum(old), n), "new_mean": F(sum(new), n),
                "delta": F(sum(old) - sum(new), n), "old_full": F(old.count(10), n), "new_full": F(new.count(10), n)}
        tasks.append(task)
    return tasks


def group_metrics(tasks, episodes, group):
    rows = [row for row in episodes if row["group"] == group]
    mean_key = f"{group}_mean"
    total_states = sum(row["actual_cost"] + 1 for row in rows)
    unresolved = sum(row["unresolved"] for row in rows)
    return {"planned": len(rows), "certified": len(rows), "success_rate": "1", "mean": str(weighted(tasks, mean_key)),
            "p50": str(quantile(tasks, mean_key, F(1, 2))), "p95": str(quantile(tasks, mean_key, F(19, 20))),
            "max_task_mean": str(max(task[mean_key] for task in tasks)), "max_episode_cost": max(row["actual_cost"] for row in rows),
            "full_query_rate": str(weighted(tasks, f"{group}_full")), "zero_query_episodes": sum(not row["actual_cost"] for row in rows),
            "unresolved": unresolved, "assessed_states": total_states, "unresolved_rate": str(F(unresolved, total_states)),
            "episode_seconds_sum": sum(row["wall_seconds"] for row in rows),
            "cpu_certification_seconds_sum": sum(row["cpu_certification_seconds"] for row in rows),
            "cpu_inference_seconds_sum": sum(row["cpu_inference_seconds"] for row in rows),
            "gpu_inference_seconds_sum": sum(row["gpu_inference_seconds"] for row in rows)}


def subgroup(tasks, key):
    results = {}
    for value in sorted({task[key] for task in tasks if task[key] is not None}):
        rows = [task for task in tasks if task[key] == value]
        results[value] = {"tasks": len(rows), "old_mean": str(weighted(rows, "old_mean")),
                          "new_mean": str(weighted(rows, "new_mean")), "old_minus_new": str(weighted(rows, "delta"))}
    return results


def per_seed(tasks, seeds):
    effects = []
    for seed in seeds:
        old = sum(task["weight"] * task["old_per_seed"][seed] for task in tasks)
        new = sum(task["weight"] * task["new_per_seed"][seed] for task in tasks)
        effects.append({"seed": seed, "old_mean": str(old), "new_mean": str(new), "old_minus_new": str(old - new)})
    values = [float(F(row["old_minus_new"])) for row in effects]
    return {"paired": effects, "sample_sd": stdev(values), "min": min(values), "max": max(values)}


def write_csv(path, tasks, seeds):
    temporary = path.with_suffix(".tmp")
    labels = ["index", "task_id", "family", "profile_id", "source", "weight", "old_mean", "new_mean", "delta"]
    fields = labels + [f"{method}_{seed}" for method in ("old", "new") for seed in seeds]
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for task in tasks:
            row = {name: task[name] for name in labels}
            row.update({f"{method}_{seed}": task[f"{method}_per_seed"][seed] for method in ("old", "new") for seed in seeds})
            writer.writerow(row)
    temporary.replace(path)


def main():
    freeze = read_frozen()
    root = evaluation_root(freeze)
    verified = read_json(root / "verification.json")
    if verified["freeze_id"] != freeze["freeze_id"] or not verified["complete_success"]:
        raise ValueError("R05 formal statistics require complete certification of the original denominator")
    split_stats = {}
    for split_number, entry in enumerate(verified["splits"]):
        split = entry["split"]
        split_root = root / "splits" / split
        ledger = split_root / "episodes.jsonl"
        if digest(ledger) != entry["ledger_sha256"]:
            raise ValueError("Verified split episode ledger changed before statistics")
        episodes = [json.loads(line) for line in ledger.read_bytes().splitlines()]
        if len(episodes) != entry["planned"] or Counter(row["status"] for row in episodes) != {"certified": len(episodes)}:
            raise ValueError("Only formally verified, complete R05 episodes enter cost statistics")
        tasks = pair_tasks(episodes, freeze["seeds"])
        if len(tasks) != entry["tasks"] or sum(task["weight"] for task in tasks) != 1:
            raise ValueError("Paired analysis does not preserve the original task prior")
        write_csv(split_root / "per_task.csv", tasks, freeze["seeds"])
        metrics = {"tasks": len(tasks), "episodes": len(episodes), "old_minus_new": str(weighted(tasks, "delta")),
                   "groups": {group: group_metrics(tasks, episodes, group) for group in ("old", "new")},
                   "seed_variation": per_seed(tasks, freeze["seeds"]), "family": subgroup(tasks, "family"),
                   "analysis_csv_sha256": digest(split_root / "per_task.csv")}
        if split == "external-test":
            metrics["sources"] = subgroup(tasks, "source")
            if set(metrics["sources"]) != set(freeze["statistics"]["external_sources"]):
                raise ValueError("External paired rows do not contain the two frozen sources")
            metrics["external_task_pairs"] = [{key: str(value) if isinstance(value, F) else value for key, value in task.items()}
                                               for task in tasks]
        else:
            metrics["cluster_bootstrap"] = bootstrap(tasks, freeze["statistics"], split_number)
        save(split_root / "summary.json", metrics)
        split_stats[split] = metrics
        print(f"R05 {split}: {metrics['old_minus_new']} old minus new, {len(episodes)} matched episodes", flush=True)
    primary = split_stats[freeze["statistics"]["primary_split"]]
    outcome = "NO_IMPROVEMENT"
    if F(primary["old_minus_new"]) > 0:
        outcome = "IMPROVED" if primary["cluster_bootstrap"]["lower"] > 0 else "INCONCLUSIVE"
    statistics = {"freeze_id": freeze["freeze_id"], "primary_split": freeze["statistics"]["primary_split"],
                  "research_outcome": outcome, "splits": split_stats, "verified_sha256": digest(root / "verification.json")}
    save(root / "statistics.json", statistics)
    save(f"{EVIDENCE_ROOT}/statistics.json", statistics)


if __name__ == "__main__":
    main()
