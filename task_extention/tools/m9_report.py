"""Rebuild paired M9 metrics from durable episode and solver ledgers."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
import json
from statistics import stdev

import numpy as np

from m8_training import EXTENSION, load, save
from m9_evaluation import RUNS, WORK, formal_jobs, reference_jobs
from rl_query.benchmarks.general import default_registry


EVIDENCE = EXTENSION / "artifacts/verification/G09"


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def nearest(values, quantile):
    return np.quantile(values, quantile, method="higher")


def collect(jobs):
    cases = {}
    for job in jobs:
        key = job["benchmark"], job["split"]
        entry = cases.setdefault(key, {
            "mode": job["mode"], "dataset_id": job["dataset"], "tasks": {},
            "planned": set(), "episodes": {}, "solver": {}, "ledgers": {}, "incomplete_groups": [],
        })
        labels = (*job["baselines"], *(model["label"] for model in job["models"]))
        expected = {
            (row["task_id"], label, repeat) for row, _ in job["tasks"]
            for label in labels for repeat in range(10 if label == "random" else 1)
        }
        entry["planned"].update(expected)
        for task, weight in job["tasks"]:
            entry["tasks"][task["task_id"]] = {
                "profile": task["profile_id"], "family": task["family"],
                "source": task["metadata"].get("source"), "weight": F(weight),
            }
        path = WORK / "jobs" / f"{job['key']}.json"
        if not path.exists():
            entry["incomplete_groups"].append(job["key"])
            continue
        record = load(path)
        if record["job"] != job["identity"]:
            raise ValueError(f"Scope or frozen assets changed for {job['key']}")
        committed = {tuple(identity) for identity in record["completed"]}
        if not committed <= expected or record["expected"] != len(expected):
            raise ValueError(f"Unexpected committed episodes for {job['key']}")
        if not record["complete"]:
            entry["incomplete_groups"].append(job["key"])
        for segment in record["segments"]:
            directory = RUNS / segment
            limit = record.get("segment_episodes", {}).get(segment)
            for filename, dest in (("episodes.jsonl", "episodes"), ("solver_stats.jsonl", "solver")):
                file = directory / filename
                entry["ledgers"][f"{segment}/{filename}"] = sha256(file.read_bytes()).hexdigest()
                for index, row in enumerate(read_lines(file)):
                    if limit is not None and index >= limit:
                        break
                    identity = row["task_id"], row["policy"], row["repetition"]
                    if identity not in committed:
                        raise ValueError(f"Uncommitted episode in {file}")
                    if identity in entry[dest]:
                        raise ValueError(f"Duplicate paired episode {identity}")
                    if row["dataset_id"] != job["dataset"] or row["cert_mode"] != job["mode"]:
                        raise ValueError(f"Episode protocol differs for {identity}")
                    entry[dest][identity] = row
        if committed - set(entry["episodes"]) or committed - set(entry["solver"]):
            raise ValueError(f"Ledger omits committed episodes for {job['key']}")
    return cases


def weighted(values, tasks):
    return sum(value * tasks[task]["weight"] for task, value in values.items()) / sum(
        tasks[task]["weight"] for task in values
    )


def by_policy(entry, keep_tasks):
    labels = sorted({identity[1] for identity in entry["planned"]})
    metrics, paired = {}, {}
    for label in labels:
        expected = {identity for identity in entry["planned"] if identity[1] == label and identity[0] in keep_tasks}
        seen = [entry["episodes"][identity] for identity in expected if identity in entry["episodes"]]
        solver = [entry["solver"][identity] for identity in expected if identity in entry["solver"]]
        counts = Counter(row["status"] for row in seen)
        counts["missing"] = len(expected) - len(seen)
        cost = [row["total_cost"] for row in seen]
        success = len(expected) == len(seen) and counts["certified"] == len(expected)
        result = {
            "planned": len(expected), "observed": len(seen), "statuses": dict(counts),
            "mean_cost": None, "zero_cost": sum(row["status"] == "certified" and row["total_cost"] == 0 for row in seen),
            "actual_queries": sum(cost), "unresolved_states": sum(row["unresolved_count"] for row in seen),
            "actual_states": sum(1 + value for value in cost),
            "hypothetical_calls": sum(row["hypothetical_requests"] for row in solver),
            "prediction_fallbacks": sum(row["prediction_fallbacks"] for row in solver),
            "online_seconds": sum(row["episode_seconds"] for row in solver),
        }
        if success:
            per_task = defaultdict(list)
            for row in seen:
                per_task[row["task_id"]].append(row)
                if not row["proof_ref"]:
                    raise ValueError("Certified evaluation episode lacks a stopping proof")

            def task_mean(field):
                return {task: sum(F(row[field]) for row in rows) / len(rows) for task, rows in per_task.items()}

            task_cost = task_mean("total_cost")
            paired[label] = task_cost
            costs = list(task_cost.values())
            recovered = []
            no_available_gain = 0
            for row in seen:
                start = F(row["budget_curve"][0])
                final = F(row["final_lower"])
                available = final + F(row["offline_gap"]) - start
                if available:
                    recovered.append((row["task_id"], (final - start) / available))
                else:
                    no_available_gain += 1
            gain_by_task = defaultdict(list)
            for task, value in recovered:
                gain_by_task[task].append(value)
            result.update(
                mean_cost=weighted(task_cost, entry["tasks"]),
                median=nearest(costs, 0.5), p90=nearest(costs, 0.9), p95=nearest(costs, 0.95),
                maximum=max(costs), worst_episode_cost=max(cost), no_available_gain=no_available_gain,
                normalized_recovery=weighted({task: sum(values) / len(values) for task, values in gain_by_task.items()},
                                             entry["tasks"]) if gain_by_task else None,
                offline_gap=weighted(task_mean("offline_gap"), entry["tasks"]),
                final_lower=weighted(task_mean("final_lower"), entry["tasks"]),
                budget_curve=tuple(weighted({
                    task: sum(F(row["budget_curve"][point]) for row in rows) / len(rows)
                    for task, rows in per_task.items()
                }, entry["tasks"]) for point in range(len(seen[0]["budget_curve"]))),
            )
        metrics[label] = result
    return metrics, paired


def compare(first, second, tasks, *, bootstrap):
    assert first.keys() == second.keys()
    differences = {task: first[task] - second[task] for task in first}
    result = {"paired_tasks": len(differences), "mean_cost_difference": weighted(differences, tasks)}
    if bootstrap:
        groups = defaultdict(list)
        for task in differences:
            groups[tasks[task]["profile"]].append(task)
        totals = np.array([float(sum(differences[task] * tasks[task]["weight"] for task in group))
                           for _, group in sorted(groups.items())])
        weights = np.array([float(sum(tasks[task]["weight"] for task in group))
                            for _, group in sorted(groups.items())])
        choices = np.random.default_rng(20261129).integers(len(groups), size=(2000, len(groups)))
        values = totals[choices].sum(axis=1) / weights[choices].sum(axis=1)
        result["profile_clusters"] = len(groups)
        result["ci95"] = np.quantile(values, [0.025, 0.975]).tolist()
    return result


def summarize(cases, registry, baseline):
    summary = {}
    for (name, split), entry in cases.items():
        metrics, paired = by_policy(entry, set(entry["tasks"]))
        spec = registry.get(name).spec()
        comparisons = {}
        splits = {}
        for field in ("family", "source"):
            groups = defaultdict(set)
            for task, row in entry["tasks"].items():
                if row[field] is not None:
                    groups[row[field]].add(task)
            splits.update({f"{field}:{label}": by_policy(entry, tasks)[0] for label, tasks in groups.items()})
        for label in sorted(paired):
            if not label.startswith("graph_dqn"):
                continue
            for other in {baseline, "expected1"} & paired.keys():
                comparisons[f"{label}_minus_{other}"] = compare(
                    paired[label], paired[other], entry["tasks"], bootstrap=split != "external-test",
                )
        if entry["mode"] == "exact" and spec.reference and "adaptive_mean" in spec.reference.values:
            optimum = spec.reference.values["adaptive_mean"]
            for row in metrics.values():
                if row["mean_cost"] is not None:
                    row["dp_regret"] = row["mean_cost"] - optimum
        seeds = {label: row["mean_cost"] for label, row in metrics.items()
                 if label.startswith("graph_dqn_s") and row["mean_cost"] is not None}
        dispersion = {"per_seed": seeds}
        if len(seeds) >= 2:
            dispersion["sample_standard_deviation"] = stdev(float(value) for value in seeds.values())
        summary[f"{name}:{split}"] = {
            "dataset_id": entry["dataset_id"], "mode": entry["mode"], "task_count": len(entry["tasks"]),
            "incomplete_groups": entry["incomplete_groups"], "metrics": metrics,
            "stratified": splits, "comparisons": comparisons, "graph_seed_dispersion": dispersion,
            "ledger_sha256": entry["ledgers"],
            "complete": not entry["incomplete_groups"] and all(row["mean_cost"] is not None for row in metrics.values()),
        }
    return summary


def write_table(path, cases):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "mode", "policy", "observed", "planned", "mean_cost", "p95", "unresolved_states"))
        for name, case in cases.items():
            for policy, row in case["metrics"].items():
                writer.writerow((name, case["mode"], policy, row["observed"], row["planned"],
                                 row["mean_cost"], row.get("p95"), row["unresolved_states"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("references", "all"))
    args = parser.parse_args()
    registry = default_registry()
    jobs = list(reference_jobs(registry))
    baseline = None
    if args.scope == "all":
        jobs.extend(formal_jobs(registry, external=False))
        jobs.extend(formal_jobs(registry, external=True))
        baseline = load(EXTENSION / "artifacts/verification/G08/reference.json")["strongest_validation_baseline"]
    cases = summarize(collect(jobs), registry, baseline)
    complete = all(case["complete"] for case in cases.values())
    output = EVIDENCE if args.scope == "all" and complete else WORK
    output.mkdir(parents=True, exist_ok=True)
    reference = {"strongest_validation_baseline": baseline, "cases": cases}
    if args.scope == "all":
        reference["E0"] = load(WORK / "math/summary.json")
        reference["extensions"] = {"E3": "DEFERRED", "E4": "DEFERRED", "additional_tolerances": "DEFERRED"}
        reference["external_scope"] = "Finite holdout empirical moments; descriptive per source"
    save(output / "reference.json", reference)
    write_table(output / "metrics.csv", cases)
    save(output / "summary.json", {"complete": complete,
                                     "protocol": "conservative-R" if args.scope == "all" else "exact-references",
                                     "cases": {name: case["complete"] for name, case in cases.items()}})
    print({name: case["complete"] for name, case in cases.items()})
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
