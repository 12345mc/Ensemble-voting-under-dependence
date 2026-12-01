"""Rebuild paired M9 metrics from durable episode and solver ledgers."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
from hashlib import sha256
import json
from itertools import islice
from statistics import stdev
import subprocess
import sys

import numpy as np

from m8_training import EXTENSION, frozen_evidence, load, save
from m9_evaluation import RUNS, WORK, formal_jobs, reference_jobs
from rl_query.benchmarks.general import default_registry
from rl_query.core import EdgeIndex, InformationState
from rl_query.experiments.evidence import replay_proof
from rl_query.solver.robust import RobustSolver
from rl_query.solver.rules import rule_index
from rl_query.tasks import TaskSpec


EVIDENCE = EXTENSION / "artifacts/verification/G09"


def ledger(path, limit):
    digest = sha256()
    rows = []
    with path.open("rb") as stream:
        for line in islice(stream, limit):
            digest.update(line)
            rows.append(json.loads(line))
    if limit is not None and len(rows) != limit:
        raise ValueError(f"Ledger prefix is incomplete: {path}")
    return rows, digest.hexdigest()


def bind_trace(directory, episode, steps, task, epsilon, proofs):
    state = InformationState(task.public_marginals())
    moments = task.full_moments()
    index = EdgeIndex(task.n)
    initial = episode.get("initial_proof_ref")
    if F(episode["cert_epsilon"]) != epsilon or (initial and proofs[initial][0] != state.key()):
        raise ValueError(f"Initial proof or tolerance disagrees with the frozen task: {directory}")
    curve = [proofs[initial][1] if initial else None]
    unresolved = int(bool(initial and proofs[initial][4] == "UNRESOLVED"))
    if len(steps) != episode["total_cost"] or episode["return"] != -len(steps):
        raise ValueError(f"Episode cost or return disagrees with the query ledger: {directory}")
    for number, (step, query) in enumerate(zip(steps, episode["queries"], strict=True), start=1):
        edge = tuple(query)
        action = index.to_action(edge)
        previous = state.key()
        state = state.reveal(edge, moments[action])
        if (step["step"] != number or tuple(step["edge"]) != edge or step["action"] != action
                or F(step["q"]) != moments[action] or step["cost"] != 1 or step["reward"] != -1
                or step["before"] != previous or step["after"] != state.key()):
            raise ValueError(f"Query ledger disagrees with the frozen task: {directory}")
        if step.get("proof_ref"):
            key, lower, upper, _, status = proofs[step["proof_ref"]]
            if (key, lower, upper, status, status == "PASS") != (
                state.key(), step["v_lower"], step["v_upper"], step["cert_status"], step["terminated"]
            ):
                raise ValueError(f"Transition proof disagrees with its ledger row: {directory}")
            unresolved += int(status == "UNRESOLVED")
        curve.append(step["v_lower"])
    if episode.get("proof_ref"):
        key, lower, upper, rule, _ = proofs[episode["proof_ref"]]
        if (key, lower, upper, rule) != (state.key(), episode["final_lower"], episode["final_upper"],
                                        episode["final_rule"]):
            raise ValueError(f"Final proof disagrees with its ledger row: {directory}")
    held = curve[-1] if episode["status"] == "certified" else None
    if initial is None:
        curve = [None]
    if (episode["budget_curve"] != curve + [held] * (len(index.edges) + 1 - len(curve))
            or episode["unresolved_count"] != unresolved):
        raise ValueError(f"Budget or unresolved counts disagree with the proof ledger: {directory}")


def verify_segment(directory, limit, *, tasks, epsilon, require_work=False):
    episodes, episode_hash = ledger(directory / "episodes.jsonl", limit)
    solver, solver_hash = ledger(directory / "solver_stats.jsonl", limit)
    transitions, transition_hash = ledger(
        directory / "transitions.jsonl", sum(len(row["queries"]) for row in episodes) if limit is not None else None
    )
    grouped = defaultdict(list)
    for row in transitions:
        grouped[(row["task_id"], row["policy"], row["repetition"])].append(row)
    counts = Counter({identity: len(rows) for identity, rows in grouped.items()})
    expected = Counter({(row["task_id"], row["policy"], row["repetition"]): len(row["queries"])
                        for row in episodes})
    if counts != expected:
        raise ValueError(f"Transition ledger disagrees with episode queries: {directory}")
    rows = [*episodes, *transitions]
    proofs = {row[name] for row in rows for name in ("proof_ref", "initial_proof_ref") if row.get(name)}
    stopping = {row.get("proof_ref") for row in rows if row.get("status") == "certified" or row.get("terminated")}
    if None in stopping or not all(
        replay_proof(directory / "proofs", ref, require_pass=ref in stopping) for ref in sorted(proofs)
    ):
        raise ValueError(f"Committed prefix has missing or invalid proofs: {directory}")
    headers = {}
    for ref in proofs:
        record = load(directory / "proofs" / f"{ref}.json")
        if F(record["epsilon"]) != epsilon:
            raise ValueError(f"Proof tolerance disagrees with the frozen run: {directory}")
        robust = record["robust"]
        headers[ref] = (robust["proof"]["state_key"], robust["lower"], robust["upper"],
                        robust["rule_id"], record["certification"]["status"])
    for row in episodes:
        identity = row["task_id"], row["policy"], row["repetition"]
        bind_trace(directory, row, grouped.get(identity, ()), tasks[row["task_id"]], epsilon, headers)
    streams = {"episodes": episodes, "solver": solver, "work": []}
    digests = {
        "episodes.jsonl": episode_hash, "solver_stats.jsonl": solver_hash, "transitions.jsonl": transition_hash,
    }
    work = directory / "solver_work.jsonl"
    if require_work or work.is_file():
        streams["work"], digests[work.name] = ledger(work, limit)
        fields = ("task_id", "policy", "repetition")
        if any(tuple(row[field] for field in fields) != tuple(episode[field] for field in fields)
               for row, episode in zip(streams["work"], episodes, strict=True)):
            raise ValueError(f"Solver work ledger does not match episode order: {directory}")
    return streams, digests, len(proofs)


def task_quantile(values, tasks, quantile):
    ordered = sorted((value, tasks[task]["weight"]) for task, value in values.items())
    threshold = quantile * sum(weight for _, weight in ordered)
    cumulative = F(0)
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return value
    raise ValueError("Cannot compute a quantile without task weight")


def collect(jobs):
    cases = {}
    for job in jobs:
        key = job["benchmark"], job["split"]
        entry = cases.setdefault(key, {
            "mode": job["mode"], "dataset_id": job["dataset"], "tasks": {},
            "planned": set(), "episodes": {}, "solver": {}, "work": {}, "ledgers": {}, "incomplete_groups": [],
            "proofs_replayed": 0,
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
                "input": task,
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
        tasks = {row["task_id"]: TaskSpec(**row) for row, _ in job["tasks"]}
        for segment in record["segments"]:
            directory = RUNS / segment
            limit = record.get("segment_episodes", {}).get(segment)
            config = load(directory / "effective_config.json")
            provenance = load(directory / "provenance.json")
            if (provenance != {"source_sha256": record["source_sha256"], "job_sha256": job["identity"]}
                    or config["run_id"] != segment or config["scope"] != job["key"]
                    or config["checkpoint_sha256"] != {model["label"]: model["sha256"] for model in job["models"]}
                    or config["certification"] != job["certification"] or config["seed"] != job["seed"]):
                raise ValueError(f"Segment provenance disagrees with the frozen job: {directory}")
            segments, digests, proof_count = verify_segment(directory, limit, tasks=tasks, epsilon=F(job["epsilon"]),
                                                             require_work=job["mode"] == "conservative")
            digests.update({name: sha256((directory / name).read_bytes()).hexdigest()
                            for name in ("effective_config.json", "provenance.json")})
            entry["proofs_replayed"] += proof_count
            entry["ledgers"].update({f"{segment}/{name}": digest for name, digest in digests.items()})
            for dest, rows in segments.items():
                for row in rows:
                    identity = row["task_id"], row["policy"], row["repetition"]
                    if identity not in committed:
                        raise ValueError(f"Uncommitted episode in {directory}")
                    if identity in entry[dest]:
                        raise ValueError(f"Duplicate paired episode {identity}")
                    if dest != "work" and (row["dataset_id"] != job["dataset"] or row["cert_mode"] != job["mode"]):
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
        work = [entry["work"][identity] for identity in expected if identity in entry["work"]]
        counters = Counter()
        for row in work:
            counters.update(row["online_work"])
        counts = Counter(row["status"] for row in seen)
        counts["missing"] = len(expected) - len(seen)
        cost = [row["total_cost"] for row in seen]
        actual_states = len(seen) + sum(cost)
        unresolved = sum(row["unresolved_count"] for row in seen)
        success = len(expected) == len(seen) and counts["certified"] == len(expected)
        result = {
            "planned": len(expected), "observed": len(seen), "statuses": dict(counts),
            "mean_cost": None, "zero_cost": sum(row["status"] == "certified" and row["total_cost"] == 0 for row in seen),
            "certified_fraction": F(counts["certified"], len(expected)),
            "actual_queries": sum(cost), "unresolved_states": unresolved, "actual_states": actual_states,
            "unresolved_fraction": F(unresolved, actual_states) if actual_states else None,
            "failure_reasons": dict(Counter(row["failure_reason"] for row in seen if row["failure_reason"])),
            "hypothetical_calls": sum(row["hypothetical_requests"] for row in solver),
            "public_interval_calls": sum(row["public_interval_requests"] for row in solver),
            "prediction_fallbacks": sum(row["prediction_fallbacks"] for row in solver),
            "online_seconds": sum(row["episode_seconds"] for row in solver),
            "solver_work_episodes": len(work), "online_solver_work": dict(counters),
            "offline_diagnostic_seconds": sum(row["offline_diagnostic_seconds"] for row in work) if work else None,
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
                median=task_quantile(task_cost, entry["tasks"], F(1, 2)),
                p90=task_quantile(task_cost, entry["tasks"], F(9, 10)),
                p95=task_quantile(task_cost, entry["tasks"], F(19, 20)),
                maximum=max(task_cost.values()), worst_episode_cost=max(cost), no_available_gain=no_available_gain,
                normalized_recovery=weighted({task: sum(values) / len(values) for task, values in gain_by_task.items()},
                                             entry["tasks"]) if gain_by_task else None,
                offline_gap=weighted(task_mean("offline_gap"), entry["tasks"]),
                final_lower=weighted(task_mean("final_lower"), entry["tasks"]),
                final_upper=weighted(task_mean("final_upper"), entry["tasks"]),
                budget_curve=tuple(weighted({
                    task: sum(F(row["budget_curve"][point]) for row in rows) / len(rows)
                    for task, rows in per_task.items()
                }, entry["tasks"]) for point in range(len(seen[0]["budget_curve"]))),
            )
        metrics[label] = result
    return metrics, paired


def compare(first, second, tasks, *, bootstrap):
    if first.keys() != second.keys():
        raise ValueError("Paired policies have different task coverage")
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
        lower, upper = np.quantile(values, [0.025, 0.975]).tolist()
        result["ci95"] = [lower, upper]
        result["conclusion"] = ("lower_cost" if upper < 0 else
                                "higher_cost" if lower > 0 else "advantage_not_established")
    return result


def compare_graph(paired, tasks, baseline, *, bootstrap):
    return {
        f"{label}_minus_{other}": compare(values, paired[other], tasks, bootstrap=bootstrap)
        for label, values in sorted(paired.items()) if label.startswith("graph_dqn")
        for other in sorted({baseline, "expected1"} & paired.keys())
    }


def full_information_gains(tasks):
    solver = RobustSolver()
    gains = {}
    for ident, evidence in tasks.items():
        task = TaskSpec(**evidence["input"])
        state = task.full_state()
        full = solver.solve(state)
        system = solver.moments.build(state)
        catalogue = rule_index(task.n)
        best_equal = max(
            proof.lower(system.problem(catalogue[rule].payoff))
            for rule, proof in full.proof.rules
            if len({weight for weight in catalogue[rule].weights if weight}) == 1
        )
        gains[ident] = {"nonuniform_gain": full.exact_value - best_equal,
                        "query_gain": full.exact_value - max(state.p)}
    return gains


def summarize_gains(gains, tasks, selected):
    return {
        "mean_nonuniform_gain": weighted({task: gains[task]["nonuniform_gain"] for task in selected}, tasks),
        "share_with_strict_nonuniform_gain": weighted(
            {task: F(gains[task]["nonuniform_gain"] > 0) for task in selected}, tasks
        ),
        "share_with_zero_query_gain": weighted(
            {task: F(gains[task]["query_gain"] == 0) for task in selected}, tasks
        ),
    }


def summarize(cases, registry, baseline):
    summary = {}
    for (name, split), entry in cases.items():
        metrics, paired = by_policy(entry, set(entry["tasks"]))
        spec = registry.get(name).spec()
        splits = {}
        stratified_comparisons = {}
        task_gains = {}
        groups_by_field = {}
        for field in ("family", "profile", "source"):
            groups = defaultdict(set)
            for task, row in entry["tasks"].items():
                if row[field] is not None:
                    groups[row[field]].add(task)
            for label, tasks in groups.items():
                group = f"{field}:{label}"
                groups_by_field[group] = tasks
                splits[group], group_pairs = by_policy(entry, tasks)
                if field == "source":
                    stratified_comparisons[group] = compare_graph(group_pairs, entry["tasks"], baseline, bootstrap=False)
        if not entry["incomplete_groups"] and any(paired):
            gains = full_information_gains(entry["tasks"])
            task_gains = {"overall": summarize_gains(gains, entry["tasks"], set(gains)),
                          "stratified": {label: summarize_gains(gains, entry["tasks"], tasks)
                                         for label, tasks in groups_by_field.items()}}
        comparisons = compare_graph(paired, entry["tasks"], baseline, bootstrap=split != "external-test")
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
            "stratified": splits, "comparisons": comparisons, "stratified_comparisons": stratified_comparisons,
            "graph_seed_dispersion": dispersion,
            "full_information_gains": task_gains,
            "ledger_sha256": entry["ledgers"], "proofs_replayed": entry["proofs_replayed"],
            "complete": not entry["incomplete_groups"] and all(row["mean_cost"] is not None for row in metrics.values()),
        }
    return summary


def write_table(path, cases):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "mode", "policy", "observed", "planned", "certified_fraction", "mean_cost",
                         "median", "p90", "p95", "maximum", "unresolved_fraction", "offline_gap"))
        for name, case in cases.items():
            for policy, row in case["metrics"].items():
                writer.writerow((name, case["mode"], policy, row["observed"], row["planned"],
                                 row["certified_fraction"], row["mean_cost"], row.get("median"), row.get("p90"),
                                 row.get("p95"), row.get("maximum"), row["unresolved_fraction"], row.get("offline_gap")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("references", "all"))
    parser.add_argument("--plot-python", default=sys.executable, help="Python interpreter with Matplotlib")
    args = parser.parse_args()
    registry = default_registry()
    jobs = list(reference_jobs(registry))
    baseline = None
    if args.scope == "all":
        jobs.extend(formal_jobs(registry, external=False))
        jobs.extend(formal_jobs(registry, external=True))
        baseline = frozen_evidence("G08", "reference.json")["strongest_validation_baseline"]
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
    if args.scope == "all" and complete:
        subprocess.run([args.plot_python, "-B", str(EXTENSION / "tools/m9_plot.py"),
                        str(output / "reference.json"), str(output / "paired.png")], check=True)
    save(output / "summary.json", {"complete": complete,
                                     "protocol": "conservative-R" if args.scope == "all" else "exact-references",
                                     "cases": {name: case["complete"] for name, case in cases.items()}})
    print({name: case["complete"] for name, case in cases.items()})
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
