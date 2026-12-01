"""Audit the staged RL2 history and export R09's machine-readable deliverables."""

import csv
from datetime import datetime, timezone
from fractions import Fraction as F
import json

from audit_inputs import git, save
from freeze_n5 import evaluation_root
from rl_stage2.adapters.legacy import PROTOCOL_ID, digest, local_path, read_json
from rl_structural.pairbench import fixture

EVIDENCE = "artifacts/verification"
RG09 = f"{EVIDENCE}/RG09"
SUMMARY = "artifacts/evaluation/summary.json"


def evidence(path):
    return read_json(local_path(f"{EVIDENCE}/{path}.json"))


def audit_history():
    stages = []
    commits = []
    for i in range(9):
        name = f"RG{i:02}"
        path = f"docs/gates/{name}.json"
        gate = read_json(local_path(path))
        if (gate["status"], gate["protocol_id"], gate["gate_id"], gate["dependencies"]) != (
                "PASS", PROTOCOL_ID, name, [f"RG{i - 1:02}"] if i else []):
            raise ValueError(f"{name} is not an accepted stage of {PROTOCOL_ID}")
        if not gate["checks"] or any(check["exit_code"] != 0 for check in gate["checks"]):
            raise ValueError(f"{name} has an unsuccessful required check")
        paths = set(gate.get("input_hashes", {})) | set(gate.get("outputs", {}))
        for check in gate["checks"]:
            command = check["command"].lower()
            excluded = ("lookahead", "policies/baselines.py", "policies/dp.py", "benchmark_dp.cpp")
            if any(item in command for item in excluded):
                raise ValueError(f"Non-RL baseline in {name}: {command}")
            if "log_path" in check:
                paths.add(check["log_path"])
            if "output" in check:
                paths.add(check["output"])
        missing = [path for path in sorted(paths) if not local_path(path).is_file()]
        if missing:
            raise ValueError(f"{name} references missing accepted evidence: {missing}")
        commit, time = git("log", "--diff-filter=A", "-1", "--format=%H %cI", "--",
                           f"task_RL/{path}").decode().split()
        if commits:
            git("merge-base", "--is-ancestor", commits[-1], commit)
        commits.append(commit)
        stages.append({"gate": name, "status": "PASS", "commit": commit, "committed_utc": time,
                       "checks": len(gate["checks"]), "registered_evidence_found": len(paths)})

    first = stages[0]["commit"]
    changes = git("diff", "--name-only", first, "HEAD").decode().splitlines()
    if any(not path.startswith("task_RL/") for path in changes):
        raise ValueError("RL2 implementation added tracked changes outside task_RL")
    first_structural = git("log", "--diff-filter=A", "-1", "--format=%H %cI", "--",
                           "task_RL/tools/verify_structural.py").decode().split()
    if first_structural[0] != stages[6]["commit"]:
        raise ValueError("The first structural verifier does not belong to the accepted R06 commit")
    r05_pass = read_json(local_path("docs/gates/RG05.json"))["attempts"][-1]["recorded_utc"]
    finish = datetime.fromisoformat(r05_pass)
    if datetime.fromisoformat(first_structural[1]) <= finish:
        raise ValueError("R06 was committed before R05 PASS")
    runs = local_path("artifacts/runs/structural")
    snapshots = sorted(runs.glob("*/policy-*.pt"))
    if not snapshots:
        raise ValueError("No structural inference snapshots to verify time order")
    earliest = min(datetime.fromtimestamp(p.stat().st_birthtime, timezone.utc) for p in snapshots)
    if earliest <= finish:
        raise ValueError("A structural inference snapshot predates R05 PASS")
    return {"stages": stages, "tracked_changes_within_task_rl": True,
            "r05_pass_utc": r05_pass, "first_structural_commit_utc": first_structural[1],
            "earliest_local_structural_policy_birth_utc": earliest.isoformat(),
            "structural_policy_files_checked": len(snapshots)}


def csv_file(name, rows):
    target = local_path(f"{RG09}/{name}")
    pending = target.with_suffix(".tmp")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(target)
    return f"{RG09}/{name}"


def n5_table(freeze, stats):
    rows = []
    for split in freeze["split_order"]:
        path = evaluation_root(freeze) / "splits" / split / "per_task.csv"
        if digest(path) != stats["splits"][split]["analysis_csv_sha256"]:
            raise ValueError(f"Frozen per-task export changed for {split}")
        with path.open(newline="", encoding="utf-8") as stream:
            block = [{"split": split, **row} for row in csv.DictReader(stream)]
        if len(block) != freeze["splits"][split]["size"]:
            raise ValueError(f"Frozen per-task denominator differs for {split}")
        rows.extend(block)
    return csv_file("n5-costs.csv", rows)


def structural_data():
    stages = {}
    checkpoints = []
    costs = []
    curves = []
    fixtures = {"b2_width7_7", "b8_mixed_7"}
    for stage in ("RG07", "RG08"):
        data = evidence(f"{stage}/training")
        results = {}
        for variant, trials in data["trials"].items():
            results[variant] = []
            for trial in trials:
                seed = trial["scope"]["seed"]
                for row in trial["checkpoints"]:
                    for name, validation in row["validation"].items():
                        fixtures.add(name)
                        curves.append(curve(stage, variant, seed, name, row["queries"], row["updates"],
                                            validation["mean"], validation["certified"], row["seconds"]))
                winner = trial["checkpoints"][-1]
                path = winner["model"]
                if not local_path(path).is_file():
                    raise ValueError(f"Final structural checkpoint missing: {path}")
                checkpoints.append({"stage": stage, "variant": variant, "seed": seed, "path": path,
                                    "sha256": winner["model_sha256"], "source_sha256": trial["scope"]["source_sha256"],
                                    "kind": "raw-unit-cost-structural-graph"})
                results[variant].append({"seed": seed, "updates": winner["updates"], "queries": winner["queries"],
                                         "size_queries": winner["size_queries"], "size_updates": winner["size_updates"],
                                         "seconds": winner["seconds"],
                                         "evaluations": {name: {k: statistic[k] for k in ("mean", "worst", "certified")}
                                                         for name, statistic in winner["validation"].items()}})
                for name, validation in winner["validation"].items():
                    costs.extend(cost_rows(stage, variant, seed, name, validation))
        if "zero_shot" in data:
            results["zero_shot"] = []
            for row in data["zero_shot"]:
                v = row["evaluation"]
                results["zero_shot"].append({"seed": row["seed"], "updates": 0, "queries": 0,
                                             "checkpoint_sha256": row["source_sha256"],
                                             "evaluations": {v["fixture"]: {k: v[k] for k in ("mean", "worst", "certified")}}})
                curves.append(curve(stage, "zero_shot", row["seed"], v["fixture"], 0, 0, v["mean"], v["certified"], ""))
                costs.extend(cost_rows(stage, "zero_shot", row["seed"], v["fixture"], v))
        stages[stage] = results
    catalog = {}
    for name in sorted(fixtures):
        entry = fixture(name)
        catalog[name] = {"id": entry.bank.dataset_id, "tasks": len(entry.bank.tasks), "n": entry.n,
                         "prior": list(map(str, entry.bank.probabilities)), "epsilon": str(entry.epsilon),
                         "profile": entry.profile, "manifest_sha256": entry.manifest_sha256}
    return stages, checkpoints, catalog, curves, csv_file("structural-costs.csv", costs)


def cost_rows(stage, variant, seed, fixture_name, validation):
    return [{"stage": stage, "variant": variant, "seed": seed, "fixture": fixture_name,
             "task": row["task"], "prior": row["prior"], "cost": row["cost"],
             "proof": row["proof"], "actions": json.dumps(row["actions"], separators=(",", ":"))}
            for row in validation["episodes"]]


def curve(stage, variant, seed, split, queries, updates, cost, certified, seconds):
    return {"stage": stage, "variant": variant, "seed": seed, "split_or_fixture": split,
            "queries": queries, "updates": updates, "mean_exact": cost, "mean": float(F(cost)),
            "certified": certified, "elapsed_seconds": seconds}


def n5_curves():
    rows = []
    for phase, filename, trial_key, variant_key, history in (
            ("RG02", "coverage", "new_trials", "variant", "checkpoints"),
            ("RG03", "hybrid", "trials", "strategy", "validation"),
            ("RG05", "training", "trials", None, "validation")):
        for trial in evidence(f"{phase}/{filename}")[trial_key]:
            for v in trial[history]:
                rows.append(curve(phase, trial[variant_key] if variant_key else "A5",
                                  trial["seed"] if variant_key else trial["scope"]["seed"],
                                  "validation", v["queries"], v["updates"], v["cost"], v["certified"],
                                  v.get("elapsed_seconds", "")))
    for candidate in evidence("RG04/ablation")["results"]:
        for trial in candidate["trials"]:
            rows.append(curve("RG04", candidate["case"], trial["scope"]["seed"], "validation", trial["new_online_queries"],
                              trial["updates"], trial["cost"], trial["certified"], trial["elapsed_seconds"]))
    return rows


def main():
    history = audit_history()
    legacy = evidence("RG09/legacy")
    if not legacy["matches_r00"] or legacy["roots"] != read_json(local_path("docs/source_manifest.json"))["old_roots"]:
        raise ValueError("Final legacy byte audit is missing or failed")
    freeze = read_json(local_path("docs/freeze_n5.json"))
    stats = evidence("RG05/statistics")
    verified = evidence("RG05/verified-evaluation")
    if stats["freeze_id"] != freeze["freeze_id"] or not verified["complete_success"]:
        raise ValueError("R05 paired stat and proof evidence must be complete")
    stages, checkpoints, fixtures, s_curves, s_table = structural_data()
    data = read_json(local_path("docs/source_manifest.json"))
    manifest = {"frozen_a5_id": freeze["freeze_id"], "a5_models": freeze["models"], "structural_models": checkpoints,
                "a5_banks": data["banks"], "structural_fixtures": fixtures,
                "legacy_source": "docs/source_manifest.json", "runtime": data["runtime"]}
    save(f"{RG09}/model-data-manifest.json", manifest)
    outputs = {"n5_task_costs": n5_table(freeze, stats), "structural_task_costs": s_table,
               "curves": csv_file("learning-curves.csv", n5_curves() + s_curves),
               "model_data_manifest": f"{RG09}/model-data-manifest.json",
               "singleton_primary_costs": f"{RG09}/n5-singleton-primary-costs.csv"}
    a5_replay = evidence("RG09/replay-a5")
    single = evidence("RG09/replay-a5-singleton")["result"]
    if a5_replay["result"]["freeze"] != freeze["freeze_id"] or len(a5_replay["result"]["splits"]) != 4 or any(
            row["tasks"] < 10 for row in a5_replay["result"]["splits"].values()):
        raise ValueError("A5-C final replay does not meet the minimum per split")
    a5_proofs = sum(row["verified_unique_state_proofs"] for row in verified["splits"])
    semantic = {split: {k: result[k] for k in ("episodes", "tasks", "groups", "old_minus_new", "seed_variation")}
                for split, result in stats["splits"].items()}
    for split, result in stats["splits"].items():
        semantic[split]["interval"] = result.get("cluster_bootstrap")
    save(f"{RG09}/history.json", history)
    save(SUMMARY, {"schema_version": 1, "protocol_id": PROTOCOL_ID, "status": "complete",
                   "a5": {"protocol": "A5-C", "primary": stats["primary_split"], "outcome": stats["research_outcome"],
                          "freeze": freeze["freeze_id"], "certified": verified["certified"],
                          "unique_verified_state_proofs": a5_proofs, "holdouts": semantic,
                          "sample_replay": a5_replay["result"], "singleton_primary_sensitivity": single},
                   "structural": {"stages": stages, "replay_final": evidence("RG09/replay-structural")["result"]},
                   "optional": {"A5-E": evidence("RG03/hybrid")["exact_subgate"],
                                "A7": evidence("RG03/hybrid")["cost_label_subgate"],
                                "Full7": evidence("RG08/general-seven")["status"],
                                "Restricted7": evidence("RG08/general-seven")["restricted_status"]},
                   "audit": {"legacy": f"{RG09}/legacy.json", "history": f"{RG09}/history.json",
                             "cuda": f"{RG09}/cuda.json"},
                   "deliverables": outputs})
    print("RG09 history, task tables, curves, manifests and technical summary verified", flush=True)


if __name__ == "__main__":
    main()
