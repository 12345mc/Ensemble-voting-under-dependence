"""Run both theoretical references and record evidence for the M4 gate."""

from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from audit_inputs import outside
from rl_query.benchmarks.general import default_registry
from rl_query.experiments.benchmark import RUNS, execute, verify_run
from rl_query.experiments.evidence import encode
from rl_query.policies.baselines import policy_names
from rl_query.tasks import TaskBank
from rl_query.tasks.generators import BASE_SEED, build_pilot
from rl_query.tasks.store import write_bank


EXTENSION = Path(__file__).resolve().parents[1]
ROOT = EXTENSION.parent


def run_cli(config, policies):
    arguments = ["-B", "-m", "rl_query.cli", "benchmark", "--config", f"task_extention/configs/{config}",
                 "--policies", ",".join(policies)]
    print(f"python {' '.join(arguments)}", flush=True)
    result = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        print(result.stdout, result.stderr)
        result.check_returncode()
    return json.loads(result.stdout)


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(row) for row in handle]


def collect(summary, adaptive, fixed, worst, fixed_worst):
    by_policy = summary["metrics"]
    for policy, expected, maximum in [("finite_dp", adaptive, worst), ("optimal_fixed", fixed, fixed_worst)]:
        assert F(by_policy[policy]["mean_cost"]) == expected and by_policy[policy]["max_cost"] == maximum
        root = summary["references"][policy]["root"]
        assert F(root["mean"]) == expected and root["worst"] == maximum

    run_id = summary["run"]
    directory = RUNS / run_id
    episodes = read_rows(directory / "episodes.jsonl")
    transitions = read_rows(directory / "transitions.jsonl")
    assert all(row["status"] == "certified" for row in episodes)
    assert len(transitions) == sum(row["total_cost"] for row in episodes)
    assert all(row["return"] == -row["total_cost"] and row["proof_ref"] for row in episodes)
    assert all(row["cost"] == 1 and row["reward"] == -1 for row in transitions)
    assert all(F(row["offline_gap"]) <= F(row["cert_epsilon"]) for row in episodes)
    assert all(row["budget_curve"][row["total_cost"]:] == [row["final_lower"]] *
               (len(row["budget_curve"]) - row["total_cost"]) for row in episodes)
    certified = verify_run(run_id)
    row_counts = Counter(row["policy"] for row in episodes)
    assert certified > 0 and all(row_counts[name] == metrics["episodes"] for name, metrics in by_policy.items())
    artefacts = {}
    for name in ("effective_config.json", "provenance.json", "episodes.jsonl", "transitions.jsonl", "solver_stats.jsonl",
                 "dp_table.jsonl", "fixed_table.jsonl", "summary.json"):
        artefacts[name] = sha256((directory / name).read_bytes()).hexdigest()
    scope = summary["benchmark_id"]
    print(f"{scope}: mean adaptive={adaptive}, fixed={fixed}; worst={worst}/{fixed_worst}; {certified} proofs replayed")
    return {
        "run_id": run_id, "dataset_id": summary["dataset_id"], "cert_mode": summary["cert_mode"],
        "benchmark_id": scope, "proofs_replayed": certified, "run_artifact_sha256": artefacts,
        "dp_states": summary["references"]["finite_dp"]["states"],
        "fixed_states": summary["references"]["optimal_fixed"]["states"],
        "instances": [{"task": row["task_id"], "policy": row["policy"], "repetition": row["repetition"],
                       "cost": row["total_cost"], "offline_gap": row["offline_gap"],
                       "proof_ref": row["proof_ref"]} for row in episodes],
    }


def general_smoke():
    benchmark = default_registry().get("general5")
    sample = next(task for task in build_pilot(BASE_SEED, 4).tasks if task.family == "F3")
    bank = TaskBank.create("pilot", [sample])
    manifest = write_bank(bank, benchmark_id="general5", seed=BASE_SEED,
                          config={"source_pilot_size": 4, "family": "F3", "scope": "G04 smoke"})
    report = execute(benchmark, bank, ("fixed",), seed=BASE_SEED, mode="conservative",
                     certification={"node_budget": 0, "witness_budget": 1})
    assert report.summary["all_certified"] and report.summary["cert_mode"] == "conservative"
    assert verify_run(report.run_id) > 0
    metrics = report.summary["metrics"]["fixed"]
    print(f"General five-model conservative smoke: {metrics['actual_queries']} queries, "
          f"{metrics['unresolved_states']} unresolved states")
    return {"run_id": report.run_id, "dataset_id": manifest["dataset_id"], "mode": "conservative",
            "metrics": metrics}


def main():
    r3 = run_cli("r3.json", policy_names())
    hidden = run_cli("hidden_triple.json", ("finite_dp", "optimal_fixed"))
    r3_rows = collect(r3, F(7, 3), F(8, 3), 3, 3)
    hidden_rows = collect(hidden, F(51, 10), F(38, 5), 7, 10)
    general = general_smoke()
    baseline = json.loads((EXTENSION / "docs/b2_baseline.json").read_text(encoding="utf-8"))
    archived = baseline["files"]
    observed = outside(":(exclude)task_extention/**")
    assert archived == observed, {
        "changed": [key for key in archived.keys() | observed.keys() if archived.get(key) != observed.get(key)],
    }
    print(f"All {len(observed)} files from the G00 B2 baseline matched byte-for-byte")
    directory = EXTENSION / "artifacts/verification/G04"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reference.json").write_bytes(encode({"r3": r3_rows, "hidden_triple": hidden_rows, "general_smoke": general}))
    summary = {
        "r3": {"adaptive": "7/3", "fixed": "8/3", "worst": [3, 3], "run_id": r3["run"],
               "policies": list(r3["metrics"]), "random_repeats_per_task": 10},
        "hidden_triple": {"adaptive": "51/10", "fixed": "38/5", "worst": [7, 10], "run_id": hidden["run"]},
        "general_conservative_smoke": general,
        "replayed_proofs": r3_rows["proofs_replayed"] + hidden_rows["proofs_replayed"],
        "outside_extension_files_unchanged": len(observed),
    }
    (directory / "summary.json").write_bytes(encode(summary))


if __name__ == "__main__":
    main()
