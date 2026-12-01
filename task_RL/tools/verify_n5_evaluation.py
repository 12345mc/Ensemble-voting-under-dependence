"""Reconstruct every frozen paired episode and independently verify its recorded certificates."""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import product
import json
from multiprocessing import get_context

from evaluate_n5 import load_holdout
from freeze_n5 import EVIDENCE_ROOT, evaluation_root, read_frozen
from r05_eval_cache import EvaluationCache, cache_path
from train_ablation import load_bank, local_path, read_json, save
from train_coverage import digest
from rl_stage2.adapters.legacy import EPSILON
from rl_query.core import EdgeIndex, InformationState
from rl_query.solver.robust import verify_robust


def check_trace(row, task, cache, checked):
    state = InformationState(task.public_marginals())
    actions = EdgeIndex(5)
    truth = task.full_moments()
    trace, queries = row["certificate_trace"], row["queries"]
    if (len(trace) != len(queries) + 1 or row["actual_cost"] != len(queries) or not 0 <= len(queries) <= 10
            or row["unresolved"] != sum(step["status"] == "UNRESOLVED" for step in trace)):
        raise ValueError("R05 query cost, proof trace or unresolved count disagrees with the history")
    if any(row[key] < 0 for key in ("wall_seconds", "cpu_certification_seconds", "cpu_inference_seconds", "gpu_inference_seconds")):
        raise ValueError("R05 evaluation clocks cannot be negative")

    def stored(expected, reference):
        key = expected.key(), reference
        if key not in checked:
            verified = cache.read_expected(expected, reference)
            if not expected.missing and not verify_robust(expected, verified.robust):
                raise ArithmeticError("R05 full-pair robust proof did not replay")
            checked[key] = (verified.certification.status, str(verified.robust.lower),
                            [str(weight) for weight in verified.robust.weights])
        return checked[key]

    for position, recorded in enumerate(trace):
        if recorded["state_key"] != state.key():
            raise ValueError("R05 certificate does not attach to its recorded public state")
        if recorded["proof_ref"] and stored(state, recorded["proof_ref"])[0] != recorded["status"]:
            raise ValueError("R05 certificate status disagrees with the replayed assessment")
        if position == len(queries):
            break
        if recorded["status"] == "PASS":
            raise ValueError("R05 policy continued after certification")
        action, value = queries[position]
        edge = actions.to_edge(action)
        if edge not in state.missing or Fraction(value) != truth[action] or not recorded["proof_ref"]:
            raise ValueError("R05 evaluation contains an illegal action or wrong oracle response")
        state = state.reveal(edge, Fraction(value))

    full_status, full_value, _ = stored(task.full_state(), row["full_proof_ref"])
    if full_status != "PASS" or row["full_value"] != full_value:
        raise ValueError("R05 full-pair value disagrees with its independent proof")
    gap = Fraction(full_value) - Fraction(row["lower"])
    if gap != Fraction(row["full_gap"]):
        raise ValueError("R05 independent full-pair gap changed")
    if row["status"] == "certified":
        ref = row["proof_ref"]
        if not ref or ref != trace[-1]["proof_ref"] or row["failure_reason"]:
            raise ValueError("A reported certified episode lacks its terminating proof")
        if stored(state, ref) != ("PASS", row["lower"], row["weights"]) or not 0 <= gap <= EPSILON:
            raise ValueError("R05 certified results disagree with proof replay or the full-pair gap")
        return ref
    if row["status"] != "failed" or not row["failure_reason"]:
        raise ValueError("Unrecognized R05 evaluation outcome")
    return None


def verify_split(freeze, split):
    bank = load_holdout(freeze, split)
    root = evaluation_root(freeze) / "splits" / split
    ledger = root / "episodes.jsonl"
    recorded = read_json(root / "evaluation.json")
    planned = 10 * len(bank.tasks)
    proof_file = cache_path(freeze, split)
    if (not recorded["complete"] or recorded["freeze_id"] != freeze["freeze_id"] or recorded["bank"] != bank.dataset_id
            or (recorded["committed_tasks"], recorded["committed_episodes"]) != (len(bank.tasks), planned)
            or (digest(ledger), digest(proof_file)) != (recorded["ledger_sha256"], recorded["proofs_sha256"])):
        raise ValueError("R05 evaluator did not attest a complete frozen split")
    models = {(group, row["seed"]): row["sha256"] for group, rows in freeze["models"].items() for row in rows}
    expected = set(product(range(len(bank.tasks)), ("old", "new"), freeze["seeds"]))
    seen, terminal, checked = set(), set(), {}
    failures = []
    certified = 0
    cache = EvaluationCache(freeze, split, read_only=True)
    try:
        with ledger.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["index"], row["group"], row["seed"]
                if key in seen or key not in expected or row["model_sha256"] != models[key[1:]]:
                    raise ValueError("Missing, duplicated or out-of-freeze R05 policy index")
                task = bank.tasks[key[0]]
                if (row["split"], row["bank"], row["task_id"], row["prior"], row["family"], row["profile_id"], row["source"]) != (
                    split, bank.dataset_id, task.task_id, str(bank.probabilities[key[0]]), task.family,
                    task.profile_id, task.metadata.get("source")
                ):
                    raise ValueError("R05 row differs from the exact holdout task or prior")
                seen.add(key)
                ref = check_trace(row, task, cache, checked)
                if ref is None:
                    failures.append({"task": task.task_id, "group": row["group"], "seed": row["seed"], "reason": row["failure_reason"]})
                else:
                    certified += 1
                    terminal.add(ref)
    finally:
        cache.database.close()
    if seen != expected or certified != recorded["certified_episodes"]:
        raise ValueError("R05 pairing or certified outcome denominator differs")
    return {"split": split, "tasks": len(bank.tasks), "planned": planned, "certified": certified, "failures": failures,
            "ledger_sha256": recorded["ledger_sha256"], "proofs_sha256": recorded["proofs_sha256"],
            "verified_unique_state_proofs": len(checked), "terminal_references": sorted(terminal)}


def main():
    freeze = read_frozen()
    selected_classes = {task.equivalence_key for split in ("train", "validation") for task in load_bank(split).tasks}
    for split in freeze["split_order"]:
        bank = load_holdout(freeze, split)
        if selected_classes.intersection(task.equivalence_key for task in bank.tasks):
            raise ValueError(f"Holdout {split} shares a full-moment equivalence class with train or validation")
    root = evaluation_root(freeze)
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(verify_split, freeze, split) for split in freeze["split_order"]]
        results = [job.result() for job in jobs]
    index = {row["split"]: {"terminal_references": row.pop("terminal_references"), "proofs_sha256": row["proofs_sha256"]}
             for row in results}
    save(root / "proofs" / "index.json", index)
    verified = {"freeze_id": freeze["freeze_id"], "splits": results,
                "episodes": sum(row["planned"] for row in results), "certified": sum(row["certified"] for row in results),
                "proof_index_sha256": digest(root / "proofs" / "index.json"), "selection_overlap": 0}
    verified["complete_success"] = verified["episodes"] == verified["certified"] == freeze["planned_episodes"]
    save(root / "verification.json", verified)
    save(f"{EVIDENCE_ROOT}/verified-evaluation.json", verified)
    for row in results:
        print(f"R05 {row['split']}: {row['certified']}/{row['planned']} certified, "
              f"{row['verified_unique_state_proofs']} distinct state proofs checked", flush=True)
    if not verified["complete_success"]:
        raise ValueError("R05 reported every episode, with failures remaining in the original denominator")


if __name__ == "__main__":
    main()
