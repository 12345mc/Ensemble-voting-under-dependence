"""Exercise frozen-policy scoring and proof replay on validation before publishing the test freeze."""

import evaluate_n5 as evaluation
from freeze_n5 import IMPORTS, EVIDENCE_ROOT, trainer_hash
from n5_statistics import bootstrap, pair_tasks
from r05_eval_cache import EvaluationCache
from train_ablation import load_bank, local_path, read_json, save
from train_n5_final import SEEDS, configuration
from verify_n5_evaluation import check_trace
from rl_stage2.env.rollout import TimedPlanning
from rl_query.tasks import TaskBank
import torch


def main():
    config, spec = configuration()
    training = read_json(local_path(f"{EVIDENCE_ROOT}/verified-training.json"))
    if not training["complete"]:
        raise ValueError("Evaluator smoke requires verified production checkpoints")
    old = read_json(local_path(IMPORTS))["checkpoints"]
    new = [{"seed": entry["seed"], "model": entry["selected"]["model"], "sha256": entry["selected"]["model_sha256"]}
           for entry in training["trials"]]
    models = {"old": [{"seed": entry["seed"], "model": entry["path"], "sha256": entry["sha256"]} for entry in old], "new": new}
    freeze = {"freeze_id": "r05-validation-evaluator-smoke", "splits": {"validation": {}}, "seeds": list(SEEDS),
              "models": models, "model": spec.resolved(), "training_code_sha256": trainer_hash()}
    sampled = load_bank("validation").tasks
    bank = TaskBank.create("validation", (sampled[0], sampled[128], sampled[256]))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluation._BANK, evaluation._SPLIT = bank, "validation"
    evaluation._MODELS = evaluation.load_models(freeze)
    cache = EvaluationCache(freeze, "validation")
    evaluation._PLANNING = TimedPlanning(cache)
    try:
        rows = evaluation.evaluate_block(tuple(range(len(bank.tasks))))
        checked = {}
        if len(rows) != 30 or not all(check_trace(row, bank.tasks[row["index"]], cache, checked) for row in rows):
            raise ValueError("R05 evaluator smoke did not certify and verify every validation episode")
        pairs = pair_tasks(rows, freeze["seeds"])
        interval = bootstrap(pairs, config["bootstrap"], 0)
    finally:
        cache.database.close()
    save(f"{EVIDENCE_ROOT}/evaluator-smoke.json", {"split": "validation", "episodes": len(rows), "tasks": len(pairs),
         "verified_unique_state_proofs": len(checked), "bootstrap_replicates": interval["replicates"]})
    print(f"R05 validation-only evaluator smoke: {len(rows)} certified, {len(checked)} exact proofs checked", flush=True)


if __name__ == "__main__":
    main()
