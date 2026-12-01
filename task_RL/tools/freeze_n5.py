"""Publish the immutable five-model R05 evaluation manifest before loading holdouts."""

from hashlib import sha256
import json

from train_n5_final import CONFIG, EVIDENCE_ROOT, SEEDS, configuration, trainer_hash
from train_ablation import local_path, read_json, save
from train_coverage import digest, utc
from rl_stage2.adapters.legacy import CERTIFICATION, EPSILON, LEGACY, REPO, load_old_policy

INDEX = "docs/freeze_n5.json"
IMPORTS = "artifacts/imports/manifest.json"
SOURCE = "docs/source_manifest.json"
FILES = ("freeze_n5.py", "evaluate_n5.py", "r05_eval_cache.py", "verify_n5_evaluation.py", "n5_statistics.py")


def identity(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")).hexdigest()


def holdout_path(entry):
    path = (REPO / entry["source"]).resolve()
    if path.parent != LEGACY / "artifacts/datasets" or path.name != entry["id"]:
        raise ValueError("Frozen holdout path escaped the audited legacy dataset root")
    return path


def verify_holdout_files(entry):
    path = holdout_path(entry)
    if (digest(path / "manifest.json"), digest(path / "tasks.jsonl")) != (
        entry["manifest_sha256"], entry["task_sha256"]
    ):
        raise ValueError(f"Frozen holdout inputs differ for {entry['id']}")
    return path


def evaluation_files():
    return {name: digest(local_path(f"tools/{name}")) for name in FILES}


def evaluation_root(freeze):
    return local_path(f"artifacts/evaluation/{freeze['freeze_id']}")


def read_frozen():
    manifest = read_json(local_path(INDEX))
    declaration = {key: value for key, value in manifest.items() if key != "freeze_id"}
    if manifest["freeze_id"] != identity(declaration) or evaluation_files() != manifest["evaluation_code_sha256"]:
        raise ValueError("R05 freeze identity or evaluation code changed")
    path = evaluation_root(manifest) / "freeze_n5.json"
    if path.read_bytes() != local_path(INDEX).read_bytes():
        raise ValueError("R05 evaluation manifest and documented freeze index differ")
    if (manifest["training_code_sha256"] != trainer_hash() or manifest["config_sha256"] != digest(local_path(CONFIG))
            or manifest["rg04_sha256"] != digest(local_path("docs/gates/RG04.json"))):
        raise ValueError("R05 training or gate provenance changed after freeze")
    return manifest


def main():
    config, spec = configuration()
    source = read_json(local_path(SOURCE))
    verified = read_json(local_path(f"{EVIDENCE_ROOT}/verified-training.json"))
    train_path = local_path(f"{EVIDENCE_ROOT}/training.json")
    scheduler = local_path(f"{EVIDENCE_ROOT}/scheduler.json")
    if (not verified["complete"] or verified["training_sha256"] != digest(train_path)
            or tuple(row["seed"] for row in verified["trials"]) != SEEDS):
        raise ValueError("R05 cannot freeze before all five formal policies pass verification")
    old = read_json(local_path(IMPORTS))["checkpoints"]
    models = {"old": [], "new": []}
    for expected, pretrained, trained in zip(SEEDS, old, verified["trials"], strict=True):
        if (pretrained["seed"], trained["seed"]) != (expected, expected) or not trained["cuda_next_update_bitwise"]:
            raise ValueError("R05 freeze requires matched, verified seeds")
        load_old_policy(pretrained["path"], pretrained["sha256"], seed=expected)
        selected = trained["selected"]
        if digest(local_path(selected["model"])) != selected["model_sha256"]:
            raise ValueError("Selected R05 checkpoint changed after validation")
        models["old"].append({"seed": expected, "model": pretrained["path"], "sha256": pretrained["sha256"],
                              "schema": pretrained["observation"]})
        models["new"].append({"seed": expected, "model": selected["model"], "sha256": selected["model_sha256"],
                              "schema": spec.schema, "selection": selected})
    banks = {split: source["banks"][split] for split in config["evaluation"]["splits"]}
    for row in banks.values():
        verify_holdout_files(row)
    if sum(entry["size"] for entry in banks.values()) != 1044:
        raise ValueError("R05 must freeze all 1,044 original tasks")
    manifest = {"schema_version": 1, "phase": "R05", "frozen_utc": utc(), "protocol": "A5-C",
                "certification": {"epsilon": str(EPSILON), "mode": "conservative", "profile": "general", **CERTIFICATION},
                "config_sha256": digest(local_path(CONFIG)), "training_code_sha256": trainer_hash(),
                "evaluation_code_sha256": evaluation_files(), "rg04_sha256": digest(local_path("docs/gates/RG04.json")),
                "legacy_source_sha256": source["legacy_source_sha256"], "legacy_roots": source["old_roots"],
                "scheduler_sha256": digest(scheduler) if scheduler.is_file() else None,
                "verified_training_sha256": digest(local_path(f"{EVIDENCE_ROOT}/verified-training.json")),
                "validation": source["banks"]["validation"], "model_selection": config["selection"],
                "policy": config["evaluation"]["policy"], "seeds": list(SEEDS), "models": models, "model": spec.resolved(),
                "budget": config["budget"], "splits": banks, "split_order": config["evaluation"]["splits"],
                "statistics": {**config["bootstrap"], "estimand": "old minus new; average matched five seeds within task, then frozen-prior weighted",
                               "external": "descriptive by source and task", "external_sources": ["uci-144", "uci-17"]},
                "uses_holdout_for_selection": False, "planned_episodes": 10440}
    if local_path(INDEX).exists():
        stored = read_frozen()
        expected = {**manifest, "frozen_utc": stored["frozen_utc"]}
        if stored != {**expected, "freeze_id": identity(expected)}:
            raise ValueError("A different R05 freeze already exists")
        manifest = stored
    else:
        manifest["freeze_id"] = identity(manifest)
        save(evaluation_root(manifest) / "freeze_n5.json", manifest)
        save(INDEX, manifest)
    print(f"Frozen {manifest['freeze_id']}: 10 policy SHA-256 values, 4 banks, 10440 episodes", flush=True)


if __name__ == "__main__":
    main()
