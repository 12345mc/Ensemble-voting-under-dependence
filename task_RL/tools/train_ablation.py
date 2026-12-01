"""Execute one resumable, matched offline-only R04 CUDA candidate."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filelock import FileLock
import numpy as np
import torch

from audit_inputs import save
from build_ablation_data import EVIDENCE, FIELDS
from train_coverage import atomic_torch, code_sha
from rl_stage2.adapters.legacy import BANKS, digest, load_bank, local_path, read_json
from rl_stage2.core.features import encode_public
from rl_stage2.env.cache import AssessmentCache
from rl_stage2.env.rollout import TimedPlanning, collect
from rl_stage2.learning.ablation import PilotLearner, PilotSpec, network_for, public_scores

CONFIG = "configs/n5/ablation.json"
RUNS = "artifacts/runs/n5/A5-C"
_BANK, _PLANNING = None, None


def stamp():
    return datetime.now(timezone.utc).isoformat()


def evaluate_setup():
    global _BANK, _PLANNING
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _BANK = load_bank("validation")
    _PLANNING = TimedPlanning(AssessmentCache("validation"))


def evaluate_block(model_path, expected_hash, indices):
    path = local_path(model_path)
    if digest(path) != expected_hash:
        raise ValueError("R04 inference snapshot changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["kind"] != "rl2-r04-inference" or torch.cuda.is_initialized():
        raise ValueError("R04 validation requires a CPU-only policy actor")
    spec = PilotSpec(**state["options"])
    model = network_for(spec).eval()
    model.load_state_dict(state["online"], strict=True)
    tasks = [_BANK.tasks[index] for index in indices]

    def score(network, observations):
        return public_scores(network, observations, spec)

    episodes = collect(model, tasks, _PLANNING, policy_version=state["updates"], seeds=[9181] * len(tasks),
                       encode=encode_public, score_batch=score)
    return [{"index": index, "id": episode.task, "cost": len(episode.queries), "status": "certified",
             "unresolved": episode.unresolved, "proof_ref": episode.proof_ref}
            for index, episode in zip(indices, episodes, strict=True)]


class FrozenBatches:
    def __init__(self, manifest, device):
        if (manifest["phase"], manifest["split"], manifest["bank"], manifest["protocol"]) != (
            "R04", "train", BANKS["train"], "A5-C"
        ):
            raise ValueError("Only the R04 train trajectory archive may enter the learner")
        path = local_path(manifest["tensors"])
        if not path.is_relative_to(local_path("artifacts/offline")) or digest(path) != manifest["tensors_sha256"]:
            raise ValueError("R04 public tensor archive does not match its manifest")
        with np.load(path, allow_pickle=False) as data:
            self.arrays = {key: value.copy() for key, value in data.items()}
        shapes = {"node": (5, 1), "edge": (10, 5), "global": (13,), "triangle": (10, 6), "mask": (10,)}
        count = manifest["rows"]
        if count != 2048:
            raise ValueError("R04 requires the frozen 2048 train anchors")
        for prefix in ("cur", "one", "three"):
            for key, shape in shapes.items():
                values = self.arrays[f"{prefix}_{key}"]
                expected = np.bool_ if key == "mask" else np.float32
                if values.shape != (count, *shape) or values.dtype != expected or not np.isfinite(values).all():
                    raise ValueError(f"Invalid public {prefix}_{key} tensor")
        actions = self.arrays["actions"]
        if (actions.shape != (count,) or actions.dtype != np.int64 or not np.all((0 <= actions) & (actions < 10))
                or not self.arrays["cur_mask"][np.arange(count), actions].all()):
            raise ValueError("Offline archive contains an illegal action")
        for prefix in ("one", "three"):
            terminal = self.arrays[f"{prefix}_terminal"]
            if not np.array_equal(~self.arrays[f"{prefix}_mask"].any(axis=1), terminal):
                raise ValueError("Terminal masks cannot bootstrap")
            for suffix in ("unshaped", "shaped"):
                reward = self.arrays[f"{prefix}_{suffix}"]
                if reward.shape != (count,) or reward.dtype != np.float32 or not np.isfinite(reward).all():
                    raise ValueError("Malformed reward target array")
        if not ((self.arrays["one_unshaped"] == -1).all() and
                np.isin(self.arrays["three_unshaped"], (-1, -2, -3)).all()):
            raise ValueError("Unexpected raw query cost")
        self.cache = {key: torch.from_numpy(value).to(device) for key, value in self.arrays.items()}
        self.count = count
        self.device = device

    def draw(self, rng, size, spec):
        chosen = rng.choice(self.count, size, replace=False)
        index = torch.as_tensor(chosen, dtype=torch.long, device=self.device)
        successor = "three" if spec.nstep == 3 else "one"
        target = "shaped" if spec.alpha else "unshaped"
        batch = {f"cur_{field}": self.cache[f"cur_{field}"].index_select(0, index) for field in FIELDS}
        batch.update({f"next_{field}": self.cache[f"{successor}_{field}"].index_select(0, index) for field in FIELDS})
        active = np.flatnonzero(~self.arrays[f"{successor}_terminal"][chosen])
        batch["active"] = torch.as_tensor(active, dtype=torch.long, device=self.device)
        batch["returns"] = self.cache[f"{successor}_{target}"].index_select(0, index)
        batch["actions"] = self.cache["actions"].index_select(0, index)
        return batch


def configuration():
    config = read_json(local_path(CONFIG))
    if (config["schema_version"], config["protocol_id"], config["protocol"], config["phase"]) != (
        1, "RL2-20261130", "A5-C", "R04"
    ):
        raise ValueError("R04 configuration identity changed")
    if config["budget"] != {"mode": "offline-only", "updates_per_seed": 10000, "wall_seconds": 7200, "batch_size": 128}:
        raise ValueError("The pilot budget must remain matched and frozen")
    if config["seeds"] != [11, 22]:
        raise ValueError("R04 requires both fixed seeds")
    return config


def provenance(case, seed, spec, parent, meta, runtime):
    source = read_json(local_path("configs/n5/frozen_resources.json"))
    if digest(local_path("ARCHITECTURE.md")) != source["architecture_sha256"]:
        raise ValueError("Current architecture differs from the accepted resource index")
    return {"schema_version": 1, "stage": "RL2", "phase": "R04", "protocol": "A5-C",
            "protocol_id": "RL2-20261130", "case": case, "seed": seed, "model": spec.resolved(),
            "configuration_parent": parent, "parent_checkpoint": None, "banks": BANKS,
            "feature_schema": spec.schema, "training_target": {"horizon": spec.nstep, "alpha": spec.alpha, "gamma": 1},
            "legacy_source_sha256": source["legacy_source_sha256"], "legacy_roots": source["old_roots"],
            "architecture_sha256": source["architecture_sha256"], "code_sha256": code_sha(),
            "trainer_sha256": digest(Path(__file__)), "config_sha256": digest(local_path(CONFIG)),
            "archive_sha256": meta["archive_id"], "certification": {"epsilon": "1/100", "node_budget": 16, "witness_budget": 4},
            "runtime": runtime, "optimizer": {"name": "AdamW", "lr": 0.0003, "target_sync": 500, "clip": 10}}


def verify_validation_shard(draft, validation):
    weights = [Fraction(row["weight"]) for row in validation["tasks"][:len(draft["rows"])]]
    for slot, (row, task) in enumerate(zip(draft["rows"], validation["tasks"], strict=len(draft["rows"]) == 384)):
        proof = row["proof_ref"]
        if (row["index"] != slot or row["id"] != task["id"] or row["status"] != "certified"
                or not 0 <= row["cost"] <= 10 or not isinstance(proof, str) or len(proof) != 64):
            raise ValueError("Incomplete or unpaired R04 validation result")
    return sum((row["cost"] * weight for row, weight in zip(draft["rows"], weights, strict=True)), Fraction(0))


def evaluate(root, scope, model, learner, spec, pool, config, validation, elapsed):
    path = root / "validation.json"
    checkpoint = root / "inference.pt"
    if not checkpoint.is_file():
        atomic_torch(checkpoint, {"kind": "rl2-r04-inference", "scope": scope, "options": asdict(spec),
                                  "updates": learner.steps, "online": model.state_dict()})
    checksum = digest(checkpoint)
    if path.is_file():
        state = read_json(path)
        if state["inference_sha256"] != checksum or state["bank"] != validation["dataset_id"]:
            raise ValueError("Cannot resume mismatched validation output")
        verify_validation_shard(state, validation)
    else:
        state = {"schema_version": 1, "bank": validation["dataset_id"], "inference_sha256": checksum,
                 "rows": [], "complete": False}
    relative = checkpoint.relative_to(local_path(".")).as_posix()
    total = config["validation"]["tasks"]
    size = scope["runtime"]["workers"] * scope["runtime"]["actor_batch"]
    for offset in range(len(state["rows"]), total, size):
        if elapsed() >= config["budget"]["wall_seconds"]:
            raise TimeoutError("R04 validation exhausted the pilot wall cap")
        end = min(total, offset + size)
        futures = [pool.submit(evaluate_block, relative, checksum, tuple(range(index, min(index + 8, end))))
                   for index in range(offset, end, 8)]
        for future in futures:
            state["rows"].extend(future.result())
        verify_validation_shard(state, validation)
        save(path, state)
    mean = verify_validation_shard(state, validation)
    if len(state["rows"]) != total or total != len(validation["tasks"]):
        raise ValueError("R04 requires all 384 frozen validation tasks")
    state.update(complete=True, cost=str(mean), certified=total)
    save(path, state)
    return {"cost": str(mean), "certified": total, "inference": relative, "inference_sha256": checksum,
            "validation": path.relative_to(local_path(".")).as_posix(), "validation_sha256": digest(path)}


def trial(case, seed, spec, parent, batches, meta, pool, config, validation, runtime):
    root = local_path(f"{RUNS}/r04-{case.lower()}-{seed}")
    root.mkdir(parents=True, exist_ok=True)
    scope = provenance(case, seed, spec, parent, meta, runtime)
    status_path = root / "status.json"
    checkpoint = root / "last.pt"
    with FileLock(root / "run.lock", timeout=0):
        if status_path.is_file():
            status = read_json(status_path)
            if status["scope"] != scope:
                raise ValueError(f"Changed scope for {root.name}")
            if status["complete"]:
                checks = (("last", "last_sha256"), ("inference", "inference_sha256"), ("validation", "validation_sha256"))
                if any(digest(local_path(status[name])) != status[checksum] for name, checksum in checks):
                    raise ValueError(f"Completed checkpoint checksum changed for {root.name}")
                print(f"{root.name} already complete at {status['cost']}", flush=True)
                return status

        torch.manual_seed(seed)
        learner = PilotLearner(spec, "cuda")
        rng = np.random.default_rng(seed ^ 0xA52)
        before_time = 0.0
        first_utc = stamp()
        if checkpoint.is_file():
            restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if restored["kind"] != "rl2-r04-training" or restored["scope"] != scope:
                raise ValueError("Cannot resume an R04 checkpoint with changed identity")
            learner.load_state_dict(restored["learner"])
            rng.bit_generator.state = restored["rng"]
            torch.set_rng_state(restored["torch_rng"])
            torch.cuda.set_rng_state(restored["cuda_rng"])
            before_time, first_utc = restored["elapsed_seconds"], restored["started_utc"]
        started = perf_counter()

        def elapsed():
            return before_time + perf_counter() - started

        budget = config["budget"]
        size = budget["batch_size"]
        target = budget["updates_per_seed"]
        while learner.steps < target:
            if elapsed() >= budget["wall_seconds"]:
                raise TimeoutError("R04 learner exhausted its pilot wall cap")
            until = min(target, learner.steps + 500)
            while learner.steps < until:
                loss = learner.update(batches.draw(rng, size, spec))
            torch.cuda.synchronize()
            atomic_torch(checkpoint, {"kind": "rl2-r04-training", "scope": scope, "learner": learner.state_dict(),
                                      "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                                      "cuda_rng": torch.cuda.get_rng_state(), "started_utc": first_utc,
                                      "elapsed_seconds": elapsed()})
            save(status_path, {"scope": scope, "complete": False, "updates": learner.steps,
                               "loss": float(loss), "utc": stamp(), "elapsed_seconds": elapsed()})
            if until % 2500 == 0:
                print(f"{root.name}: {learner.steps}/{target} updates, loss {float(loss):.6f}", flush=True)
        learner_seconds = elapsed()
        result = evaluate(root, scope, learner.online, learner, spec, pool, config, validation, elapsed)
        result.update(scope=scope, complete=True, updates=learner.steps, new_online_queries=0, batch=size,
                      parameters=sum(p.numel() for p in learner.online.parameters()), started_utc=first_utc,
                      finished_utc=stamp(), elapsed_seconds=elapsed(), learner_seconds=learner_seconds,
                      last=checkpoint.relative_to(local_path(".")).as_posix(), last_sha256=digest(checkpoint))
        save(status_path, result)
        print(f"{root.name}: {result['certified']}/384 certified, {result['cost']}", flush=True)
        return result


def run_all():
    if read_json(local_path("docs/gates/RG03.json"))["status"] != "PASS":
        raise ValueError("R04 requires a verified R03 gate")
    predecessor = read_json(local_path("artifacts/verification/RG03/hybrid.json"))
    if predecessor["selected"] != "uniform":
        raise ValueError("This offline pilot is scoped to the R03 uniform replay winner")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.cuda.init()
    config = configuration()
    meta = read_json(local_path(EVIDENCE))
    validation = read_json(local_path("configs/n5/frozen_resources.json"))["validation_index"]
    if validation["dataset_id"] != BANKS["validation"] or sum(Fraction(t["weight"]) for t in validation["tasks"]) != 1:
        raise ValueError("Frozen validation index changed")
    profile = read_json(local_path("configs/performance/r02_resources.json"))
    runtime = {"device": "cuda", "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "workers": profile["cpu_workers"], "actor_batch": profile["public_actor_batch"],
               "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                  "--format=csv,noheader"], text=True).strip(),
               "batch_source": "fixed GPU-resident train archive", "sampler": "uniform without replacement"}
    batches = FrozenBatches(meta, "cuda")
    warm = AssessmentCache("validation")
    warm.database.close()
    base = PilotSpec()
    best_cost = None
    selected = "R03-uniform"
    results = []
    with FileLock(local_path(f"{RUNS}/r04-pilot.lock"), timeout=0), ProcessPoolExecutor(
            max_workers=runtime["workers"], initializer=evaluate_setup, mp_context=get_context("spawn")) as pool:
        for stage in config["stages"]:
            case = stage["id"]
            parent, proposed = selected, PilotSpec(**{**asdict(base), **stage["change"]})
            outcome = [trial(case, seed, proposed, parent, batches, meta, pool, config, validation, runtime)
                       for seed in config["seeds"]]
            score = sum(Fraction(r["cost"]) for r in outcome) / len(outcome)
            prior_cost = None if best_cost is None else str(best_cost)
            improve = best_cost is None or score < best_cost
            if improve:
                selected, base, best_cost = case, proposed, score
            results.append({"case": case, "parent": parent, "change": stage["change"], "spec": proposed.resolved(),
                            "trials": outcome, "mean": str(score), "prior_mean": prior_cost, "selected_after": selected})
            summary = {"schema_version": 1, "offline_id": meta["archive_id"],
                       "protocol": "A5-C", "complete": len(results) == len(config["stages"]),
                       "validation_bank": validation["dataset_id"], "budget": config["budget"],
                       "results": results, "selected": selected, "selected_spec": base.resolved(), "selected_cost": str(best_cost),
                       "optional_subgates": config["deferred"]}
            save("artifacts/verification/RG04/ablation.json", summary)
            print(f"{case}: validation mean {score}; selected {selected}", flush=True)


if __name__ == "__main__":
    run_all()
