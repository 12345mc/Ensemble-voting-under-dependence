"""Run registered policies on an immutable bank using one certification protocol."""

from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
from uuid import uuid4

from ..core import EdgeIndex
from ..env import PublicPlanningService
from ..policies.baselines import build_policy, policy_names
from ..policies.dp import FinitePriorDP, UnresolvedReference, optimize_fixed
from ..solver.certification import Certifier
from .evaluation import Evaluator, MetricAggregator, budget_curve
from .evidence import encode, replay_proof, save_proof
from .runner import EpisodeRunner


EXTENSION = Path(__file__).resolve().parents[2]
RUNS = EXTENSION / "artifacts/runs"


@dataclass(frozen=True)
class RunReport:
    run_id: str
    summary: dict
    path: Path


class _UnavailableReference:
    def __init__(self, reason):
        self.reason = reason

    def reset(self, public, *, seed):
        raise UnresolvedReference(self.reason)


def source_snapshot():
    root = EXTENSION / "rl_query"
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("ascii"))
        digest.update(b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _seed(seed, repetition):
    identity = f"{seed}:{repetition}".encode("ascii")
    return int.from_bytes(sha256(identity).digest()[:8], "big")


def execute(benchmark, bank, names, *, seed, mode="exact", certification=None, random_repeats=10):
    spec = benchmark.spec()
    benchmark.validate(bank)
    if spec.reference and spec.reference.kind in {"solver_fixture", "historical_fixture"}:
        raise ValueError("This fixture is available for verification, outside R cost benchmarking")
    names = tuple(names)
    if not names or len(names) != len(set(names)) or any(name not in policy_names() for name in names):
        raise ValueError("Choose unique registered policy IDs")
    if mode not in {"exact", "conservative"}:
        raise ValueError("Unknown certification mode")
    if type(random_repeats) is not int or random_repeats <= 0:
        raise ValueError("Random repeats must be positive")
    options = {"node_budget": 2000, "witness_budget": 8}
    if certification:
        if unknown := set(certification) - set(options):
            raise ValueError(f"Unsupported certification options: {sorted(unknown)}")
        options.update(certification)
    exact_reference = bool({"finite_dp", "optimal_fixed"}.intersection(names))
    if exact_reference and mode != "exact":
        raise ValueError("Exact reference policies require exact certification mode")
    planning = PublicPlanningService(Certifier(profile=spec.certificate_profile, **options), spec.epsilon)
    evaluator = Evaluator(spec.epsilon)
    runner = EpisodeRunner(planning, mode=mode)
    horizon = len(EdgeIndex(spec.n).edges)
    aggregator = MetricAggregator(bank, horizon)

    run_id = f"{spec.benchmark_id}-{uuid4().hex}"
    directory = RUNS / run_id
    if directory.resolve() != directory:
        raise ValueError("Run path escaped through a link")
    directory.mkdir(parents=True)
    proofs = directory / "proofs"
    proofs.mkdir()
    effective = {
        "schema_version": 1, "run_id": run_id, "benchmark_id": spec.benchmark_id,
        "benchmark_version": spec.version, "dataset_id": bank.dataset_id, "split": bank.split, "n": spec.n,
        "cert_epsilon": spec.epsilon, "query_cost": spec.query_cost, "cert_mode": mode,
        "certificate_profile": spec.certificate_profile, "certification": options,
        "policies": names, "seed": seed, "random_repeats": random_repeats,
    }
    (directory / "effective_config.json").write_bytes(encode(effective))
    provenance = {
        "source_sha256": source_snapshot(),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=EXTENSION, text=True).strip(),
        "effective_config_sha256": sha256(encode(effective)).hexdigest(),
        "platform": platform.platform(), "python": platform.python_version(), "solver_device": "cpu",
        "versions": {package: importlib.metadata.version(package) for package in ("numpy", "scipy")},
    }
    (directory / "provenance.json").write_bytes(encode(provenance))

    dp = None
    fixed_order = None
    references = {}
    unavailable = {}
    if "finite_dp" in names:
        dp = FinitePriorDP(bank, planning)
        try:
            decision = dp.solve()
            references["finite_dp"] = {"scope": "oracle_prior_reference", "root": decision, "states": len(dp.entries)}
        except UnresolvedReference as error:
            unavailable["finite_dp"] = str(error)
            references["finite_dp"] = {"scope": "oracle_prior_reference", "failure": str(error), "states": len(dp.entries)}
        with (directory / "dp_table.jsonl").open("wb") as handle:
            for state, entry in sorted(dp.entries.items(), key=lambda pair: pair[0].key()):
                handle.write(encode({"state_key": state.key(), "prior_id": dp.prior_id, "entry": entry}))
    if "optimal_fixed" in names:
        try:
            fixed, fixed_order, table = optimize_fixed(bank, planning)
            with (directory / "fixed_table.jsonl").open("wb") as handle:
                for _, entry in sorted(table.items()):
                    handle.write(encode(entry))
            references["optimal_fixed"] = {"scope": "oracle_prior_reference", "root": fixed,
                                            "order": fixed_order, "states": len(table)}
        except UnresolvedReference as error:
            unavailable["optimal_fixed"] = str(error)
            references["optimal_fixed"] = {"scope": "oracle_prior_reference", "failure": str(error)}
    metrics = {}
    proof_cache = {}
    with ExitStack() as stack:
        files = {name: stack.enter_context((directory / f"{name}.jsonl").open("wb"))
                 for name in ("episodes", "transitions", "solver_stats")}
        for name in names:
            episodes = []
            for task in bank.tasks:
                repetitions = random_repeats if name == "random" else 1
                for repetition in range(repetitions):
                    policy = (_UnavailableReference(unavailable[name]) if name in unavailable else
                              build_policy(name, planning, dp=dp, fixed_order=fixed_order))
                    episode = runner.run(task, policy, seed=_seed(seed, repetition))
                    gap = evaluator.measure(task, episode)
                    _record_episode(files, proof_cache, proofs, effective, policy, name, episode, gap, horizon, repetition)
                    episodes.append(episode)
            metrics[name] = aggregator.aggregate(episodes)
    summary = {"run": run_id, "benchmark_id": spec.benchmark_id, "dataset_id": bank.dataset_id,
               "cert_mode": mode, "metrics": metrics, "references": references,
               "all_certified": not unavailable and all(item["mean_cost"] is not None for item in metrics.values())}
    (directory / "summary.json").write_bytes(encode(summary))
    return RunReport(run_id, summary, directory)


def verify_run(run_id):
    if not re.fullmatch(r"[a-z][a-z0-9_]*-[a-f0-9]{32}", run_id):
        raise ValueError("Invalid run ID")
    directory = RUNS / run_id
    proofs = directory / "proofs"
    if proofs.resolve() != proofs:
        raise ValueError("Proof directory escaped through a link")
    items = []
    for name in ("episodes", "transitions"):
        with (directory / f"{name}.jsonl").open(encoding="utf-8") as handle:
            items.extend(json.loads(line) for line in handle)
    refs = {row[key] for row in items for key in ("proof_ref", "initial_proof_ref") if row.get(key)}
    terminal = {row.get("proof_ref") for row in items if row.get("status") == "certified" or row.get("terminated")}
    if None in terminal or not all(replay_proof(proofs, ref, require_pass=ref in terminal) for ref in sorted(refs)):
        raise ValueError("Proof missing or failed independent replay")
    return len(refs)


def _record_episode(files, cache, proofs, config, policy, label, trial, gap, horizon, repetition):
    shared = {key: config[key] for key in ("run_id", "benchmark_id", "dataset_id", "split", "cert_mode", "cert_epsilon")}
    shared.update(task_id=trial.task_id, policy=label, seed=trial.seed, repetition=repetition)

    def reference(assessed):
        if assessed is None:
            return None
        key = assessed.state.key()
        if key not in cache:
            cache[key] = save_proof(proofs, assessed, config["cert_epsilon"])
        return cache[key]

    final = trial.final
    files["episodes"].write(encode({
        **shared, "status": trial.status, "total_cost": trial.cost, "return": trial.reward,
        "queries": [step.edge for step in trial.transitions],
        "final_rule": final.robust.rule_id if final else None, "final_lower": final.robust.lower if final else None,
        "final_upper": final.robust.upper if final else None, "proof_ref": reference(final),
        "initial_proof_ref": reference(trial.initial), "offline_gap": gap, "unresolved_count": trial.unresolved_count,
        "failure_reason": trial.failure_detail or (None if trial.status == "certified" else trial.status),
        "budget_curve": budget_curve(trial, horizon),
    }))
    files["solver_stats"].write(encode({
        **shared, "hypothetical_requests": trial.hypothetical_calls, "public_interval_requests": trial.interval_calls,
        "actual_queries": trial.cost, "episode_seconds": trial.seconds,
        "prediction_fallbacks": getattr(policy, "fallbacks", 0),
        "prediction_unresolved": getattr(policy, "unresolved_predictions", 0),
    }))
    for number, step in enumerate(trial.transitions, start=1):
        assessed = step.assessment
        files["transitions"].write(encode({
            **shared, "step": number, "before": step.before.key(), "after": step.after.key(),
            "action": step.action, "edge": step.edge, "q": step.answer, "cost": step.cost, "reward": step.reward,
            "terminated": step.terminated, "truncated": step.truncated,
            "v_lower": assessed.robust.lower if assessed else None, "v_upper": assessed.robust.upper if assessed else None,
            "cert_status": assessed.certification.status if assessed else "UNRESOLVED", "proof_ref": reference(assessed),
        }))
