"""Measure general-five certification on publicly generated pilot histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
import json
from pathlib import Path
from time import perf_counter

from rl_query.core import InformationState
from rl_query.env import PublicPlanningService
from rl_query.experiments.evidence import encode
from rl_query.experiments.runner import EpisodeRunner
from rl_query.policies.baselines import build_policy
from rl_query.solver.certification import Certifier, verify_certificate
from rl_query.solver.robust import RobustSolver
from rl_query.solver.rules import rule_index
from rl_query.tasks import TaskSpec
from rl_query.tasks.generators import BASE_SEED, FAMILIES, build_pilot
from rl_query.tasks.model import task_payload


EXTENSION = Path(__file__).resolve().parents[1]
EPSILON = F(1, 100)
POLICIES = ("random", "strong3", "triangle")


class TimedPlanning(PublicPlanningService):
    def __init__(self, certifier):
        super().__init__(certifier, EPSILON)
        self.visits = []

    def assess(self, state):
        before = perf_counter()
        result = super().assess(state)
        elapsed = perf_counter() - before
        before = perf_counter()
        hot = super().assess(state)
        hot_elapsed = perf_counter() - before
        assert hot is result
        self.visits.append({
            "state": state.key(), "queried": len(state.observed),
            "cold_seconds": elapsed, "warm_seconds": hot_elapsed,
            "lp_robust": result.robust.lp_calls, "lp_certificate_reported": result.certification.lp_calls,
            "nodes": result.certification.nodes, "result": result.certification.status,
            "method": result.certification.method,
        })
        return result


def check_assessment(planning, assessed, full_value):
    result = assessed.certification
    if result.status == "PASS":
        if full_value > result.threshold or not verify_certificate(
            assessed.state, assessed.robust, EPSILON, result, planning.certifier.moments
        ):
            raise ArithmeticError("Pilot PASS disagrees with offline value or public proof")


def odd_uniform_value(full, law_problem):
    catalogue = rule_index(5)
    values = []
    for rule_id, proof in full.proof.rules:
        rule = catalogue[rule_id]
        if len({weight for weight in rule.weights if weight}) == 1:
            values.append(proof.lower(law_problem.problem(rule.payoff)))
    return max(values)


def profile_task(job):
    index, row, policy_id, node_budget, witness_budget, exact_probe = job
    task = TaskSpec(**row)
    certifier = Certifier(node_budget=node_budget, witness_budget=witness_budget)
    planning = TimedPlanning(certifier)
    start = perf_counter()
    # Offline truth must not warm the online solver or its moment service.
    offline = RobustSolver()
    full_state = task.full_state()
    full = offline.solve(full_state)
    odd = odd_uniform_value(full, offline.moments.build(full_state))
    runner = EpisodeRunner(planning, mode="conservative")
    episode = runner.run(task, build_policy(policy_id, planning.view()), seed=BASE_SEED + index)
    if episode.status != "certified" or episode.reward != -episode.cost or episode.cost > 10:
        raise ArithmeticError(f"Failed pilot episode {index}: {episode.status} {episode.failure_detail}")
    check_assessment(planning, episode.final, full.exact_value)
    rollout = planning.visits.copy()
    extra = []
    for label, state in (
        ("last_edge", InformationState(task.public_marginals(), task.full_state().observed[:-1])),
        ("closest_observed_threshold", min(
            (assessed for assessed in (episode.initial, *(step.assessment for step in episode.transitions))
             if assessed.state.missing),
            key=lambda assessed: abs(full.exact_value - assessed.robust.lower - EPSILON),
            default=episode.final,
        ).state),
    ):
        if exact_probe:
            assessment = planning.assess(state)
            check_assessment(planning, assessment, full.exact_value)
            extra.append({"case": label, **planning.visits[-1]})
    return {
        "index": index, "task_id": task.task_id, "family": task.family, "policy": policy_id,
        "gain": full.exact_value - max(task.public_marginals()),
        "nonuniform_gain": full.exact_value - odd, "queries": episode.cost,
        "unresolved": episode.unresolved_count, "rollout": rollout, "stress": extra,
        "seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--node-budget", type=int, default=16)
    parser.add_argument("--witness-budget", type=int, default=4)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--file", default="pilot.jsonl")
    args = parser.parse_args()
    bank = build_pilot()
    counters = dict.fromkeys(FAMILIES, 0)
    jobs = []
    for index, task in enumerate(bank.tasks):
        turn = counters[task.family]
        counters[task.family] += 1
        if args.stratified and turn >= args.limit // len(FAMILIES):
            continue
        record = task_payload(task, F(1))
        record.pop("probability")
        jobs.append((index, record, POLICIES[turn % len(POLICIES)],
                     args.node_budget, args.witness_budget, turn < 3))
    jobs = jobs[:args.limit]
    directory = EXTENSION / "artifacts/pilot"
    directory.mkdir(parents=True, exist_ok=True)
    if not args.file.endswith(".jsonl") or args.file != Path(args.file).name:
        parser.error("Expected an output file name ending in .jsonl")
    path = directory / args.file
    start = perf_counter()
    with path.open("xb") as output, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for completed, row in enumerate(pool.map(profile_task, jobs, chunksize=1), start=1):
            output.write(encode(row))
            output.flush()
            if completed % 8 == 0 or completed == len(jobs):
                print(f"{completed}/{len(jobs)} tasks in {perf_counter() - start:.1f}s", flush=True)
    path.with_suffix(".json").write_bytes(encode({
        "pilot_id": bank.dataset_id, "tasks": len(jobs), "seconds": perf_counter() - start,
        "workers": args.workers, "node_budget": args.node_budget, "witness_budget": args.witness_budget,
        "rows": path.name,
    }))


if __name__ == "__main__":
    main()
