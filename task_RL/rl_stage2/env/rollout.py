"""Collect authenticated, versioned CPU rollout waves from frozen tasks."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from rl_stage2.adapters.legacy import CERTIFICATION, EPSILON, activate_legacy

activate_legacy()
from rl_query.env import PairQueryEnv, PublicPlanningService
from rl_query.learning.networks import tensor_batch
from rl_query.learning.replay import Transition
from rl_query.solver.certification import Certifier, verify_certificate
from rl_query.tasks import QueryOracle


@dataclass(frozen=True)
class Episode:
    task: str
    family: str
    profile: str
    transitions: tuple
    unresolved: int
    queries: tuple
    policy_version: int
    proof_ref: str | None


class TimedPlanning(PublicPlanningService):
    def __init__(self, cache=None):
        super().__init__(Certifier(profile="general", **CERTIFICATION), EPSILON)
        self.storage = cache
        self.seconds = []
        self.hits = 0

    def assess(self, state):
        before = super().assess.cache_info().hits
        start = perf_counter()
        result = self.storage.get(state) if self.storage is not None else None
        if result is None:
            result = super().assess(state)
            if self.storage is not None:
                self.storage.put(result)
        else:
            self.hits += 1
        self.seconds.append(perf_counter() - start)
        self.hits += super().assess.cache_info().hits - before
        return result


@torch.inference_mode()
def score(network, observations, *, device="cpu"):
    node, edge, global_features, mask = tensor_batch(observations, device)
    return network(node, edge, global_features).masked_fill(~mask, -torch.inf)


def collect(network, tasks, planning, *, policy_version, exploration=0.0, seeds=None, stable_ties=False,
            reference=None, trace_comparison=None, encode=None, score_batch=score):
    """Run one fixed policy wave. Returned replay contains only public tensors."""
    if seeds is None:
        seeds = (0,) * len(tasks)
    rng = [np.random.default_rng(seed) for seed in seeds]
    if len(rng) != len(tasks):
        raise ValueError("One exploration seed is required for each task")
    environments = [PairQueryEnv(QueryOracle(task), planning, epsilon=EPSILON, mode="conservative") for task in tasks]
    transitions = [[] for _ in tasks]
    answers = [[] for _ in tasks]
    for env in environments:
        env.reset()
    while True:
        pending = [index for index, env in enumerate(environments) if not env.terminated and not env.truncated]
        if not pending:
            break
        public = [(environments[index].observation if encode is None else encode(environments[index].assessed))
                  for index in pending]
        values = score_batch(network, public)
        if stable_ties:
            chosen = (values >= values.max(dim=1, keepdim=True).values - 1e-6).to(torch.int8).argmax(dim=1)
        else:
            chosen = values.argmax(dim=1)
        for rank, (index, action) in enumerate(zip(pending, chosen.tolist(), strict=True)):
            env = environments[index]
            observation = env.observation
            step = len(transitions[index])
            if reference is not None:
                if step >= len(reference[index]):
                    raise ValueError("The shared reference ended before the certification result")
                expected, _ = reference[index][step]
                if action != expected:
                    if not observation.action_mask[expected]:
                        raise ValueError("The shared reference selected an illegal edge")
                    scored = values[rank]
                    delta = float(scored.max() - scored[expected])
                    if delta > 1e-5 * (1 + abs(float(scored.max()))):
                        raise ValueError(f"Reference action disagrees materially on {tasks[index].task_id}: {delta:g}")
                    if trace_comparison is not None:
                        trace_comparison.append(delta)
                    action = expected
            if exploration and rng[index].random() < exploration:
                action = int(rng[index].choice(np.flatnonzero(observation.action_mask)))
            successor, reward, terminated, truncated, info = env.step(action)
            if truncated:
                raise RuntimeError(f"Certification failed on {tasks[index].task_id}: {env.failure_detail}")
            if reference is not None and str(info["q"]) != reference[index][step][1]:
                raise ValueError("Public oracle answer changed from the shared trace")
            row = Transition(observation, action, reward, successor, terminated)
            row.validate()
            transitions[index].append(row)
            answers[index].append((action, str(info["q"])))
    for index, env in enumerate(environments):
        final = env.assessed
        if (not env.terminated or env.truncated or final is None
                or not verify_certificate(final.state, final.robust, EPSILON, final.certification)):
            raise ArithmeticError("A rollout failed to obtain a replayable stopping certificate")
        if reference is not None and len(answers[index]) != len(reference[index]):
            raise ValueError("The shared reference and replay terminated at different states")
    return tuple(Episode(task.task_id, task.family, task.profile_id, tuple(rows), env.unresolved_count,
                         tuple(trace), policy_version,
                         planning.storage.references[env.state.key()] if planning.storage is not None else None)
                 for task, rows, env, trace in zip(tasks, transitions, environments, answers, strict=True))
