"""Bounded multi-process rollout with versioned CPU-only policy replicas."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from multiprocessing import get_context
import os

import torch

from rl_stage2.adapters.legacy import load_bank
from rl_stage2.env.cache import AssessmentCache
from rl_stage2.env.rollout import TimedPlanning, collect
from rl_query.learning.networks import QNetwork

_BANK = None
_ACTOR = None
_PLANNING = None
_VERSION = None


@dataclass(frozen=True)
class ValidationCost:
    task: str
    cost: int
    unresolved: int
    policy_version: int
    proof_ref: str


def _process_setup(split):
    global _ACTOR, _BANK, _PLANNING
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("Rollout workers may only use CPU inference")
    _ACTOR = QNetwork(5, 32).eval()
    _BANK = load_bank(split)
    _PLANNING = TimedPlanning(AssessmentCache(split))


def _run_block(jobs, snapshot, version, exploration):
    global _VERSION
    if _VERSION != version:
        weights = torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True)
        _ACTOR.load_state_dict(weights, strict=True)
        _VERSION = version
    tasks = [_BANK.tasks[index] for index, _ in jobs]
    result = collect(_ACTOR, tasks, _PLANNING, policy_version=version,
                     exploration=exploration, seeds=[seed for _, seed in jobs])
    if _BANK.split == "validation":
        return tuple(ValidationCost(ep.task, len(ep.queries), ep.unresolved, ep.policy_version, ep.proof_ref) for ep in result)
    return result


class RolloutWaves:
    """Finish each policy wave in submission order before exposing its samples."""

    def __init__(self, workers, *, tasks_per_worker=8, split="train"):
        if not 1 <= workers <= (os.cpu_count() or 1) or tasks_per_worker < 1:
            raise ValueError("Unsupported rollout wave size")
        self.workers = workers
        if split not in ("train", "validation"):
            raise ValueError("Rollout workers require an approved, fixed split")
        self.split = split
        self.tasks_per_worker = tasks_per_worker
        self.max_tasks = workers * tasks_per_worker
        self.pool = None
        self.previous = None

    def __enter__(self):
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"
        cache = AssessmentCache(self.split)
        cache.database.close()
        self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn"),
                                        initializer=_process_setup, initargs=(self.split,))
        return self

    def __exit__(self, exc_type, *_):
        self.pool.shutdown(wait=True, cancel_futures=exc_type is not None)
        self.pool = None

    def run(self, network, split, jobs, *, version, exploration=0.0):
        if self.pool is None or not 0 < len(jobs) <= self.max_tasks:
            raise ValueError("Rollout wave exceeds its bounded workload")
        if split != self.split or not 0 <= exploration <= 1 or version < 0:
            raise ValueError("Unexpected rollout split, policy version, or exploration setting")
        if split == "validation" and exploration:
            raise ValueError("Validation must use deterministic greedy inference")
        if self.previous is not None and version <= self.previous:
            raise ValueError("Policy snapshot versions must increase across waves")
        self.previous = version
        payload = BytesIO()
        torch.save({key: tensor.detach().cpu() for key, tensor in network.state_dict().items()}, payload)
        snapshot = payload.getvalue()
        tasks_per_block = (len(jobs) + self.workers - 1) // self.workers
        futures = [self.pool.submit(_run_block, jobs[start:start + tasks_per_block],
                                    snapshot, version, exploration)
                   for start in range(0, len(jobs), tasks_per_block)]
        result = tuple(episode for future in futures for episode in future.result())
        if len(result) != len(jobs) or any(episode.policy_version != version for episode in result):
            raise ArithmeticError("Rollout wave lost records or mixed policy versions")
        return result
