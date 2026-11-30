"""Bounded multi-process rollout with versioned CPU-only policy replicas."""

from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from multiprocessing import get_context
import os

import torch

from rl_stage2.adapters.legacy import load_bank
from rl_stage2.env.rollout import TimedPlanning, collect
from rl_query.learning.networks import QNetwork

_BANKS = {}
_ACTOR = None
_PLANNING = None
_VERSION = None


def _process_setup():
    global _ACTOR, _PLANNING
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("Rollout workers may only use CPU inference")
    _ACTOR = QNetwork(5, 32).eval()
    _PLANNING = TimedPlanning()


def _run_block(split, jobs, snapshot, version, exploration):
    global _VERSION
    if split not in _BANKS:
        _BANKS[split] = load_bank(split)
    if _VERSION != version:
        weights = torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True)
        _ACTOR.load_state_dict(weights, strict=True)
        _VERSION = version
    bank = _BANKS[split]
    tasks = [bank.tasks[index] for index, _ in jobs]
    return collect(_ACTOR, tasks, _PLANNING, policy_version=version,
                   exploration=exploration, seeds=[seed for _, seed in jobs])


class RolloutWaves:
    """Finish each policy wave in submission order before exposing its samples."""

    def __init__(self, workers, *, tasks_per_worker=8):
        if workers not in (1, 2, 4, 8) or tasks_per_worker < 1:
            raise ValueError("Unsupported rollout wave size")
        self.workers = workers
        self.tasks_per_worker = tasks_per_worker
        self.max_tasks = workers * tasks_per_worker
        self.pool = None
        self.previous = None

    def __enter__(self):
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"
        self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn"),
                                        initializer=_process_setup)
        return self

    def __exit__(self, exc_type, *_):
        self.pool.shutdown(wait=True, cancel_futures=exc_type is not None)
        self.pool = None

    def run(self, network, split, jobs, *, version, exploration=0.0):
        if self.pool is None or not 0 < len(jobs) <= self.max_tasks:
            raise ValueError("Rollout wave exceeds its bounded workload")
        if split not in ("train", "validation") or not 0 <= exploration <= 1 or version < 0:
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
        futures = [self.pool.submit(_run_block, split, jobs[start:start + tasks_per_block],
                                    snapshot, version, exploration)
                   for start in range(0, len(jobs), tasks_per_block)]
        result = tuple(episode for future in futures for episode in future.result())
        if len(result) != len(jobs) or any(episode.policy_version != version for episode in result):
            raise ArithmeticError("Rollout wave lost records or mixed policy versions")
        return result
