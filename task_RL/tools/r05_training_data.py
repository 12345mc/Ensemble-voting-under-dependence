"""Create public contiguous replay rows and run versioned CPU-only rollout waves."""

from io import BytesIO

from train_ablation import FIELDS, FrozenBatches, load_bank
from rl_stage2.core.features import encode_public
from rl_stage2.env.cache import AssessmentCache
from rl_stage2.env.rollout import TimedPlanning, collect
from rl_stage2.learning.ablation import PilotSpec, network_for, public_scores
import numpy as np
import torch

_BANK = _ACTOR = _PLANNING = _SPEC = _VERSION = None


def setup_worker(split, options):
    global _BANK, _ACTOR, _PLANNING, _SPEC
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _BANK = load_bank(split)
    _SPEC = PilotSpec(**options)
    _ACTOR = network_for(_SPEC).eval()
    _PLANNING = TimedPlanning(AssessmentCache(split))


def public_rows(episodes, observed):
    """Construct targets only from queries in the same normal episode."""
    arrays = {key: [] for section in ("cur", "next") for key in (f"{section}_{field}" for field in FIELDS)}
    arrays.update(actions=[], returns=[])
    keys = tuple(FIELDS.items())
    for episode in episodes:
        trace = episode.transitions
        for step, transition in enumerate(trace):
            endpoint = min(step + 3, len(trace))
            current = observed[id(transition.observation)]
            successor = None if endpoint == len(trace) else observed[id(trace[endpoint].observation)]
            for field, attr in keys:
                value = getattr(current, attr)
                arrays[f"cur_{field}"].append(value)
                arrays[f"next_{field}"].append(np.zeros_like(value) if successor is None else getattr(successor, attr))
            arrays["actions"].append(transition.action)
            arrays["returns"].append(step - endpoint)
    if not arrays["actions"]:
        return None
    return {**{name: np.stack(rows) for name, rows in arrays.items() if name not in ("actions", "returns")},
            "actions": np.asarray(arrays["actions"], dtype=np.int64),
            "returns": np.asarray(arrays["returns"], dtype=np.float32)}


def run_block(jobs, snapshot, version, epsilon):
    global _VERSION
    if torch.cuda.is_initialized():
        raise ValueError("R05 certification worker must stay on CPU")
    if _VERSION != version:
        _ACTOR.load_state_dict(torch.load(BytesIO(snapshot), map_location="cpu", weights_only=True), strict=True)
        _VERSION = version
    observed = {}

    def encode(assessed):
        features = encode_public(assessed)
        if _BANK.split == "train":
            observed[id(assessed.observation)] = features
        return features

    def score(network, states):
        return public_scores(network, states, _SPEC)

    tasks = [_BANK.tasks[index] for index, _ in jobs]
    episodes = collect(_ACTOR, tasks, _PLANNING, policy_version=version, exploration=epsilon,
                       seeds=[seed for _, seed in jobs], encode=encode, score_batch=score)
    rows = [{"index": index, "id": episode.task, "seed": seed, "family": episode.family, "profile": episode.profile,
             "cost": len(episode.queries), "queries": episode.queries, "status": "certified",
             "unresolved": episode.unresolved, "proof_ref": episode.proof_ref, "policy_version": version}
            for (index, seed), episode in zip(jobs, episodes, strict=True)]
    replay = public_rows(episodes, observed) if _BANK.split == "train" else None
    return rows, replay


class CombinedReplay:
    """Keep immutable offline rows and accepted online rows in contiguous tensor columns."""

    def __init__(self, manifest, capacity, device):
        offline = FrozenBatches(manifest, "cpu")
        self.offline = offline.count
        self.device = device
        self.size = self.offline
        source = {f"cur_{field}": offline.arrays[f"cur_{field}"] for field in FIELDS}
        source.update({f"next_{field}": offline.arrays[f"three_{field}"] for field in FIELDS})
        source.update(returns=offline.arrays["three_unshaped"], actions=offline.arrays["actions"])
        self.host = {name: np.empty((capacity + self.offline, *value.shape[1:]), dtype=value.dtype)
                     for name, value in source.items()}
        self.cache = {name: torch.empty_like(torch.from_numpy(value), device=device) for name, value in self.host.items()}
        self.put(0, source)

    def put(self, offset, arrays):
        count = len(arrays["actions"])
        end = offset + count
        if arrays.keys() != self.host.keys() or not 0 <= offset <= end <= len(self.host["actions"]):
            raise ValueError("Replay block is outside its fixed capacity or schema")
        for name, rows in arrays.items():
            column = self.host[name][offset:end]
            if rows.shape != column.shape or rows.dtype != column.dtype:
                raise ValueError(f"Unexpected online replay column {name}")
            column[:] = rows
            self.cache[name][offset:end].copy_(torch.from_numpy(column))

    def extend(self, arrays):
        if arrays is None:
            return
        chosen = arrays["actions"]
        if (np.any((chosen < 0) | (chosen >= 10)) or not arrays["cur_mask"][np.arange(len(chosen)), chosen].all()
                or not np.isin(arrays["returns"], (-3, -2, -1)).all()
                or np.any((arrays["returns"] != -3) & arrays["next_mask"].any(axis=1))):
            raise ValueError("Illegal or incorrectly terminated R05 sample")
        self.put(self.size, arrays)
        self.size += len(chosen)

    def online_state(self):
        return {name: torch.from_numpy(value[self.offline:self.size]) for name, value in self.host.items()}

    def restore_online(self, state):
        self.extend({name: value.numpy() for name, value in state.items()})

    def batches(self, rng, count, *, mixed):
        if mixed:
            indices = np.stack([np.r_[rng.choice(self.offline, 64, replace=False),
                                      rng.choice(self.size - self.offline, 64, replace=False) + self.offline]
                                for _ in range(count)])
        else:
            indices = np.stack([rng.choice(self.offline, 128, replace=False) for _ in range(count)])
        active_rows, active_slots = np.nonzero(self.host["next_mask"][indices].any(axis=2))
        offsets = np.r_[0, np.cumsum(np.bincount(active_rows, minlength=count))]
        device_indices = torch.from_numpy(indices).to(self.device)
        device_slots = torch.from_numpy(active_slots).to(self.device)
        for index, low, high in zip(device_indices.unbind(), offsets[:-1], offsets[1:], strict=True):
            batch = {name: values.index_select(0, index) for name, values in self.cache.items()}
            batch["active"] = device_slots[low:high]
            yield batch
