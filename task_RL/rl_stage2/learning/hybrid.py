"""Matched mixed-source replay with optional within-source depth strata."""

from collections import Counter

import numpy as np
import torch

from rl_stage2.learning.batches import BatchGather

RATIOS = (25, 35, 25, 15)
NAMES = ("early", "middle", "late", "terminal")


def allocate(count, available):
    total = sum(RATIOS[index] for index in available)
    if not total:
        raise ValueError("Cannot sample from empty replay strata")
    scaled = {index: count * RATIOS[index] for index in available}
    quotas = {index: size // total for index, size in scaled.items()}
    remainder = count - sum(quotas.values())
    for index in sorted(quotas, key=lambda item: (-(scaled[item] % total), item))[:remainder]:
        quotas[index] += 1
    return quotas


def group_labels(replay):
    mask = replay.columns["mask"][:len(replay)].numpy()
    terminal = replay.columns["terminal"][:len(replay)].numpy()
    depth = 10 - np.count_nonzero(mask, axis=1)
    return np.where(terminal, 3, depth * 3 // 10)


class SourceSampler:
    def __init__(self, replay, wanted, device, *, balanced):
        self.replay = replay
        self.wanted = wanted
        self.device = device
        self.balanced = balanced
        self.gather = BatchGather(replay, wanted, device)
        self.refresh()

    def refresh(self):
        self.labels = group_labels(self.replay)
        self.bins = {int(group): np.flatnonzero(self.labels == group) for group in np.unique(self.labels)}

    def sample(self, rng, statistics):
        if self.balanced:
            quota = allocate(self.wanted, self.bins)
            candidates = [rng.choice(self.bins[group], count, replace=len(self.bins[group]) < count)
                          for group, count in quota.items() if count]
            indices = rng.permutation(np.concatenate(candidates))
        else:
            indices = rng.choice(len(self.replay), self.wanted, replace=len(self.replay) < self.wanted)
        statistics["samples"] += len(indices)
        statistics["duplicates_within_batch"] += len(indices) - len(np.unique(indices))
        counts = np.bincount(self.labels[indices], minlength=4)
        for name, amount in zip(NAMES, counts, strict=True):
            statistics[name] += int(amount)
        return self.gather.gather(indices)


class MixedReplay:
    def __init__(self, offline, batch_size, device, *, balanced):
        if batch_size % 2:
            raise ValueError("The matched 1:1 replay requires an even batch size")
        self.offline_full = SourceSampler(offline, batch_size, device, balanced=balanced)
        self.offline_half = SourceSampler(offline, batch_size // 2, device, balanced=balanced)
        self.balanced = balanced
        self.device = device
        self.online = None

    def update_online(self, replay):
        if self.online is None or self.online.replay is not replay:
            self.online = SourceSampler(replay, self.offline_half.wanted, self.device, balanced=self.balanced)
        else:
            self.online.refresh()

    def sample_offline(self, rng, counts):
        return self.offline_full.sample(rng, counts["offline"])

    def sample_mixed(self, rng, counts):
        if self.online is None:
            raise ValueError("Online replay must have accepted training transitions")
        offline = self.offline_half.sample(rng, counts["offline"])
        online = self.online.sample(rng, counts["online"])
        offset = self.offline_half.wanted
        return {key: torch.cat((value, online[key] + offset if key == "active" else online[key]))
                for key, value in offline.items()}


def new_counts():
    return {"offline": Counter(), "online": Counter()}
