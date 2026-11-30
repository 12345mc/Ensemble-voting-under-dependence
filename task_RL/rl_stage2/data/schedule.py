"""Deterministic covered epochs and an original sampling-law control."""

from collections import defaultdict

import numpy as np


class TaskSchedule:
    def __init__(self, bank, *, seed, variant):
        if bank.split != "train" or variant not in ("coverage", "replacement"):
            raise ValueError("Task schedules require the frozen train bank")
        self.bank = bank
        self.rng = np.random.default_rng(seed)
        self.variant = variant
        self.epoch = 0
        self.order = np.empty(0, dtype=np.int64)
        self.cursor = 0
        groups = defaultdict(list)
        for i, task in enumerate(bank.tasks):
            groups[task.family, task.profile_id].append(i)
        self.strata = tuple(tuple(values) for _, values in sorted(groups.items()))
        self.weights = np.asarray([float(weight) for weight in bank.probabilities])
        if variant == "coverage" and not np.all(self.weights == self.weights[0]):
            raise ValueError("This coverage sampler requires equal-weight tasks")

    def next_epoch(self):
        groups = [self.rng.permutation(group).tolist() for group in self.strata]
        stack = []
        while groups:
            fresh = []
            for group_index in self.rng.permutation(len(groups)):
                group = groups[int(group_index)]
                stack.append(group.pop())
                if group:
                    fresh.append(group)
            groups = fresh
        self.epoch += 1
        self.order = np.asarray(stack, dtype=np.int64)
        self.cursor = 0

    def next(self, count):
        if not 1 <= count:
            raise ValueError("Task batch size must be positive")
        if self.variant == "replacement":
            indexes = self.rng.choice(len(self.bank.tasks), count, p=self.weights)
        else:
            if self.cursor == len(self.order):
                self.next_epoch()
            indexes = self.order[self.cursor:self.cursor + count]
            self.cursor += len(indexes)
        seeds = self.rng.integers(0, 2**63, size=len(indexes))
        return list(zip(map(int, indexes), map(int, seeds), strict=True))

    def state_dict(self):
        return {"variant": self.variant, "bank": self.bank.dataset_id, "epoch": self.epoch, "cursor": self.cursor,
                "order": self.order.tolist(), "rng": self.rng.bit_generator.state}

    def load_state_dict(self, state):
        if (state["variant"], state["bank"]) != (self.variant, self.bank.dataset_id):
            raise ValueError("Snapshot belongs to another task schedule")
        order = tuple(state["order"])
        if order and sorted(order) != list(range(len(self.bank.tasks))):
            raise ValueError("Task epoch is not a permutation of the train bank")
        if not 0 <= state["cursor"] <= len(order):
            raise ValueError("Task epoch cursor is out of bounds")
        self.order = np.asarray(order, dtype=np.int64)
        self.cursor = state["cursor"]
        self.epoch = state["epoch"]
        self.rng.bit_generator.state = state["rng"]
