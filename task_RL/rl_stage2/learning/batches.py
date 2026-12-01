"""Columnar replay and double-buffered pinned memory for batched DQN."""

from operator import attrgetter

import numpy as np
import torch

COLUMNS = {
    "node": attrgetter("observation.node"),
    "edge": attrgetter("observation.edge"),
    "global_features": attrgetter("observation.global_features"),
    "mask": attrgetter("observation.action_mask"),
    "actions": attrgetter("action"),
    "rewards": attrgetter("reward"),
    "next_node": attrgetter("next_observation.node"),
    "next_edge": attrgetter("next_observation.edge"),
    "next_global": attrgetter("next_observation.global_features"),
    "next_mask": attrgetter("next_observation.action_mask"),
    "terminal": attrgetter("terminated"),
}

DTYPES = {"actions": torch.long, "mask": torch.bool, "next_mask": torch.bool, "terminal": torch.bool}


class ColumnReplay:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.columns = {}
        self.size = self.cursor = 0

    def __len__(self):
        return self.size

    def extend(self, rows):
        if not rows:
            return
        for item in rows:
            item.validate()
        self.append({name: np.stack([project(item) for item in rows]) for name, project in COLUMNS.items()})

    def append(self, columns):
        if columns.keys() != COLUMNS.keys():
            raise ValueError("Replay columns do not match the public schema")
        incoming = {key: torch.as_tensor(value, dtype=DTYPES.get(key, torch.float32), device="cpu")
                    for key, value in columns.items()}
        length = len(incoming["actions"])
        if length == 0:
            return
        if any(len(values) != length for values in incoming.values()):
            raise ValueError("Replay columns have inconsistent lengths")
        actions = incoming["actions"]
        if (actions.min() < 0 or actions.max() >= incoming["mask"].shape[1]
                or not incoming["mask"].gather(1, actions[:, None]).all()
                or not torch.equal(incoming["terminal"], ~incoming["next_mask"].any(dim=1))
                or not (incoming["rewards"] == -1).all()):
            raise ValueError("Invalid action, reward or terminal mask in replay")
        if not self.columns:
            self.columns = {key: torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype)
                            for key, value in incoming.items()}
        if any(value.shape[1:] != self.columns[key].shape[1:] for key, value in incoming.items()):
            raise ValueError("Replay shapes changed")
        skip = max(0, length - self.capacity)
        cursor = (self.cursor + skip) % self.capacity
        count = length - skip
        first = min(self.capacity - cursor, count)
        for key, value in incoming.items():
            target = self.columns[key]
            target[cursor:cursor + first].copy_(value[skip:skip + first])
            target[:count - first].copy_(value[skip + first:])
        self.size = min(self.capacity, self.size + length)
        self.cursor = (self.cursor + length) % self.capacity

    def state_dict(self):
        return {"capacity": self.capacity, "size": self.size, "cursor": self.cursor,
                "columns": {key: value[:self.size].clone() for key, value in self.columns.items()}}

    @classmethod
    def from_state_dict(cls, state):
        result = cls(state["capacity"])
        if state["size"]:
            result.append(state["columns"])
        if result.size != state["size"] or not 0 <= state["cursor"] < result.capacity:
            raise ValueError("Inconsistent replay checkpoint")
        if result.size < result.capacity and state["cursor"] != result.size:
            raise ValueError("Invalid replay checkpoint cursor")
        result.cursor = state["cursor"]
        return result


class BatchGather:
    def __init__(self, replay, batch_size, device, *, resident=False):
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")
        self.replay = replay
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.resident = ({key: values[:replay.size].to(device) for key, values in replay.columns.items()}
                         if resident else {})
        pin = self.device.type == "cuda" and not self.resident
        self.slots = [{key: torch.empty((batch_size, *column.shape[1:]), dtype=column.dtype, pin_memory=pin)
                       for key, column in replay.columns.items()} for _ in range(2 if pin else 1)]
        self.events = [torch.cuda.Event() for _ in self.slots] if pin else []
        self.used = [False] * len(self.slots)
        self.slot = 0

    def gather(self, indices, *, for_profile=None):
        indices = torch.as_tensor(indices, dtype=torch.long)
        if indices.shape != (self.batch_size,):
            raise ValueError("Batch indices do not match the configured size")
        if self.resident:
            if for_profile:
                for_profile("h2d-start")
            index = indices.to(self.device)
            batch = {key: torch.index_select(values, 0, index) for key, values in self.resident.items()}
            active = (~self.replay.columns["terminal"].index_select(0, indices)).nonzero().flatten()
            batch["active"] = active.to(self.device, non_blocking=True)
            if for_profile:
                for_profile("h2d-end")
            return batch
        slot = self.slot
        host = self.slots[slot]
        if self.events and self.used[slot]:
            self.events[slot].synchronize()
        for key, values in self.replay.columns.items():
            torch.index_select(values, 0, indices, out=host[key])
        self.slot = (slot + 1) % len(self.slots)
        active = (~host["terminal"]).nonzero().flatten()
        if not self.events:
            return {**host, "active": active}
        if for_profile:
            for_profile("h2d-start")
        batch = {key: value.to(self.device, non_blocking=True) for key, value in host.items()}
        batch["active"] = active.to(self.device, non_blocking=True)
        self.events[slot].record()
        if for_profile:
            for_profile("h2d-end")
        self.used[slot] = True
        return batch
