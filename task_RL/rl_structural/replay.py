"""Index-packed, size-specific replay for bounded structural runs."""

import numpy as np
import torch

from rl_structural.edge_index import EdgeIndex

FIELDS = ("node", "edge", "global_features", "triangle", "action_mask")


class StructuralReplay:
    def __init__(self, n, capacity, device):
        index = EdgeIndex(n)
        edges, triangles = len(index.edges), len(index.triples)
        # At most one new successor per accepted query and one root per episode.
        state_capacity = 2 * capacity + edges + 1
        shapes = ((n, 1), (edges, 5), (13,), (triangles, 6), (edges,))
        self.states = tuple(torch.empty((state_capacity, *shape), device=device,
                                       dtype=torch.bool if i == 4 else torch.float32)
                            for i, shape in enumerate(shapes))
        self.transitions = torch.empty((capacity, 5), device=device, dtype=torch.int32)
        self.size = 0
        self.keys = {}

    def add(self, trajectories):
        first_state = len(self.keys)
        new_states, records = [], []
        for path in trajectories:
            ids = []
            for key, features in path.states:
                if key not in self.keys:
                    self.keys[key] = len(self.keys)
                    new_states.append(features)
                ids.append(self.keys[key])
            for i, action in enumerate(path.actions):
                j = min(i + 3, len(path.actions))
                records.append((ids[i], action, ids[j], -(j - i), j == len(path.actions)))
        end = self.size + len(records)
        if end > len(self.transitions) or len(self.keys) > len(self.states[0]):
            raise ValueError("Structural replay exceeded its frozen capacity")
        if new_states:
            for field, column in zip(FIELDS, self.states, strict=True):
                block = np.stack([getattr(state, field) for state in new_states])
                column[first_state:len(self.keys)].copy_(torch.from_numpy(block))
        self.transitions[self.size:end].copy_(torch.as_tensor(records, dtype=torch.int32))
        self.size = end

    def batch(self, sample):
        current, actions, successor, rewards, terminal = self.transitions[sample].T
        return (tuple(column[current] for column in self.states[:4]), actions.long(),
                tuple(column[successor] for column in self.states[:4]), rewards.float(),
                self.states[4][successor], terminal.bool())

    def state_dict(self):
        return {"size": self.size, "keys": list(self.keys),
                "states": [c[:len(self.keys)].cpu().clone() for c in self.states],
                "transitions": self.transitions[:self.size].cpu().clone()}

    def load_state_dict(self, data):
        self.size = data["size"]
        self.keys = dict(zip(data["keys"], range(len(data["keys"])), strict=True))
        for target, source in zip(self.states, data["states"], strict=True):
            target[:len(source)].copy_(source)
        self.transitions[:self.size].copy_(data["transitions"])
