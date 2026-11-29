"""Edge scoring networks for masked DQN."""

import numpy as np
import torch
from torch import nn

from ..core import EdgeIndex


def tensor_batch(observations, device):
    return tuple(torch.as_tensor(np.stack([getattr(row, name) for row in observations]), device=device)
                 for name in ("node", "edge", "global_features", "action_mask"))


def masked_argmax(values, mask):
    if values.shape != mask.shape or not mask.any(dim=-1).all():
        raise ValueError("Action selection requires a legal edge in each row")
    return values.masked_fill(~mask, -torch.inf).argmax(dim=-1)


class MessageLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU())
        self.update = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU())

    def forward(self, nodes, edges, index):
        left, right = index
        first = self.message(torch.cat((nodes[:, left], nodes[:, right], edges), dim=-1))
        second = self.message(torch.cat((nodes[:, right], nodes[:, left], edges), dim=-1))
        incoming = torch.zeros_like(nodes)
        incoming.index_add_(1, left, first)
        incoming.index_add_(1, right, second)
        mean = incoming / (nodes.shape[1] - 1)
        return nodes + self.update(torch.cat((nodes, mean), dim=-1))


class QNetwork(nn.Module):
    def __init__(self, n, hidden=64):
        super().__init__()
        self.register_buffer("edge_index", torch.tensor(EdgeIndex(n).edges).T.contiguous(), persistent=False)
        self.encode_node = nn.Sequential(nn.Linear(1, hidden), nn.ReLU())
        self.encode_edge = nn.Sequential(nn.Linear(4, hidden), nn.ReLU())
        self.layers = nn.ModuleList([MessageLayer(hidden), MessageLayer(hidden)])
        self.context = nn.Sequential(nn.Linear(hidden + 4, hidden), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(4 * hidden, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, node, edge, global_features, edge_index=None):
        index = self.edge_index if edge_index is None else edge_index
        nodes, edges = self.encode_node(node), self.encode_edge(edge)
        for layer in self.layers:
            nodes = layer(nodes, edges, index)
        graph = self.context(torch.cat((nodes.mean(dim=1), global_features), dim=-1))
        left, right = (nodes[:, endpoint] for endpoint in index)
        features = torch.cat((left + right, (left - right).abs(), edges,
                              graph[:, None].expand_as(edges)), dim=-1)
        return self.score(features).squeeze(-1)


class MLPQNetwork(nn.Module):
    def __init__(self, n, hidden=64):
        super().__init__()
        edges = len(EdgeIndex(n).edges)
        self.score = nn.Sequential(nn.Linear(n + 4 * edges + 4, 2 * hidden), nn.ReLU(),
                                   nn.Linear(2 * hidden, 2 * hidden), nn.ReLU(),
                                   nn.Linear(2 * hidden, edges))

    def forward(self, node, edge, global_features, edge_index=None):
        return self.score(torch.cat((node.flatten(1), edge.flatten(1), global_features), dim=-1))
