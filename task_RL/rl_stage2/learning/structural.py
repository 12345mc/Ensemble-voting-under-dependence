"""Shared edge scoring with independent graph buffers for each size."""

import torch

from rl_stage2.core.edge_index import EdgeIndex
from rl_stage2.learning.ablation import PilotGraph, PilotSpec, pilot_targets
from rl_stage2.learning.learner import Learner


class StructuralGraph(PilotGraph):
    def __init__(self):
        super().__init__(PilotSpec(certified_features=True, triangles=True, nstep=3))
        graph = EdgeIndex(7)
        self.register_buffer("edge_index_7", torch.tensor(graph.edges).T.contiguous(), persistent=False)
        incidence = torch.tensor([[a in triple for triple in graph.triangle_actions]
                                  for a in range(len(graph.edges))], dtype=torch.float32)
        self.register_buffer("incidence_7", incidence / incidence.sum(dim=1, keepdim=True), persistent=False)

    def forward(self, node, edge, global_features, triangles):
        index, incidence = (self.edge_index, self.incidence) if node.shape[1] == 5 else (
            self.edge_index_7, self.incidence_7)
        nodes = self.node_encoder(node)
        edges = self.edge_encoder(edge) + incidence @ self.triangle_encoder(triangles)
        for layer in self.layers:
            nodes = layer(nodes, edges, index)
        graph = self.context(torch.cat((nodes.mean(dim=1), global_features), dim=-1))
        left, right = (nodes[:, i] for i in index)
        features = torch.cat((left + right, (left - right).abs(), edges,
                              graph[:, None].expand_as(edges)), dim=-1)
        return self.scorer(features).squeeze(-1)


class StructuralLearner(Learner):
    def __init__(self, weights, device):
        super().__init__(weights, device, model=StructuralGraph())

    def update(self, batch):
        values = self.online(*batch["current"]).gather(1, batch["actions"][:, None]).flatten()
        targets = pilot_targets(self.online, self.target, batch["successor"], batch["mask"],
                                batch["returns"], batch["active"])
        return self.optimize(torch.nn.functional.smooth_l1_loss(values, targets))
