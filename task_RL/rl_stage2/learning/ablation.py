"""Versioned model and target variants for the fixed five-model R04 pilot."""

from dataclasses import asdict, dataclass
from fractions import Fraction as F

import numpy as np
import torch
from torch import nn

from rl_stage2.adapters.legacy import OBSERVATION_SCHEMA
from rl_stage2.core.features import EDGES, TRIPLE_EDGES
from rl_stage2.learning.learner import Learner, QNetwork
from rl_query.learning.networks import MessageLayer


@dataclass(frozen=True)
class PilotSpec:
    certified_features: bool = False
    triangles: bool = False
    nstep: int = 1
    alpha: int = 0
    model: str = "graph"

    def __post_init__(self):
        if self.nstep not in (1, 3) or self.alpha not in (0, 5) or self.model not in ("graph", "mlp"):
            raise ValueError("Invalid frozen R04 model or target option")

    @property
    def schema(self):
        if self.certified_features:
            return "obs_rl2_v1_triangle" if self.triangles else "obs_rl2_v1"
        return "obs_v1_triangle_only" if self.triangles else OBSERVATION_SCHEMA

    @property
    def edge_width(self):
        return 5 if self.certified_features else 4

    @property
    def global_width(self):
        return 13 if self.certified_features else 4

    def resolved(self):
        return {**asdict(self), "schema": self.schema, "n": 5, "width": 32, "layers": 2}


class PilotGraph(nn.Module):
    def __init__(self, spec, hidden=32):
        super().__init__()
        self.register_buffer("edge_index", torch.tensor(EDGES).T.contiguous(), persistent=False)
        self.node_encoder = nn.Sequential(nn.Linear(1, hidden), nn.ReLU())
        self.edge_encoder = nn.Sequential(nn.Linear(spec.edge_width, hidden), nn.ReLU())
        self.layers = nn.ModuleList([MessageLayer(hidden), MessageLayer(hidden)])
        self.context = nn.Sequential(nn.Linear(hidden + spec.global_width, hidden), nn.ReLU())
        self.scorer = nn.Sequential(nn.Linear(4 * hidden, 128), nn.ReLU(), nn.Linear(128, 1))
        self.triangle_encoder = nn.Sequential(nn.Linear(6, hidden), nn.ReLU()) if spec.triangles else None
        if spec.triangles:
            incidence = torch.tensor([[edge in triple for triple in TRIPLE_EDGES] for edge in EDGES], dtype=torch.float32)
            self.register_buffer("incidence", incidence / incidence.sum(dim=1, keepdim=True), persistent=False)

    def forward(self, node, edge, global_features, triangles=None):
        nodes, edges = self.node_encoder(node), self.edge_encoder(edge)
        if self.triangle_encoder is not None:
            edges = edges + self.incidence @ self.triangle_encoder(triangles)
        for layer in self.layers:
            nodes = layer(nodes, edges, self.edge_index)
        graph = self.context(torch.cat((nodes.mean(dim=1), global_features), dim=-1))
        left, right = (nodes[:, i] for i in self.edge_index)
        joined = torch.cat((left + right, (left - right).abs(), edges, graph[:, None].expand_as(edges)), dim=-1)
        return self.scorer(joined).squeeze(-1)


class PilotMLP(nn.Module):
    def __init__(self, spec, hidden=32):
        super().__init__()
        width = 5 + len(EDGES) * spec.edge_width + spec.global_width + (60 if spec.triangles else 0)
        self.scorer = nn.Sequential(nn.Linear(width, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, 2 * hidden),
                                    nn.ReLU(), nn.Linear(2 * hidden, len(EDGES)))

    def forward(self, node, edge, global_features, triangles=None):
        inputs = [node.flatten(1), edge.flatten(1), global_features]
        if triangles is not None:
            inputs.append(triangles.flatten(1))
        return self.scorer(torch.cat(inputs, dim=-1))


def network_for(spec):
    if spec.model == "mlp":
        return PilotMLP(spec)
    if not spec.certified_features and not spec.triangles:
        return QNetwork(5, 32)
    return PilotGraph(spec)


def network_inputs(tensors, prefix, spec):
    node = tensors[f"{prefix}_node"]
    edge = tensors[f"{prefix}_edge"][..., :spec.edge_width]
    global_features = tensors[f"{prefix}_global"][..., :spec.global_width]
    inputs = (node, edge, global_features)
    return inputs + (tensors[f"{prefix}_triangle"],) if spec.triangles else inputs


@torch.inference_mode()
def public_scores(network, states, spec):
    batch = {f"cur_{field}": torch.from_numpy(np.stack([getattr(state, attribute) for state in states]))
             for field, attribute in (("node", "node"), ("edge", "edge"), ("global", "global_features"),
                                      ("triangle", "triangle"))}
    mask = torch.from_numpy(np.stack([state.action_mask for state in states]))
    return network(*network_inputs(batch, "cur", spec)).masked_fill(~mask, -torch.inf)


def trajectory_return(gaps, *, steps, terminal, alpha):
    if not 1 <= steps <= 3 or len(gaps) != steps + 1 or any(gap < 0 for gap in gaps):
        raise ValueError("Invalid sequence of publicly assessed costs")
    potentials = [-alpha * F(gap) for gap in gaps]
    if terminal:
        potentials[-1] = F(0)
    per_step = [-1 + second - first for first, second in zip(potentials[:-1], potentials[1:], strict=True)]
    result = sum(per_step, F(0))
    if result != -steps + potentials[-1] - potentials[0]:
        raise ArithmeticError("Potential shaping failed telescoping")
    return result


@torch.no_grad()
def pilot_targets(online, target, successor, mask, returns, active):
    if active.numel() == 0:
        return returns
    inputs = tuple(value.index_select(0, active) for value in successor)
    selected_mask = mask.index_select(0, active)
    moves = online(*inputs).masked_fill(~selected_mask, -torch.inf).argmax(dim=1)
    continuation = target(*inputs).gather(1, moves[:, None]).flatten()
    return returns.index_add(0, active, continuation)


class PilotLearner(Learner):
    def __init__(self, spec, device):
        super().__init__(None, device, model=network_for(spec))
        self.spec = spec

    def update(self, batch):
        values = self.online(*network_inputs(batch, "cur", self.spec))
        picked = values.gather(1, batch["actions"][:, None]).flatten()
        targets = pilot_targets(self.online, self.target, network_inputs(batch, "next", self.spec),
                                batch["next_mask"], batch["returns"], batch["active"])
        loss = nn.functional.smooth_l1_loss(picked, targets)
        return self.optimize(loss)
