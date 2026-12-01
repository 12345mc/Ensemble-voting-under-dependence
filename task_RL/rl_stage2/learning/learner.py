"""Vectorized masked Double DQN updates using the frozen V1 graph."""

from copy import deepcopy

import torch
from torch import nn

from rl_stage2.adapters.legacy import activate_legacy

activate_legacy()
from rl_query.learning.networks import QNetwork


@torch.no_grad()
def double_targets(online, target, successor, mask, rewards, terminal, active=None):
    if active is None:
        active = (~terminal).nonzero().flatten()
    if active.numel() == 0:
        return rewards
    inputs = tuple(value.index_select(0, active) for value in successor)
    selected_mask = mask.index_select(0, active)
    action = online(*inputs).masked_fill(~selected_mask, -torch.inf).argmax(dim=1)
    value = target(*inputs).gather(1, action[:, None]).flatten()
    return rewards.index_add(0, active, value)


class Learner:
    def __init__(self, weights, device, *, model=None, lr=0.0003, target_sync=500):
        self.online = (QNetwork(5, 32) if model is None else model).to(device)
        if weights is not None:
            self.online.load_state_dict(weights)
        self.target = deepcopy(self.online).eval()
        self.optimizer = torch.optim.AdamW(self.online.parameters(), lr=lr, weight_decay=1e-5)
        self.steps = 0
        self.target_sync = target_sync

    def update(self, batch, *, mark=None):
        if mark:
            mark("forward-start")
        values = self.online(batch["node"], batch["edge"], batch["global_features"])
        values = values.gather(1, batch["actions"][:, None]).flatten()
        if mark:
            mark("target-start")
        successor = batch["next_node"], batch["next_edge"], batch["next_global"]
        targets = double_targets(self.online, self.target, successor, batch["next_mask"], batch["rewards"],
                                 batch["terminal"], batch["active"])
        loss = nn.functional.smooth_l1_loss(values, targets)
        return self.optimize(loss, mark=mark)

    def optimize(self, loss, *, mark=None):
        if mark:
            mark("backward-start")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        if loss.is_cuda:
            torch._assert_async(torch.isfinite(norm) & torch.isfinite(loss), "Non-finite DQN update")
        elif not (torch.isfinite(norm) & torch.isfinite(loss)).item():
            raise ArithmeticError("Non-finite DQN update")
        if mark:
            mark("optimizer-start")
        self.optimizer.step()
        self.steps += 1
        if self.steps % self.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        if mark:
            mark("optimizer-end")
        return loss.detach()

    def state_dict(self):
        return {"online": self.online.state_dict(), "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict(), "steps": self.steps}

    def load_state_dict(self, data):
        self.online.load_state_dict(data["online"])
        self.target.load_state_dict(data["target"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.steps = data["steps"]
