"""Learn query policies on training moments and score them on independent tasks."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

E = 10
FULL = (1 << E) - 1
BITS = 1 << np.arange(E)
MASKS = np.arange(FULL+1)
OBS = (MASKS[:, None] & BITS) != 0
DEPTH = OBS.sum(1)
CHILD = MASKS[:, None] | BITS
SEEDS = (11, 22, 33, 44, 55)
CHECKPOINTS = (250, 500, 1000, 1750, 2500)


class Bank:
    def __init__(self, payload, split):
        from fractions import Fraction
        self.rows = [r for r in payload["tasks"] if r["split"] == split]
        if not self.rows or any(r["unresolved"] for r in self.rows):
            raise ValueError(f"Missing exact public labels in {split}")
        p = np.asarray([float(Fraction(x)) for x in payload["p"]])
        edges = np.asarray(payload["edges"])
        q = np.asarray([r["q"] for r in self.rows]) / payload["denominator"]
        d = 1 - p[edges].sum(1) + q
        self.overlaps = (d / (1-p[edges]).min(1)).clip(0, 1).astype(np.float32)
        self.stop = np.zeros((len(self.rows), FULL+1), dtype=bool)
        for i, r in enumerate(self.rows):
            self.stop[i,r["passing"]] = True
        if not self.stop[:, FULL].all() or self.stop[:, 0].any():
            raise ValueError("Unexpected full or initial stopping condition")
        if any(np.any(self.stop & ~self.stop[:,CHILD[:,e]]) for e in range(E)):
            raise ValueError("non-monotone public labels")

    def features(self, tasks, masks):
        visible = OBS[masks]
        return np.column_stack((visible, self.overlaps[tasks]*visible,
                                DEPTH[masks]/E)).astype(np.float32)


def fixed_optimum(stop):
    """Every prefix contributes its number of surviving tasks; optimize over the subset lattice."""
    alive = (~stop).sum(0)
    cost, action = np.zeros(FULL+1, dtype=np.int64), np.zeros(FULL, dtype=int)
    for mask in range(FULL-1, -1, -1):
        legal = np.flatnonzero(~OBS[mask])
        edge = legal[np.argmin(cost[CHILD[mask,legal]])]
        cost[mask] = alive[mask] + cost[CHILD[mask,edge]]
        action[mask] = edge
    mask, order = 0, []
    while mask != FULL:
        e = int(action[mask])
        order.append(e)
        mask |= 1 << e
    return order, int(cost[0])


def score_order(stop, order):
    mask, cost = 0, 0
    for e in order:
        if stop[mask]:
            return cost
        if mask & (1 << e):
            raise ValueError("repeated edge")
        mask |= 1 << e
        cost += 1
    if not stop[mask]:
        raise ValueError("incomplete trajectory")
    return cost


def rollout(bank, choose):
    masks = np.zeros(len(bank.rows), dtype=int)
    for _ in range(E):
        tasks = np.flatnonzero(~bank.stop[np.arange(len(masks)),masks])
        if not len(tasks):
            break
        feat = bank.features(tasks, masks[tasks])
        actions = choose(feat, masks[tasks])
        if np.any(OBS[masks[tasks],actions]):
            raise ValueError("query policy repeated a revealed edge")
        masks[tasks] |= BITS[actions]
    if not bank.stop[np.arange(len(masks)),masks].all():
        raise AssertionError("uncertified stop")
    return DEPTH[masks]


def numpy_actor(weights):
    def act(features, masks):
        x = features
        for i in range(3):
            x = np.einsum("bi,oi->bo",x,weights[2*i],optimize=False) + weights[2*i+1]
            if i < 2:
                x = np.maximum(x, 0)
        return np.where(OBS[masks], -np.inf, x).argmax(1)
    return act


def train_dqn(train, valid, seed):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    online = nn.Sequential(nn.Linear(21, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, E))
    target = copy.deepcopy(online)
    optim = torch.optim.Adam(online.parameters(), lr=.001)
    # Offline replay includes every reachable nonterminal public mask of each training task.
    states_t, states_m = np.where(~train.stop)
    ft = np.tile(MASKS, len(train.rows))
    all_features = torch.from_numpy(train.features(np.repeat(np.arange(len(train.rows)), FULL+1), ft))
    legal_mask = torch.from_numpy(OBS)
    # Stratify intervals of depth to avoid the binomial concentration around five queries.
    groups = [np.flatnonzero(DEPTH[states_m] == d) for d in range(E)]
    best_cost = np.inf
    best_weights, best_step, history = None, None, {}
    for step in range(1, max(CHECKPOINTS)+1):
        ix = np.concatenate([rng.choice(group, 16) for group in groups])
        tasks, masks = states_t[ix], states_m[ix]
        actions = np.where(OBS[masks], -1, rng.random((len(ix),E))).argmax(1)
        child = masks | BITS[actions]
        done = train.stop[tasks,child]
        next_ft = all_features[tasks*(FULL+1)+child]
        with torch.no_grad():
            chosen = online(next_ft).masked_fill(legal_mask[child], -1e8).argmax(1, keepdim=True)
            bootstrap = target(next_ft).gather(1, chosen).squeeze(1)
            # At certification receive savings relative to buying all ten edges.
            # Undiscounted return from the initial state is exactly 10 - query count.
            y = torch.where(torch.from_numpy(done), torch.from_numpy((E-DEPTH[child]).astype(np.float32)), bootstrap)
        prediction = online(all_features[tasks*(FULL+1)+masks]).gather(1, torch.from_numpy(actions[:,None])).squeeze(1)
        loss = torch.nn.functional.smooth_l1_loss(prediction, y)
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online.parameters(), 5)
        optim.step()
        if step % 100 == 0:
            target.load_state_dict(online.state_dict())
        if step in CHECKPOINTS:
            weights = [p.detach().cpu().numpy().copy() for p in online.parameters()]
            total = int(rollout(valid, numpy_actor(weights)).sum())
            history[step] = total / len(valid.rows)
            if total < best_cost:
                best_cost, best_step, best_weights = total, step, weights
    return best_weights, best_step, history


def hindsight_lengths(stop):
    """Earliest possible stopping depth if the task were known in advance."""
    depth = np.where(stop, DEPTH, E).astype(np.int16)
    for m in range(FULL-1, -1, -1):
        legal = np.flatnonzero(~OBS[m])
        depth[:,m] = np.minimum(depth[:,m], depth[:,CHILD[m,legal]].min(axis=1))
    return depth


def neighbor_actor(train, temperature, order):
    end_depth = hindsight_lengths(train.stop)
    tie = np.argsort(order)
    def choose(features, masks):
        answers = []
        for f, m in zip(features, masks):
            seen = OBS[m]
            # Only observed pairwise error overlaps enter the similarity kernel.
            distances = np.square(train.overlaps[:,seen] - f[E:2*E][seen]).sum(1)
            posterior = np.exp(-(distances-distances.min())/(2*temperature**2)).astype(float)
            posterior /= posterior.sum()
            choices = np.flatnonzero(~seen)
            costs = np.einsum("i,ij->j",posterior,end_depth[:,CHILD[m,choices]],optimize=False)
            # Prefer the training-optimal fixed order on exact numerical ties.
            best = choices[np.isclose(costs, costs.min(), atol=1e-10, rtol=0)]
            answers.append(best[np.argmin(tie[best])])
        return np.array(answers)
    return choose


def fit(args, data):
    train, valid = Bank(data,"train"), Bank(data,"validation")
    order, _ = fixed_optimum(train.stop)
    meta = {"seeds":SEEDS, "train_order":order, "dqn_steps":{}, "dqn_validation":{}}
    arrays = {}
    for seed in SEEDS:
        weights, step, history = train_dqn(train, valid, seed)
        meta["dqn_steps"][seed] = step
        meta["dqn_validation"][seed] = history
        arrays.update({f"s{seed}_{i}": x for i,x in enumerate(weights)})
        print("Double DQN", seed, step, history[step], flush=True)
    temps = (.06, .12, .24, .5)
    val = [float(rollout(valid,neighbor_actor(train,t,order)).mean()) for t in temps]
    meta["neighbor_temperature"] = temps[int(np.argmin(val))]
    meta["neighbor_validation"] = dict(zip(temps,val))
    selected_means = [history[meta["dqn_steps"][seed]] for seed,history in meta["dqn_validation"].items()]
    meta["validation_selected_method"] = "Double DQN" if np.mean(selected_means) <= min(val) else "Neighbor"
    np.savez_compressed(args.out / "checkpoints.npz", **arrays)
    (args.out / "training.json").write_text(json.dumps(meta,indent=2),encoding="utf8")


def evaluate(args, data):
    train, test = Bank(data,"train"), Bank(data,"test")
    meta = json.loads((args.out/"training.json").read_text())
    ckpt = np.load(args.out/"checkpoints.npz",allow_pickle=False)
    paths = json.loads(args.structured.read_text())
    oracle_order, oracle_cost = fixed_optimum(test.stop)
    def fixed(order):
        return np.array([score_order(stop,order) for stop in test.stop])
    costs = {"Fixed (train)":fixed(meta["train_order"]), "Fixed (test oracle)":fixed(oracle_order)}
    if costs["Fixed (test oracle)"].sum() != oracle_cost:
        raise AssertionError("subset DP did not reproduce its optimum")
    dqn = [rollout(test,numpy_actor([ckpt[f"s{s}_{i}"] for i in range(6)])) for s in SEEDS]
    repeats = {"Double DQN": np.stack(dqn)}
    costs["Double DQN"] = repeats["Double DQN"].mean(0)
    costs["Neighbor"] = rollout(test,neighbor_actor(train,meta["neighbor_temperature"],meta["train_order"]))
    for name in ("Triangle","StrongThree","VWQ"):
        repeat = []
        for stop,row in zip(test.stop,test.rows):
            repeat.append([score_order(stop,o) for o in paths[row["task_id"]][name]])
        repeats[name] = np.array(repeat).T
        costs[name] = repeats[name].mean(0)
    costs["Random (exact mean)"] = sum((~test.stop[:,DEPTH==d]).mean(1) for d in range(E))
    costs["Instance oracle"] = hindsight_lengths(test.stop)[:,0]
    families = np.array([r["family"] for r in test.rows])
    groups = [np.flatnonzero(families == f) for f in sorted(set(families))]
    rng = np.random.default_rng(51129)
    draws = np.column_stack([rng.choice(g,(10000,len(g))) for g in groups])
    method_summary = {}
    for method,arr in costs.items():
        maximum = int(repeats[method].max()) if method in repeats else (
            None if method.startswith("Random") else int(arr.max()))
        method_summary[method] = dict(mean=float(arr.mean()), maximum=maximum,
                by_family={str(families[g[0]]):float(arr[g].mean()) for g in groups})
    differences = {}
    for learned in ("Double DQN","Neighbor"):
        for other in ("Fixed (train)","Fixed (test oracle)","StrongThree","Triangle","VWQ"):
            diff = costs[other] - costs[learned]
            entry = dict(saving=float(diff.mean()), win_tie_loss=[
                int(np.sum(diff>1e-9)),int(np.sum(np.abs(diff)<=1e-9)),int(np.sum(diff< -1e-9))])
            # A test-tuned order is a descriptive oracle. Avoid treating it as a frozen baseline for inference.
            if other != "Fixed (test oracle)":
                entry["paired_ci95"] = np.quantile(diff[draws].mean(1),[.025,.975]).tolist()
            differences[learned+" vs "+other] = entry
    result = dict(n_test=len(test.rows),unavoidable_ten=int(np.sum(costs["Instance oracle"]==E)),
                  hindsight_fixed_order=oracle_order,validation_selected=meta["validation_selected_method"],
                  methods=method_summary,comparisons=differences,
                  dqn_seed_means=[float(x.mean()) for x in dqn],
                  by_task=[dict(id=r["task_id"],family=r["family"],index=r["index"],
                     costs={k:float(v[i]) for k,v in costs.items()},
                     by_seed={k:v[:,i].tolist() for k,v in repeats.items()}) for i,r in enumerate(test.rows)])
    (args.out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k!="by_task"},indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","test"))
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--structured",type=Path)
    p.add_argument("--hold-family",choices=("F1","F2","F3","F4"),
                   help="exclude this generator from both training and validation; test only on this generator")
    args=p.parse_args()
    data=json.loads(args.data.read_text())
    if args.hold_family:
        data["tasks"]=[r for r in data["tasks"] if (r["family"]==args.hold_family)==(r["split"]=="test")]
    args.out.mkdir(parents=True,exist_ok=True)
    keys=[tuple(r["q"]) for r in data["tasks"]]
    if len(set(keys)) != len(keys):
        raise ValueError("repeated dependence instance")
    if args.stage=="train":
        fit(args,data)
    else:
        evaluate(args,data)
