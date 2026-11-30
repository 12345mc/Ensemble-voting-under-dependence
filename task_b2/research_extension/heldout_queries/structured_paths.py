"""Record the public-action trajectories of the exRL structured policies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

from label_tasks import EDGES, P, PublicOracle, configure, sample

SEEDS = (11, 22, 33, 44, 55)


def paths(args):
    root, record = args
    configure(root)
    from rl_query.core import InformationState
    from rl_query.policies.baselines import StrongThree, Triangle, VWQ
    q = tuple(F(v, 120) for v in record["q"])
    oracle = PublicOracle()
    paths_by_method = {}
    for policy_cls in (StrongThree, Triangle, VWQ):
        orders = []
        for seed in (SEEDS[:1] if policy_cls is StrongThree else SEEDS):
            policy = policy_cls()
            state = InformationState(P)
            order = []
            for depth in range(10):
                legal = tuple(e not in order for e in range(10))
                public = SimpleNamespace(state=state, observation=SimpleNamespace(action_mask=legal),
                                         robust_lower=oracle.value(state) if policy_cls is Triangle else None)
                if depth == 0:
                    policy.reset(public, seed=seed + 1009*record["index"])
                action = policy.act(public)
                if not legal[action]:
                    raise ArithmeticError("illegal repeat")
                order.append(action)
                state = state.reveal(EDGES[action], q[action])
            orders.append(order)
        paths_by_method[policy_cls.__name__] = orders
    return record["task_id"], paths_by_method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exrl-root", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    bank = [r for r in sample(args.exrl_root) if r["split"] != "train"]
    answers = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for tid, trajectory in pool.map(paths, [(args.exrl_root, r) for r in bank]):
            answers[tid] = trajectory
            if len(answers) % 16 == 0:
                print(len(answers), "/", len(bank), flush=True)
    args.out.write_text(json.dumps(answers, separators=(",", ":")), encoding="utf8")


if __name__ == "__main__":
    main()
