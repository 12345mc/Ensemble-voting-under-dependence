"""Train tabular Q-learning and evaluate its frozen policy on all three paper inputs.

Pair coordinates are 12, 13, 23. Answers use integer units of 1/20.
Run this file directly. The learner observes only the answers to selected pairs.
"""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import permutations
from random import Random

from verify_three_model_queries import EXAMPLE_MARGINAL_ERRORS, EXAMPLE_PAIR_ERRORS


EMPTY = (None, None, None)
EDGE_NAMES = ("12", "13", "23")
SINGLE = (1, 0, 0)
MAJORITY = (Fraction(1, 3),) * 3


def unit_cost(history, edge):
    return 1


def pair_cost(history, edge):
    return (1, 2, 4)[edge]


def reuse_cost(history, edge):
    # Observing 13 first avoids a three-unit surcharge on 12.
    return 4 if edge == 0 and history[1] is None else 1


@cache
def certified_weights(history):
    """Universal zero-tolerance certificate; no access to the three-row prior."""
    observed = tuple(value for value in history if value is not None)
    best_error = min(EXAMPLE_MARGINAL_ERRORS)
    if len(observed) == 3:
        return MAJORITY if sum(observed) < best_error else SINGLE
    min_pair_sum_bound = max(sum(observed), sum(EXAMPLE_MARGINAL_ERRORS) - 20)
    return SINGLE if min_pair_sum_bound >= best_error else None


@cache
def available(history):
    return tuple(e for e, value in enumerate(history) if value is None)


def reveal(history, edge, reply):
    return history[:edge] + (reply,) + history[edge + 1:]


def exact_mean(cost):
    """Backward induction under the uniform prior, using the universal stop rule."""
    @cache
    def remaining(history):
        if certified_weights(history) is not None:
            return Fraction(0)
        compatible = [row for row in EXAMPLE_PAIR_ERRORS
                      if all(y is None or y == answer for y, answer in zip(history, row))]
        values = []
        for edge in available(history):
            future = sum(remaining(reveal(history, edge, row[edge])) for row in compatible)
            values.append(cost(history, edge) + future / len(compatible))
        return min(values)

    return remaining(EMPTY)


def evaluate(choose, cost):
    """Exact mean and maximum on the advertised support, with exploration disabled."""
    totals = []
    for row in EXAMPLE_PAIR_ERRORS:
        history = EMPTY
        total = 0
        while certified_weights(history) is None:
            edge = choose(history)
            assert edge in available(history)
            total += cost(history, edge)
            history = reveal(history, edge, row[edge])
        expected = MAJORITY if sum(row) < min(EXAMPLE_MARGINAL_ERRORS) else SINGLE
        assert certified_weights(history) == expected
        totals.append(total)
    return Fraction(sum(totals), len(totals)), max(totals)


def best_fixed(cost):
    scores = []
    for order in permutations(range(3)):
        def next_edge(history):
            return next(e for e in order if history[e] is None)
        scores.append(evaluate(next_edge, cost))
    return min(scores)


def train(cost, seed, episodes):
    # Separate streams keep the sampled input sequence identical across cost schedules.
    sampler, explorer = Random(seed), Random(1000 + seed)
    action_values = {}
    visits = Counter()

    def greedy(history):
        return max(available(history), key=lambda e: action_values.get((history, e), 0.0))

    for _ in range(episodes):
        row = sampler.choice(EXAMPLE_PAIR_ERRORS)
        history = EMPTY
        while certified_weights(history) is None:
            edge = explorer.choice(available(history)) if explorer.random() < 0.25 else greedy(history)
            following = reveal(history, edge, row[edge])
            target = -cost(history, edge)
            if certified_weights(following) is None:
                target += action_values.get((following, greedy(following)), 0.0)
            key = (history, edge)
            visits[key] += 1
            old = action_values.get(key, 0.0)
            action_values[key] = old + visits[key] ** -0.6 * (target - old)
            history = following
    return greedy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=6000)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.episodes < 1 or args.seeds < 1:
        parser.error("episodes and seeds must be positive")
    print(f"Q-learning: {args.episodes} episodes per seed, seeds 0 through {args.seeds - 1}.")
    for label, cost in (("unit", unit_cost), ("pair-specific", pair_cost), ("reuse", reuse_cost)):
        optimum = exact_mean(cost)
        fixed_mean, fixed_max = best_fixed(cost)
        means, maxima = [], []
        first_edges = Counter()
        for seed in range(args.seeds):
            policy = train(cost, seed, args.episodes)
            mean, maximum = evaluate(policy, cost)
            assert mean >= optimum
            means.append(mean)
            maxima.append(maximum)
            first_edges[EDGE_NAMES[policy(EMPTY)]] += 1
        print(f"{label}: fixed mean {fixed_mean}, fixed maximum {fixed_max}, DP mean {optimum}, "
              f"learned mean {sum(means) / args.seeds}, learned maximum {max(maxima)}, "
              f"optimal seeds {means.count(optimum)}/{args.seeds}, first pair {dict(first_edges)}")


if __name__ == "__main__":
    main()
