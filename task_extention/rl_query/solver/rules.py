"""Complete and deterministic catalogue of tie-free voting rules."""

from functools import lru_cache

from ..legacy import LegacyBackend


@lru_cache(maxsize=2)
def rules_for(n):
    return LegacyBackend().enumerate_rules(n)


@lru_cache(maxsize=2)
def rule_index(n):
    return {rule.rule_id: rule for rule in rules_for(n)}


def singleton(n, model):
    payoff_id = sum(1 << code for code in range(1 << n) if code & (1 << (n - 1 - model)))
    return rule_index(n)[payoff_id]
