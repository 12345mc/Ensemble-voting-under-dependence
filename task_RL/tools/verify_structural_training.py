"""Independently re-run inference and audit the R07/R08 budgets and finite priors."""

import argparse
from fractions import Fraction as F
from pathlib import Path

import torch

from audit_inputs import save
from train_structural import (
    CONFIG, EVIDENCE, INITIALIZATION, VARIANTS, evaluate, grouped_trials, policy_path,
    read_weights, validation_names,
)
from rl_stage2.adapters.legacy import digest, local_path, read_json
from rl_structural.pairbench import fixture
from rl_structural.network import StructuralGraph


def verify_trial(model, variant, seed):
    config, _, limits, directory = grouped_trials(variant, seed, False)
    report = read_json(local_path(f"{directory}/summary.json"))
    scope = report["scope"]
    init = INITIALIZATION.get(variant)
    source = digest(policy_path(init, seed)) if init else None
    assert report["complete"] and scope["variant"] == variant and scope["seed"] == seed
    assert scope["source_sha256"] == source and scope["config_sha256"] == digest(local_path(CONFIG))
    assert scope["raw_cost"] and scope["queries_and_updates"] == limits
    assert scope["fixtures"] == {name: fixture(name).manifest_sha256 for name in validation_names(variant)}
    assert [r["budget"] for r in report["checkpoints"]] == limits
    names = [name for group in VARIANTS[variant].values() for name in group]
    for row, limit in zip(report["checkpoints"], limits, strict=True):
        cost = row["queries"]
        slack = 20 if 7 in VARIANTS[variant] else 9
        assert limit <= cost <= limit + slack and row["updates"] == limit
        assert sum(row["size_queries"].values()) == cost
        assert sum(row["size_updates"].values()) == limit
        if set(VARIANTS[variant]) == {5, 7}:
            assert row["size_updates"] == {"5": limit // 2, "7": limit // 2}
            assert abs(row["size_queries"]["5"] - row["size_queries"]["7"]) <= config["rollout_episodes"] * 21
        assert sum(row["fixture_counts"][f"{name}.queries"] for name in names) == cost
        assert sum(row["fixture_counts"][f"{name}.episodes"] for name in names) == sum(row["coverage"].values())
        for name in names:
            assert row["size_queries"][str(fixture(name).n)] == sum(
                row["fixture_counts"][f"{other}.queries"] for other in names
                if fixture(name).n == fixture(other).n)
        path = local_path(row["model"])
        assert path.parent == local_path(directory) and digest(path) == row["model_sha256"]
        bundle = torch.load(path, weights_only=True, map_location="cpu")
        assert bundle["scope"] == scope and bundle["updates"] == limit
        model.load_state_dict(bundle["weights"])
        actual = {name: evaluate(model, name) for name in validation_names(variant)}
        for name, run_result in row["validation"].items():
            if run_result.get("actor") == "cpu-float32-single-episode":
                assert actual[name] == run_result, (variant, seed, limit, name)
        row["validation"] = actual
    final = report["checkpoints"][-1]
    covered = {f"{name}:{task.task_id}" for name in names for task in fixture(name).bank.tasks}
    assert set(final["coverage"]) == covered
    return report


def r07(model, config):
    variants = ("pretrain", "direct", "transfer")
    trials = {variant: [verify_trial(model, variant, seed) for seed in config["seeds"]]
              for variant in variants}
    zero = []
    for seed in config["seeds"]:
        path = policy_path("pretrain", seed)
        model.load_state_dict(read_weights(path))
        zero.append({"seed": seed, "updates": 0, "queries": 0, "model": Path(path).name,
                     "source_sha256": digest(path), "evaluation": evaluate(model, "b3_hidden_7")})
    reference = fixture("b3_hidden_7").reference["values"]
    result = {"trials": trials, "zero_shot": zero, "reference": reference}
    save(f"{EVIDENCE}/RG07/training.json", result)


def r08(model, config):
    trials = {variant: [verify_trial(model, variant, seed)
                        for seed in config["seeds" if variant == "mixed" else "pilot_seeds"]]
              for variant in ("mixed", "biased", "structural")}
    comparators = []
    for seed in config["seeds"]:
        path = policy_path("pretrain", seed)
        model.load_state_dict(read_weights(path))
        comparators.append({"seed": seed, "source_sha256": digest(path),
                            "evaluation": evaluate(model, "b3_hidden_5")})
    prior_baselines = []
    for seed in config["pilot_seeds"]:
        path = policy_path("mixed", seed)
        model.load_state_dict(read_weights(path))
        bank_names = ("b3_biased_5", "b3_biased_7", "b3_shift_5", "b3_shift_7")
        prior_baselines.append({"seed": seed, "source_sha256": digest(path),
                                "validation": {name: evaluate(model, name) for name in bank_names}})
    support = {}
    for n in (5, 7):
        biased, shifted = [fixture(f"b3_{name}_{n}") for name in ("biased", "shift")]
        laws = [{t.law: p for t, p in zip(fx.bank.tasks, fx.bank.probabilities, strict=True)}
                for fx in (biased, shifted)]
        assert laws[0].keys() == laws[1].keys() and laws[0] != laws[1]
        support[n] = len(laws[0])
    save(f"{EVIDENCE}/RG08/training.json", {"trials": trials, "n5_initialization": comparators,
                                           "prior_initialization": prior_baselines,
                                           "same_support_under_prior_shift": support})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("r07", "r08"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = read_json(local_path(CONFIG))
    model = StructuralGraph().eval()
    (r07 if args.stage == "r07" else r08)(model, config)
    print(f"{args.stage.upper()} complete budgets and per-position replay verified")


if __name__ == "__main__":
    main()
