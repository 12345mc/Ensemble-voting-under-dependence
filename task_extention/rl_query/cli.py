"""Command-line entry point for the extension."""

import argparse
import json
from pathlib import Path


EXTENSION = Path(__file__).resolve().parents[1]


def verify(args):
    import pytest

    tests = EXTENSION / "tests"
    if args.suite == "smoke":
        tests = tests / "test_installation.py"
    return pytest.main(["-p", "no:cacheprovider", str(tests)])


def list_benchmarks(_args):
    from .benchmarks.general import default_registry

    print("\n".join(default_registry().names()))
    return 0


def generate(args):
    from .benchmarks.general import default_registry
    from .configuration import read_config
    from .tasks.store import write_bank

    config = read_config(args.config)
    benchmark = default_registry().get(config["benchmark_id"])
    seed = config.get("seed", 20261129)
    options = config.get("dataset", {})
    bank = benchmark.build_bank(args.split or config.get("split", "development"), seed=seed, config=options)
    benchmark.validate(bank)
    print(json.dumps(write_bank(bank, benchmark_id=config["benchmark_id"], seed=seed, config=options), indent=2))
    return 0


def list_policies(_args):
    from .policies.baselines import policy_names

    print("\n".join(policy_names()))
    return 0


def external_sources(args):
    from dataclasses import asdict

    from .benchmarks.external.openml_binary import BENCHMARK, binary_data, options, source_records
    from .configuration import read_config

    config = read_config(args.config)
    if config["benchmark_id"] != BENCHMARK:
        raise ValueError("External source commands require the empirical benchmark configuration")
    options(config.get("dataset", {}))
    records = []
    for source, data in source_records(fetch=args.action == "fetch"):
        binary_data(source, data)
        records.append(asdict(source))
    print(json.dumps(records, indent=2))
    return 0


def benchmark_run(args):
    from .benchmarks.general import default_registry
    from .configuration import read_config
    from .experiments.benchmark import execute
    from .experiments.evidence import encode
    from .tasks.store import read_bank, write_bank

    config = read_config(args.config)
    benchmark_id = config["benchmark_id"]
    benchmark = default_registry().get(benchmark_id)
    seed = config.get("seed", 20261129)
    split = config.get("split", "development")
    if args.dataset:
        bank = read_bank(args.dataset, benchmark_id=benchmark_id)
        if bank.split != split:
            raise ValueError("Dataset split differs from benchmark configuration")
    else:
        options = config.get("dataset", {})
        bank = benchmark.build_bank(split, seed=seed, config=options)
        benchmark.validate(bank)
        write_bank(bank, benchmark_id=benchmark_id, seed=seed, config=options)
    result = execute(benchmark, bank, tuple(name.strip() for name in args.policies.split(",")),
                     seed=seed, mode=config.get("mode", "exact"), certification=config.get("certification", {}))
    print(encode(result.summary).decode("ascii").rstrip())
    return 0 if result.summary["all_certified"] else 1


def verify_benchmark_run(args):
    from .experiments.benchmark import verify_run

    print(f"{verify_run(args.run)} content-addressed run proofs replayed")
    return 0


def train_policy(args):
    from .benchmarks.general import default_registry
    from .configuration import read_config
    from .experiments.evidence import encode
    from .learning.experiment import train
    from .learning.trainer import TrainingOptions
    from .tasks.store import read_bank

    config = read_config(args.config)
    benchmark = default_registry().get(config["benchmark_id"])
    benchmark_id = benchmark.spec().benchmark_id
    if benchmark_id not in {"r3_table1", "hidden_triple5", "general5"}:
        raise ValueError("Benchmark is unavailable for training")
    if bool(args.train_dataset) != bool(args.validation_dataset):
        raise ValueError("Supply both training and validation dataset IDs")
    if args.train_dataset:
        training = read_bank(args.train_dataset, benchmark_id=benchmark_id, training=True)
        validation = read_bank(args.validation_dataset, benchmark_id=benchmark_id)
    else:
        if benchmark_id == "general5":
            raise ValueError("General-five training requires the frozen train and validation dataset IDs")
        training, validation = (
            benchmark.build_bank(split, seed=args.seed, config=config.get("dataset", {}))
            for split in ("train", "validation")
        )
    summary = train(benchmark, training, validation, seed=args.seed, interactions=args.interactions,
                    validation_every=args.validation_every, device=args.device, mode=config.get("mode", "exact"),
                    certification=config.get("certification"), options=TrainingOptions(model=args.model),
                    resume=args.resume)
    print(encode(summary).decode("ascii").rstrip())
    return 0 if summary["status"] == "completed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rl-query")
    commands = parser.add_subparsers(dest="command", required=True)
    verification = commands.add_parser("verify", help="Run the extension checks")
    verification.add_argument("--suite", choices=("smoke", "regression"), default="regression")
    verification.set_defaults(handler=verify)
    listing = commands.add_parser("list-benchmarks", help="List registered benchmark IDs")
    listing.set_defaults(handler=list_benchmarks)
    generation = commands.add_parser("generate", help="Generate or find an immutable task bank")
    generation.add_argument("--config", required=True)
    generation.add_argument("--split")
    generation.set_defaults(handler=generate)
    policies = commands.add_parser("list-policies", help="List available policy IDs")
    policies.set_defaults(handler=list_policies)
    benchmark = commands.add_parser("benchmark", help="Compare policies on one benchmark")
    benchmark.add_argument("--config", required=True)
    benchmark.add_argument("--policies", required=True)
    benchmark.add_argument("--dataset")
    benchmark.set_defaults(handler=benchmark_run)
    replay = commands.add_parser("verify-run", help="Replay the certificates from a saved benchmark run")
    replay.add_argument("--run", required=True)
    replay.set_defaults(handler=verify_benchmark_run)
    training = commands.add_parser("train", help="Train a masked Double DQN on authorized banks")
    training.add_argument("--config", required=True)
    training.add_argument("--train-dataset")
    training.add_argument("--validation-dataset")
    training.add_argument("--seed", type=int, default=11)
    training.add_argument("--interactions", type=int, default=30000)
    training.add_argument("--validation-every", type=int, default=2000)
    training.add_argument("--model", choices=("graph", "mlp"), default="graph")
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    training.add_argument("--resume", help="Resume from a trusted local training checkpoint")
    training.set_defaults(handler=train_policy)
    external = commands.add_parser("external", help="Acquire or verify frozen external dataset sources")
    actions = external.add_subparsers(dest="action", required=True)
    for action in ("fetch", "verify"):
        command = actions.add_parser(action)
        command.add_argument("--config", required=True)
        if action == "verify":
            command.add_argument("--offline", action="store_true",
                                 help="Verify the local cache without network access")
        command.set_defaults(handler=external_sources)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
