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
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
