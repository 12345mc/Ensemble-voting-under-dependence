"""Command-line entry point for the extension."""

import argparse
from pathlib import Path


EXTENSION = Path(__file__).resolve().parents[1]


def verify(args):
    import pytest

    tests = EXTENSION / "tests"
    if args.suite == "smoke":
        tests = tests / "test_installation.py"
    return pytest.main(["-p", "no:cacheprovider", str(tests)])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rl-query")
    commands = parser.add_subparsers(dest="command", required=True)
    verification = commands.add_parser("verify", help="Run the extension checks")
    verification.add_argument("--suite", choices=("smoke", "regression"), default="regression")
    verification.set_defaults(handler=verify)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
