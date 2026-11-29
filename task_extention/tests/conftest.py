"""Keep pytest temporary output under the extension regardless of cwd."""

from pathlib import Path
from uuid import uuid4


def pytest_configure(config):
    if config.option.basetemp is None:
        artifacts = Path(__file__).resolve().parents[1] / "artifacts/test_tmp"
        artifacts.mkdir(parents=True, exist_ok=True)
        config.option.basetemp = str(artifacts / f"pytest-{uuid4().hex}")
