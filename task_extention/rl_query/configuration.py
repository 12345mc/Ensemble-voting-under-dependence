"""Read schema-checked V1 configurations from the project tree."""

import json
from pathlib import Path


EXTENSION = Path(__file__).resolve().parents[1]


def read_config(filename):
    path = Path(filename).resolve()
    if not path.is_relative_to(EXTENSION) or path.suffix != ".json":
        raise ValueError("Configuration must be a JSON file inside task_extention")
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    allowed = {"schema_version", "benchmark_id", "split", "seed", "mode", "dataset", "certification", "training"}
    if not isinstance(config, dict) or config.keys() - allowed or config.get("schema_version") != 1:
        raise ValueError("Unknown configuration fields or version")
    if not isinstance(config.get("benchmark_id"), str):
        raise ValueError("Configuration requires benchmark_id")
    if not isinstance(config.get("split", "development"), str):
        raise ValueError("Expected a split name")
    if type(config.get("seed", 20261129)) is not int or config.get("seed", 20261129) < 0:
        raise ValueError("Expected a nonnegative integer seed")
    if config.get("mode", "exact") not in {"exact", "conservative"}:
        raise ValueError("Unknown certification mode")
    for section in ("dataset", "certification", "training"):
        if not isinstance(config.get(section, {}), dict):
            raise ValueError(f"{section} expects a JSON object")
    return config
