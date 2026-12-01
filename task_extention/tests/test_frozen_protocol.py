from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from rl_query.cli import main
from rl_query.configuration import read_config
from rl_query.learning import experiment
from rl_query.tasks import store


CONFIG = Path(__file__).resolve().parents[1] / "configs/general5_main.json"


def test_general5_cli_loads_only_frozen_training_and_validation(monkeypatch):
    plan = read_config(CONFIG)["training"]
    loaded = []
    settings = []

    def load(identity, *, benchmark_id, training=False, expected_split=None):
        loaded.append((identity, benchmark_id, training, expected_split))
        return SimpleNamespace(dataset_id=identity)

    def train(benchmark, training, validation, **kwargs):
        settings.append((benchmark.spec().benchmark_id, training.dataset_id, validation.dataset_id, kwargs))
        return {"status": "completed"}

    monkeypatch.setattr(store, "read_bank", load)
    monkeypatch.setattr(experiment, "train", train)
    assert main(["train", "--config", str(CONFIG), "--seed", "22", "--hidden", "32"]) == 0
    assert loaded == [(plan["train_bank"], "general5", True, None),
                      (plan["validation_bank"], "general5", False, "validation")]
    name, train_id, validation_id, setting = settings[0]
    assert (name, train_id, validation_id) == ("general5", plan["train_bank"], plan["validation_bank"])
    assert setting["mode"] == "conservative"
    assert setting["certification"] == {"node_budget": 16, "witness_budget": 4}
    assert setting["interactions"] == plan["interactions"] == 6000
    assert setting["options"].exploration_steps == 3000 and setting["options"].hidden == 32

    with pytest.raises(SystemExit):
        main(["train", "--config", str(CONFIG), "--train-dataset", "different",
              "--validation-dataset", plan["validation_bank"]])
    with pytest.raises(SystemExit):
        main(["train", "--config", str(CONFIG), "--interactions", "30000"])
    assert len(settings) == 1
