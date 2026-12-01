"""Load frozen banks and old inference weights without writing in task_extention."""

from fractions import Fraction
from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
LEGACY = (REPO / "task_extention").resolve()
PROTOCOL_ID = "RL2-20261130"
BANKS = {
    "train": "f23d28323b52ee71a54a6b948a1862a3c1f4f05acd62b6cf587e2e952e0761dd",
    "validation": "a789d8ac2f7cd4998c9cf059c1b6120377e463c9da1def5fb07645b26e923167",
}
CERTIFICATION = {"node_budget": 16, "witness_budget": 4}
EPSILON = Fraction(1, 100)
OBSERVATION_SCHEMA = "public-node1-edge4-global4-msb-lexicographic-v1"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def local_path(path):
    candidate = (ROOT / path).resolve()
    if not candidate.is_relative_to(ROOT):
        raise ValueError(f"Path escapes task_RL: {path}")
    return candidate


def activate_legacy():
    sys.dont_write_bytecode = True
    if str(LEGACY) not in sys.path:
        sys.path.insert(0, str(LEGACY))
    import rl_query

    if not Path(rl_query.__file__).resolve().is_relative_to(LEGACY):
        raise RuntimeError("rl_query resolves outside the frozen source")


def load_bank(split):
    if split not in BANKS:
        raise ValueError(f"Split unavailable to the training adapter: {split}")
    activate_legacy()
    from rl_query.tasks.store import read_bank

    return read_bank(BANKS[split], root=local_path("artifacts/datasets"), benchmark_id="general5",
                     expected_split=split, training=split == "train")


def load_old_policy(path, expected_sha256, *, seed, device="cpu"):
    import torch

    activate_legacy()
    from rl_query.core import EdgeIndex
    from rl_query.learning.networks import QNetwork
    from rl_query.learning.trainer import DQNPolicy

    candidate = local_path(path)
    if not candidate.is_relative_to(local_path("artifacts/imports")) or digest(candidate) != expected_sha256:
        raise ValueError("Unexpected old inference checkpoint")
    state = torch.load(candidate, map_location="cpu", weights_only=True)
    meta = state["provenance"]
    options = meta["options"]
    if (state["kind"] != "inference" or meta["schema"] != 1 or meta["n"] != 5 or meta["seed"] != seed
            or meta["observation"] != OBSERVATION_SCHEMA or meta["edge_index"] != EdgeIndex(5).edges
            or meta["training_bank"] != BANKS["train"] or meta["validation_bank"] != BANKS["validation"]
            or meta["mode"] != "conservative" or meta["certificate_profile"] != "general"
            or meta["certification"] != CERTIFICATION or Fraction(meta["epsilon"]) != EPSILON
            or options["model"] != "graph" or options["hidden"] != 32 or options["lr"] != 0.0003):
        raise ValueError("Checkpoint is outside the frozen old Graph DQN protocol")
    network = QNetwork(5, options["hidden"])
    network.load_state_dict(state["online"], strict=True)
    network.to(device).eval()
    return DQNPolicy(network, device), meta
