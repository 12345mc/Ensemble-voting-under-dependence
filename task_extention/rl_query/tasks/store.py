"""Content-addressed local manifests and an explicitly restricted training loader."""

from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

from .generators import GENERATOR_VERSION
from .model import TaskBank, TaskSpec, task_payload


EXTENSION = Path(__file__).resolve().parents[2]
DATASETS = EXTENSION / "artifacts/datasets"


def _encode(row):
    return json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")


def _directory(root, dataset_id):
    if type(dataset_id) is not str or re.fullmatch(r"[a-f0-9]{64}", dataset_id) is None:
        raise ValueError("Invalid dataset ID")
    root = Path(root).resolve()
    entry = root / dataset_id
    if entry.resolve() != entry:
        raise ValueError("Dataset path escaped through a link")
    return entry


def write_bank(bank, *, benchmark_id, seed, config=None, root=DATASETS):
    target = _directory(root, bank.dataset_id)
    if not target.is_relative_to(EXTENSION):
        raise ValueError("Dataset writes are restricted to the extension")
    rows = b"".join(_encode(task_payload(task, weight)) + b"\n"
                    for task, weight in zip(bank.tasks, bank.probabilities, strict=True))
    generator = Path(__file__).with_name("generators.py")
    manifest = {
        "schema_version": 1, "benchmark_id": benchmark_id, "dataset_id": bank.dataset_id,
        "generator": GENERATOR_VERSION if benchmark_id == "general5" else benchmark_id,
        "generator_sha256": sha256(generator.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "base_seed": seed, "split": bank.split, "size": len(bank.tasks),
        "profile_ids": sorted({task.profile_id for task in bank.tasks}),
        "family_counts": dict(sorted(Counter(task.family for task in bank.tasks).items())),
        "prior": "per-task exact probability stored in tasks.jsonl",
        "config": {} if config is None else config,
        "tasks_sha256": sha256(rows).hexdigest(),
    }
    encoded = _encode(manifest) + b"\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staging = Path(tmp) / "bank"
            staging.mkdir()
            (staging / "manifest.json").write_bytes(encoded)
            (staging / "tasks.jsonl").write_bytes(rows)
            try:
                staging.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    if (target / "manifest.json").read_bytes() != encoded or (target / "tasks.jsonl").read_bytes() != rows:
        raise ValueError("Frozen bank data or metadata conflicts with an existing dataset")
    return manifest


def read_bank(dataset_id, *, root=DATASETS, training=False, benchmark_id=None, expected_split=None):
    directory = _directory(root, dataset_id)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["schema_version"] != 1 or manifest["dataset_id"] != dataset_id:
        raise ValueError("Dataset manifest ID or schema is incompatible")
    if benchmark_id is not None and manifest["benchmark_id"] != benchmark_id:
        raise ValueError("Dataset belongs to a different benchmark")
    if training and manifest["split"] != "train":
        raise ValueError("Training can load only the train split")
    if expected_split is not None and manifest["split"] != expected_split:
        raise ValueError(f"Dataset must belong to the {expected_split!r} split")
    details = (directory / "tasks.jsonl").read_bytes()
    if sha256(details).hexdigest() != manifest["tasks_sha256"]:
        raise ValueError("Dataset content hash mismatch")
    tasks, probabilities = [], []
    for encoded in details.splitlines():
        row = json.loads(encoded)
        probabilities.append(F(row.pop("probability")))
        tasks.append(TaskSpec(**row))
    bank = TaskBank.create(manifest["split"], tasks, probabilities)
    if bank.dataset_id != dataset_id or manifest["size"] != len(tasks):
        raise ValueError("Reconstructed bank disagrees with the manifest")
    return bank
