"""Read the frozen PairBench catalog and fixtures without using its policy code."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

from rl_stage2.adapters.legacy import LEGACY, read_json

SOURCE = LEGACY / "source" / "rl_benchmark_suite"
sys.dont_write_bytecode = True
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
import pairbench

if not Path(pairbench.__file__).resolve().is_relative_to(SOURCE):
    raise RuntimeError("PairBench resolves outside the frozen source")

from pairbench.storage import load_bank


@dataclass(frozen=True)
class Fixture:
    name: str
    bank: object
    n: int
    profile: str
    epsilon: Fraction
    manifest_sha256: str
    reference: dict | None


@lru_cache(maxsize=None)
def fixture(name):
    catalog = read_json(SOURCE / "docs/CATALOG.json")
    entry = next(row for row in catalog if row["benchmark_id"] == name)
    path = SOURCE / entry["fixture_path"]
    bank = load_bank(path)
    manifest = read_json(path / "manifest.json")
    if (entry["query_cost"] != "1" or len(bank.tasks) != entry["fixture_count"]
            or any(task.n != entry["n"] for task in bank.tasks)):
        raise ValueError(f"Incompatible PairBench fixture: {name}")
    for filename in ("core.py", "proofs.py"):
        source = (SOURCE / "pairbench" / filename).read_bytes().replace(b"\r\n", b"\n")
        if sha256(source).hexdigest() != manifest["source_hashes"][filename]:
            raise ValueError(f"PairBench source differs from manifest: {filename}")
    return Fixture(name, bank, entry["n"], entry["certificate_profile"], Fraction(entry["epsilon"]),
                   manifest["manifest_sha256"], entry["reference"])
