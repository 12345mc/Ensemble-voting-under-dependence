"""Keep frozen evaluation state and proof databases apart from training and selection."""

from collections import OrderedDict
import sqlite3

from freeze_n5 import evaluation_root, identity
from rl_stage2.env.cache import AssessmentCache


def cache_path(freeze, split):
    if split not in freeze["splits"]:
        raise ValueError("Evaluation cache requires a split in the R05 freeze")
    return evaluation_root(freeze) / "proofs" / f"{split}.sqlite"


class EvaluationCache(AssessmentCache):
    def __init__(self, freeze, split, *, read_only=False):
        self.split = split
        self.scope = identity({"freeze": freeze["freeze_id"], "split": split, "proof_schema_version": 1})
        path = cache_path(freeze, split)
        if read_only:
            self.database = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.database = sqlite3.connect(path, timeout=60, isolation_level=None)
            self.database.execute("PRAGMA busy_timeout = 60000")
            self.database.execute("PRAGMA journal_mode = WAL")
            self.database.execute("PRAGMA synchronous = NORMAL")
            self.database.execute(
                "CREATE TABLE IF NOT EXISTS assessment (key TEXT PRIMARY KEY, proof TEXT NOT NULL, data BLOB NOT NULL)"
            )
        self.references = {}
        self.memory = OrderedDict()

    def read_expected(self, state, proof_ref):
        assessed = self.get(state)
        if assessed is None or self.references[state.key()] != proof_ref:
            raise ValueError("An evaluation proof belongs to a different state, split, or freeze")
        return assessed
