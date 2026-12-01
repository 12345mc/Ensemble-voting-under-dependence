"""A5-C exact-state assessment storage with physically separated split namespaces."""

from collections import OrderedDict
from hashlib import sha256
import json
import sqlite3
import zlib

from rl_stage2.adapters.legacy import CERTIFICATION, EPSILON, PROTOCOL_ID, activate_legacy, local_path

activate_legacy()
from rl_query.core.observation import make_observation
from rl_query.env.planning import AssessedState
from rl_query.experiments.benchmark import source_snapshot
from rl_query.experiments.evidence import _certification, _robust, encode
from rl_query.solver.certification import verify_certificate
from rl_query.solver.rules import rules_for


class AssessmentCache:
    def __init__(self, split):
        if split not in ("train", "validation"):
            raise ValueError("Unsupported assessment namespace")
        self.split = split
        rules = sha256(encode([rule.rule_id for rule in rules_for(5)])).hexdigest()
        self.scope = sha256(encode({"schema_version": 1, "protocol_id": PROTOCOL_ID, "protocol": "A5-C",
                                    "n": 5, "mode": "conservative", "epsilon": EPSILON,
                                    "budget": CERTIFICATION, "rules_sha256": rules,
                                    "certifier_sha256": source_snapshot(), "solver": "highs-ds-single-thread"})).hexdigest()
        path = local_path(f"artifacts/cache/A5-C/{split}/{self.scope}.sqlite")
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

    def key(self, state):
        if len(state.p) != 5:
            raise ValueError("A5-C cache accepts the frozen five-model public state only")
        return sha256(f"{self.scope}:{state.key()}".encode("ascii")).hexdigest()

    def _decode(self, state, reference, payload):
        data = zlib.decompress(payload)
        if sha256(data).hexdigest() != reference:
            raise ValueError("Assessment cache proof hash mismatch")
        row = json.loads(data)
        if row["schema_version"] != 1 or row["epsilon"] != str(EPSILON):
            raise ValueError("Assessment cache schema or epsilon changed")
        if row["state"] != json.loads(encode(state)):
            raise ValueError("Cached proof belongs to a different public history")
        robust = _robust(row["robust"])
        certification = _certification(row["certification"])
        if certification.status == "PASS" and not verify_certificate(state, robust, EPSILON, certification):
            raise ArithmeticError("Cached stopping proof failed mathematical verification")
        observation = make_observation(state, robust.lower, EPSILON, certification.status == "PASS")
        self.references[state.key()] = reference
        return AssessedState(state, robust, certification, observation)

    def get(self, state):
        key = self.key(state)
        if key in self.memory:
            self.memory.move_to_end(key)
            return self.memory[key]
        row = self.database.execute("SELECT proof, data FROM assessment WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        assessed = self._decode(state, *row)
        self.remember(key, assessed)
        return assessed

    def remember(self, key, assessed):
        self.memory[key] = assessed
        self.memory.move_to_end(key)
        if len(self.memory) > 1024:
            self.memory.popitem(last=False)

    def put(self, assessed):
        state = assessed.state
        if assessed.certification.status == "PASS" and not verify_certificate(
            state, assessed.robust, EPSILON, assessed.certification
        ):
            raise ArithmeticError("New stopping proof failed mathematical verification")
        encoded = encode({"schema_version": 1, "state": state, "robust": assessed.robust,
                          "epsilon": EPSILON, "certification": assessed.certification})
        reference = sha256(encoded).hexdigest()
        key = self.key(state)
        changed = self.database.execute(
            "INSERT OR IGNORE INTO assessment (key, proof, data) VALUES (?, ?, ?)",
            (key, reference, zlib.compress(encoded, level=1)),
        ).rowcount
        if not changed:
            stored, payload = self.database.execute(
                "SELECT proof, data FROM assessment WHERE key = ?", (key,)
            ).fetchone()
            if stored != reference:
                other = self._decode(state, stored, payload)
                if (other.certification.status, other.certification.u_lower, other.certification.u_upper,
                        other.robust.lower, other.robust.rule_id) != (
                        assessed.certification.status, assessed.certification.u_lower, assessed.certification.u_upper,
                        assessed.robust.lower, assessed.robust.rule_id):
                    raise ArithmeticError("Concurrent assessment changed the public decision or features")
                reference = stored
        self.references[state.key()] = reference
        self.remember(key, assessed)
        return reference
