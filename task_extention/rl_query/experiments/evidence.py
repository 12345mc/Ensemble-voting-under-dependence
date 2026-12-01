"""Portable, content-addressed certification evidence for benchmark runs."""

from dataclasses import asdict
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import re

from ..core import InformationState
from ..solver.certification import CertificationResult, verify_certificate
from ..solver.certification.branch_bound import Leaf, Pending, Split, Witness
from ..solver.certification.hybrid import CertificateProof
from ..solver.moments import BoundResult
from ..solver.proofs import LinearProof
from ..solver.robust import RobustProof, RobustResult


def encode(value):
    def default(item):
        if isinstance(item, F):
            return str(item)
        if hasattr(item, "__dataclass_fields__"):
            return asdict(item)
        raise TypeError(f"Cannot encode {type(item)}")

    return json.dumps(value, default=default, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def _fractions(values):
    return tuple(map(F, values))


def _linear(data):
    primal = None if data["primal"] is None else _fractions(data["primal"])
    return LinearProof(primal, _fractions(data["dual"]))


def _robust(data):
    proof = data["proof"]
    rules = tuple((rule_id, _linear(item)) for rule_id, item in proof["rules"])
    value = None if data["exact_value"] is None else F(data["exact_value"])
    optimal = None if data["optimal_rule_ids"] is None else tuple(data["optimal_rule_ids"])
    return RobustResult(_fractions(data["weights"]), data["rule_id"], F(data["lower"]), F(data["upper"]),
                        value, optimal, RobustProof(proof["state_key"], proof["method"], rules), data["lp_calls"])


def _tree(data):
    if "state_code" in data:
        return Split(data["state_code"], _tree(data["zero"]), _tree(data["tight"]))
    if "problem" in data:
        return Leaf(data["problem"], _linear(data["proof"]))
    return Pending(data["reason"])


def _bounds(data):
    return BoundResult(F(data["lower"]), F(data["upper"]), _linear(data["lower_proof"]), _linear(data["upper_proof"]))


def _certification(data):
    embedded = data["proof"]
    evidence = embedded["witness"]
    witness = None if evidence is None else Witness(evidence["rule_id"], _fractions(evidence["law"]), _fractions(evidence["eta"]))
    hidden = None if embedded["hidden"] is None else tuple(map(tuple, embedded["hidden"]))
    proof = CertificateProof(
        tuple((tuple(edge), _bounds(bounds)) for edge, bounds in embedded["intervals"]),
        tuple(map(_robust, embedded["completions"])),
        tuple((rule, _tree(tree)) for rule, tree in embedded["tree_by_rule"]),
        witness, hidden,
    )
    return CertificationResult(data["status"], data["method"], F(data["u_lower"]) if data["u_lower"] is not None else None,
                               F(data["u_upper"]), F(data["threshold"]), proof, data["nodes"], data["lp_calls"])


def save_proof(directory, assessed, epsilon):
    if assessed is None:
        return None
    encoded = encode({"schema_version": 1, "state": assessed.state, "robust": assessed.robust,
                      "epsilon": epsilon, "certification": assessed.certification})
    reference = sha256(encoded).hexdigest()
    path = directory / f"{reference}.json"
    try:
        with path.open("xb") as handle:
            handle.write(encoded)
    except FileExistsError:
        if path.read_bytes() != encoded:
            raise ValueError(f"Conflicting proof digest {reference}")
    return reference


def replay_proof(directory: Path, reference: str, *, require_pass=False) -> bool:
    if not re.fullmatch(r"[a-f0-9]{64}", reference):
        return False
    path = directory / f"{reference}.json"
    if not path.is_file():
        return False
    encoded = path.read_bytes()
    if sha256(encoded).hexdigest() != reference:
        return False
    data = json.loads(encoded)
    if data["schema_version"] != 1:
        return False
    p = _fractions(data["state"]["p"])
    history = tuple((tuple(edge), F(q)) for edge, q in data["state"]["observed"])
    state = InformationState(p, history)
    result = _certification(data["certification"])
    return (not require_pass or result.status == "PASS") and verify_certificate(
        state, _robust(data["robust"]), F(data["epsilon"]), result,
    )
