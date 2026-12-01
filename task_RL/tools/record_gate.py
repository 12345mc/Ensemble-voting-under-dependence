"""Record a stage verdict from completed, hashed checks."""

from datetime import datetime, timezone
import json
from pathlib import Path

from audit_inputs import save
from rl_stage2.adapters.legacy import PROTOCOL_ID, digest, local_path, read_json


def record(stage, *, scope, checks, inputs, outputs, blockers=(), next_action, research_outcome=None, subgates=None):
    if not checks:
        raise ValueError("A gate requires completed checks")
    number = int(stage.removeprefix("RG"))
    dependencies = [] if number == 0 else [f"RG{number - 1:02d}"]
    for dependency in dependencies:
        if read_json(local_path(f"docs/gates/{dependency}.json"))["status"] != "PASS":
            raise ValueError(f"{stage} requires {dependency}=PASS")
    status = "BLOCKED" if blockers else ("PASS" if all(row["exit_code"] == 0 for row in checks) else "FAIL")
    for row in checks:
        path = local_path(row["log_path"])
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing evidence log for {row['id']}")
        row["sha256"] = digest(path)
    gate = {
        "gate_id": stage, "protocol_id": PROTOCOL_ID, "dependencies": dependencies, "status": status,
        "scope": scope, "input_hashes": {str(path): digest(local_path(path)) for path in inputs},
        "checks": checks, "attempts": [{"recorded_utc": datetime.now(timezone.utc).isoformat(), "checks": checks}],
        "outputs": {str(path): digest(local_path(path)) for path in outputs}, "blockers": list(blockers),
        "next_action": next_action,
    }
    if research_outcome is not None:
        gate["research_outcome"] = research_outcome
    if subgates is not None:
        gate["subgates"] = subgates
    save(Path("docs/gates") / f"{stage}.json", gate)
    print(json.dumps({"gate_id": stage, "status": status}))
