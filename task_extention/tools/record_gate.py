"""Run named acceptance checks and append their evidence to a gate record."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


EXTENSION = Path(__file__).resolve().parents[1]
ROOT = EXTENSION.parent
GATES = EXTENSION / "docs/gates"
DEPENDENCIES = {"G00": [], "G01": ["G00"], "G02": ["G01"],
                "G03": ["G01", "G02"], "G04": ["G02", "G03"],
                "G05": ["G03", "G04"], "G06": ["G03", "G04"],
                "G07": ["G04", "G05", "G06"],
                "G08": ["G07"], "G09": ["G05", "G08"]}
SUBGATE_SCOPE = {
    "G02": {
        "exact": "Exact cross-checks, endpoint equality, closing tree, Farkas and witness replay",
        "conservative": "Same proof obligations for PASS; exhausted budget yields UNRESOLVED",
    },
    "G03": {
        "exact": "Pilot contracts, public history, unit costs and explicit unresolved truncation",
        "conservative": "Same public environment and PASS proof, continue safely on UNRESOLVED",
    },
    "G04": {
        "exact": "R3, Hidden Triple, shared runner, baseline suite and independent finite-prior comparison",
        "conservative": "Separate R3 and general five-model smoke; this gate covers development fixtures",
    },
}


def subgates(gate_id, status):
    return {mode: {"status": status, "scope": scope}
            for mode, scope in SUBGATE_SCOPE.get(gate_id, {}).items()}


def write_record(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def evidence(path):
    return {"path": path.relative_to(EXTENSION).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def satisfies_dependency(path, requested_gate):
    if not path.is_file():
        return False
    gate = json.loads(path.read_bytes())
    if gate["status"] == "PASS":
        return True
    return (requested_gate in {"G08", "G09"} and gate.get("accepted_protocol") == "conservative-R"
            and gate.get("subgates", {}).get("conservative", {}).get("status") == "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=DEPENDENCIES)
    parser.add_argument("--pytest", nargs="+", required=True)
    parser.add_argument("--script", action="append", nargs="+", default=[])
    args = parser.parse_args()
    GATES.mkdir(parents=True, exist_ok=True)
    dependencies = DEPENDENCIES[args.gate]
    for dependency in dependencies:
        record = GATES / f"{dependency}.json"
        if not satisfies_dependency(record, args.gate):
            parser.error(f"{args.gate} requires {dependency} PASS")

    path = GATES / f"{args.gate}.json"
    gate = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "gate_id": args.gate, "mandatory": True, "dependencies": dependencies, "attempts": [],
    }
    directory = EXTENSION / "artifacts/verification" / args.gate
    directory.mkdir(parents=True, exist_ok=True)
    temporary = EXTENSION / "artifacts/test_tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                       TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary),
                       MPLBACKEND="Agg", MPLCONFIGDIR=str(temporary / "matplotlib"))
    python = [sys.executable, "-B"]
    steps = [
        *[(script[0], [*python, *script]) for script in args.script],
        ("pytest", [*python, "-m", "pytest", "-p", "no:cacheprovider", *args.pytest]),
    ]
    previous_attempts = len(gate["attempts"])
    checks = []
    output = []
    start_time = datetime.now(timezone.utc).isoformat()
    for label, command in steps:
        start = perf_counter()
        result = subprocess.run(command, cwd=ROOT, env=environment, text=True, encoding="utf-8",
                                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output.append(f"[{label}]\n{result.stdout.rstrip()}\n")
        portable_command = [str(Path(command[0]).relative_to(ROOT)), *command[1:]]
        checks.append({"name": label, "command": portable_command, "cwd": ".",
                       "exit_code": result.returncode, "seconds": round(perf_counter() - start, 3)})

    log = directory / "tests.txt"
    if log.exists():
        archived = directory / f"attempt-{previous_attempts:03d}.txt"
        log.replace(archived)
        if gate["attempts"]:
            gate["attempts"][-1]["log"] = evidence(archived)
    log.write_text("\n".join(output), encoding="utf-8")
    status = "PASS" if all(check["exit_code"] == 0 for check in checks) else "FAIL"
    current_evidence = [evidence(file) for file in sorted(directory.iterdir())
                        if (file.name in {"tests.txt", "summary.json", "reference.json", "pilot_manifest.json",
                                          "metrics.csv", "paired.png"}
                            or file.match("pilot-*-g07.jsonl"))]
    checks_passed = status == "PASS"
    if args.gate in {"G07", "G08", "G09"}:
        gate.pop("accepted_protocol", None)
        gate.pop("subgates", None)
    if args.gate in {"G07", "G08", "G09"} and checks_passed:
        summary = json.loads((directory / "summary.json").read_bytes())
        if args.gate == "G07":
            accepted = (summary["exact"], summary["conservative"]) == ("BLOCKED", "PASS")
            scope = "Frozen conservative-R protocol and all 256 pilot proofs"
        elif args.gate == "G08":
            accepted = summary["protocol"] == "conservative-R" and len(summary["seeds"]) == 5
            scope = "Five formal seeds and checkpoint and baseline selection restricted to validation"
        else:
            accepted = (summary["complete"] and summary["protocol"] == "conservative-R"
                        and {"metrics.csv", "paired.png"} <= {Path(item["path"]).name for item in current_evidence})
            scope = "Paired frozen conservative comparisons and separately proven exact references"
        if not accepted:
            raise ValueError(f"{args.gate} does not describe the verified conservative fallback")
        status = "BLOCKED"
        gate["subgates"] = {
            "exact": {"status": "BLOCKED", "scope": "General-five exact protocol; unresolved under both probe budgets"},
            "conservative": {"status": "PASS", "scope": scope},
        }
        gate["accepted_protocol"] = "conservative-R"
    gate["attempts"].append({"started_at": start_time, "status": status, "checks": checks,
                             "log": evidence(log)})
    gate.update(status=status, checks=checks, evidence=current_evidence)
    if args.gate in SUBGATE_SCOPE:
        gate["subgates"] = subgates(args.gate, status)
    write_record(path, gate)
    print("\n".join(output))
    print(f"{args.gate} {status}")
    if args.gate in {"G07", "G08", "G09"} and checks_passed:
        print("Conservative-R subgate PASS")
    return 0 if checks_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
