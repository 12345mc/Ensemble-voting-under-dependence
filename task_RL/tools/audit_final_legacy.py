"""Check R00 resource trees and, when requested, undo verified checkout newline changes."""

import argparse
from hashlib import sha256
from uuid import uuid4

from audit_inputs import git, save, tree
from rl_stage2.adapters.legacy import REPO, local_path, read_json
from train_coverage import utc

OUTPUT = "artifacts/verification/RG09/legacy.json"


def reconcile(manifest):
    before = read_json(local_path("artifacts/verification/RG09/legacy-roots.json"))
    if git("status", "--porcelain", "--untracked-files=no", "--", "task_extention", "task_b2"):
        raise ValueError("Legacy Git content has local changes; checkout reconciliation is unsafe")
    pending = []
    for relative, expected in manifest["source_file_or_directory_sha256"].items():
        prefix = relative.split("/", 1)[0]
        path = (REPO / relative).resolve()
        if prefix not in manifest["old_roots"] or not path.is_relative_to(REPO / prefix):
            raise ValueError(f"Legacy manifest path escaped its root: {relative}")
        if path.is_dir():
            continue
        raw = path.read_bytes()
        if sha256(raw).hexdigest() == expected:
            continue
        normalized = raw.replace(b"\r\n", b"\n")
        if sha256(normalized).hexdigest() != expected:
            raise ValueError(f"Legacy source has a difference beyond Git line endings: {relative}")
        pending.append((path, raw, normalized))
    for path, raw, normalized in pending:
        if path.read_bytes() != raw:
            raise ValueError(f"Legacy file changed during checkout reconciliation: {path}")
        staging = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            staging.write_bytes(normalized)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    return {"previous_raw_tree": before, "files": [path.relative_to(REPO).as_posix() for path, _, _ in pending],
            "bytes_removed": sum(len(raw) - len(normalized) for _, raw, normalized in pending)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore-legacy-checkout", action="store_true")
    args = parser.parse_args()
    started = utc()
    manifest = read_json(local_path("docs/source_manifest.json"))
    restored = reconcile(manifest) if args.restore_legacy_checkout else None
    actual = {name: tree(REPO / name) for name in manifest["old_roots"]}
    report = {"matches_r00": actual == manifest["old_roots"], "roots": actual,
              "started_utc": started, "finished_utc": utc()}
    if restored is not None:
        report["checkout_reconciliation"] = restored
    elif local_path(OUTPUT).is_file():
        previous = read_json(local_path(OUTPUT))
        if "checkout_reconciliation" in previous:
            report["checkout_reconciliation"] = previous["checkout_reconciliation"]
    save(OUTPUT, report)
    if not report["matches_r00"]:
        raise ValueError("Legacy byte trees differ from R00")
    print("Both legacy byte trees match R00 exactly", flush=True)


if __name__ == "__main__":
    main()
