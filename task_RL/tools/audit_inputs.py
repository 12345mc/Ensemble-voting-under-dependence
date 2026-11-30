"""Freeze and verify the R00 inputs without opening historical test payloads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import file_digest, sha1, sha256
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from uuid import uuid4
import zipfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl_stage2.adapters.legacy import (
    BANKS, EPSILON, LEGACY, PROTOCOL_ID, REPO, ROOT,
    activate_legacy, digest, load_bank, load_old_policy, local_path, read_json,
)

ANCHOR = "c34e04ce9360e474a10fc4225ef585e99b30c095"
CHERRY_PICK = "fbd7ae78de62f997fe0706ff8c42e3ae40686f47"
OLD_REPO = "8c81f0b766a8d5857d47b59b61b0bbae7f27fb43"
LOCAL_ARCHIVE = "9ea7c898f161df663188649f5e29243ebef24024"
REPORT_HASH = "866819dc0851a2936f6ccaf20fa31bac5f3aca8786aa32712a9cd72caded03ee"
WHEEL_HASH = "5c6c00824a460bfc970d81fc869924b2510cc42e8857c4e87156b8b282e1f5c3"
REPO_ARCHIVE_HASH = "526311c3fde0d879bfb731aad889fd2b8a284cd78a889f8477a37b71ff763590"
EXT_ARCHIVE_HASH = "15ec4088157349bbf7b6e8c9c997fec3bc1dda0ac34882f58eaf7e002535812f"
EXCLUDED = {"__pycache__", ".pytest_cache"}


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def save(path, data):
    target = local_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def file_info(path):
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def checked_copy(source, relative, expected_hash):
    if digest(source) != expected_hash:
        raise ValueError(f"Source hash differs for {source.name}")
    target = local_path(relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        staging = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            shutil.copyfile(source, staging)
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
    if digest(target) != expected_hash:
        raise ValueError(f"Imported file differs for {relative}")


def tree(root):
    def files(directory):
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_symlink() or entry.is_junction():
                    raise ValueError(f"Unexpected linked resource: {path}")
                if entry.is_dir():
                    if entry.name not in EXCLUDED:
                        yield from files(path)
                else:
                    yield path.relative_to(root).as_posix(), path

    def describe(item):
        relative, path = item
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            digest = file_digest(stream, "sha256", _bufsize=min(8 << 20, max(4096, before.st_size)))
            after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Resource changed while hashing: {path}")
        return relative, before.st_size, digest.hexdigest()

    items = sorted(files(root))
    print(f"Hashing {root.name}: {len(items):,} files", flush=True)
    result = sha256()
    size = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for relative, length, checksum in pool.map(describe, items):
            size += length
            result.update(f"{relative}\0{length}\0{checksum}\n".encode("utf-8"))
    return {"sha256": result.hexdigest(), "files": len(items), "bytes": size,
            "exclusions": sorted(EXCLUDED)}


def tree_ids(revision):
    return {piece.split(b"\t", 1)[1].decode("utf-8"): piece.split(b"\t", 1)[0].split()[-1].decode()
            for piece in git("ls-tree", "-r", "-z", revision).split(b"\0") if piece}


def blob_id(raw):
    return sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def compare_archive(path, revision, prefix=""):
    entries = tree_ids(revision)
    matched, mismatched = [], []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = prefix + info.filename
            if info.is_dir() or name not in entries:
                continue
            raw = archive.read(info)
            hashes = {blob_id(raw), blob_id(raw.replace(b"\r\n", b"\n"))}
            (matched if entries[name] in hashes else mismatched).append(name)
    return {"git_commit": revision, "matching_tracked_files": len(matched), "differences": sorted(mismatched),
            "absent_tracked_files": sorted(set(name for name in entries if name.startswith(prefix))
                                           - set(matched) - set(mismatched)), **file_info(path)}


def report_info(path):
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    if digest(path) != REPORT_HASH:
        raise ValueError("Third-version PDF does not match the planned identity")
    reader = PdfReader(path)
    appendix = reader.pages[10].extract_text()
    if "196,608" not in appendix or "192" not in appendix:
        raise ValueError("Expected exact certification appendix was not found")
    return {"name": path.name, "pages": len(reader.pages), "appendix_b_page": 11,
            "reported_task_count": 192, "reported_task_subset_count": 196608, **file_info(path)}


def freeze_banks(frozen):
    index = {}
    for split in ("train", "validation", "test-id", "test-conditional", "test-ood", "external-test"):
        claim = (read_json(LEGACY / "configs/external_openml.json") if split == "external-test"
                 else frozen["datasets"][split])
        identifier = frozen["external_test"] if split == "external-test" else claim["dataset_id"]
        source = LEGACY / "artifacts/datasets" / identifier
        manifest = read_json(source / "manifest.json")
        tasks_hash = manifest["tasks_sha256"]
        if (manifest["split"], manifest["dataset_id"]) != (split, identifier):
            raise ValueError(f"Unexpected manifest identity: {split}")
        if split != "external-test" and manifest != claim:
            raise ValueError(f"Frozen manifest mismatch: {split}")
        if split == "external-test" and claim["dataset"]["expected_dataset_id"] != identifier:
            raise ValueError("External frozen ID disagrees with its configuration")
        if digest(source / "tasks.jsonl") != tasks_hash:
            raise ValueError(f"Frozen task bytes changed: {split}")
        index[split] = {"id": identifier, "size": manifest["size"], "task_sha256": tasks_hash,
                        "manifest_sha256": digest(source / "manifest.json"),
                        "source": source.relative_to(REPO).as_posix(),
                        "access": "semantic" if split in BANKS else "hash-only"}
        if split in BANKS:
            for name, value in (("manifest.json", index[split]["manifest_sha256"]), ("tasks.jsonl", tasks_hash)):
                checked_copy(source / name, f"artifacts/datasets/{identifier}/{name}", value)
    train, validation = (load_bank(split) for split in BANKS)
    train_keys, validation_keys = ({task.equivalence_key for task in bank.tasks} for bank in (train, validation))
    if (len(train_keys), len(validation_keys)) != (1536, 384) or train_keys & validation_keys:
        raise ValueError("Wrong split size or overlapping complete moment keys")
    for bank in (train, validation):
        for task in bank.tasks:
            state = task.full_state()
            if state.p != task.public_marginals() or len(state.observed) != 10:
                raise ValueError("Frozen law did not reproduce complete moments")
    return index, train.tasks[0]


def freeze_models(snapshot, sample):
    from rl_query.core import InformationState
    from rl_query.core.observation import PolicyInput, make_observation

    state = InformationState(sample.public_marginals())
    lower = max(state.p)
    obs = make_observation(state, lower, EPSILON)
    public = PolicyInput(state, obs, EPSILON, lower, "CONTINUE")
    imports = []
    for row in snapshot["formal_training"]:
        source = (LEGACY / row["inference"]).resolve()
        if not source.is_relative_to(LEGACY / "artifacts/training"):
            raise ValueError("Old checkpoint is outside training artifacts")
        expected = row["inference_sha256"]
        relative = f"artifacts/imports/{expected}.pt"
        checked_copy(source, relative, expected)
        policy, settings = load_old_policy(relative, expected, seed=row["seed"])
        policy.reset(public, seed=row["seed"])
        action = policy.act(public)
        if not obs.action_mask[action] or settings["source_sha256"] != snapshot["source_sha256"]:
            raise ValueError("Unexpected policy inference or provenance")
        imports.append({"seed": row["seed"], "source": source.relative_to(REPO).as_posix(), "path": relative,
                        "sha256": expected, "validation_cost": row["best_cost"],
                        "observation": settings["observation"], "smoke_legal_action": action})
    if {row["seed"] for row in imports} != {11, 22, 33, 44, 55} or len(imports) != 5:
        raise ValueError("Expected exactly five original Graph DQN checkpoints")
    return imports


def runtime_info():
    import numpy
    import scipy
    import torch

    if not Path(sys.prefix).resolve().is_relative_to(ROOT):
        raise ValueError("R00 must use the independent task_RL environment")
    vendor = LEGACY / "source/rl_benchmark_suite/pyproject.toml"
    import tomllib
    pairbench = tomllib.loads(vendor.read_text(encoding="utf-8"))["project"]["version"]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                                   "--format=csv,noheader"], text=True).strip()
    old_cpu = subprocess.check_output([str(LEGACY / ".venv/Scripts/python.exe"), "-B", "-c",
                                       "import torch; print(torch.__version__)"], text=True).strip()
    return {"python": platform.python_version(), "os": platform.platform(), "cpu_logical": os.cpu_count(),
            "torch": str(torch.__version__), "old_cpu_torch": old_cpu, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "nvidia_smi": gpu, "pairbench_source_version": pairbench,
            "torch_wheel_sha256": WHEEL_HASH}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ensemble-zip", type=Path, default=REPO.parent / "Ensemble-voting-under-dependence.zip")
    parser.add_argument("--extension-zip", type=Path, default=REPO.parent / "task_extention.zip")
    args = parser.parse_args()
    activate_legacy()
    from rl_query.experiments.benchmark import source_snapshot

    print("Hashing historical workspaces before the audit", flush=True)
    roots = [LEGACY, REPO / "task_b2"]
    before = {root.name: tree(root) for root in roots}
    pdf = report_info(args.report)
    ensemble = compare_archive(args.ensemble_zip, OLD_REPO)
    if ensemble["sha256"] != REPO_ARCHIVE_HASH or ensemble["differences"]:
        raise ValueError("Historical ensemble ZIP did not match the expected tracked files")
    ext_tree = git("rev-parse", f"{ANCHOR}:task_extention").decode().strip()
    if ext_tree != git("rev-parse", f"{CHERRY_PICK}:task_extention").decode().strip():
        raise ValueError("Extension report snapshots no longer identify the same tree")
    extension = compare_archive(args.extension_zip, LOCAL_ARCHIVE, "task_extention/")
    extension["expected_attachment_sha256"] = EXT_ARCHIVE_HASH
    extension["expected_attachment_verified"] = extension["sha256"] == EXT_ARCHIVE_HASH
    snapshot = read_json(LEGACY / "docs/workspace_snapshot.json")
    if source_snapshot() != snapshot["source_sha256"]:
        raise ValueError("Historical implementation disagrees with the checkpoint source")
    gate07 = read_json(LEGACY / "docs/gates/G07.json")
    if gate07["accepted_protocol"] != "conservative-R" or gate07["subgates"]["conservative"]["status"] != "PASS":
        raise ValueError("Five-model protocol is not frozen")
    for row in gate07["evidence"]:
        if digest(LEGACY / row["path"]) != row["sha256"]:
            raise ValueError(f"Historical G07 evidence hash mismatch: {row['path']}")
    bank_index, sample = freeze_banks(read_json(LEGACY / "artifacts/verification/G07/pilot_manifest.json"))
    models = freeze_models(snapshot, sample)
    runtime = runtime_info()
    print("Rechecking the historical workspaces after the audit", flush=True)
    if before != {root.name: tree(root) for root in roots}:
        raise ValueError("Historical workspace changed during the audit")
    tracked = git("ls-files", "-z", "task_extention", "task_b2").decode().strip("\0").split("\0")
    paths = {name: digest(REPO / name) for name in tracked}
    for relative in ("artifacts/verification/G05/summary.json", "artifacts/verification/G06/reference.json",
                     "artifacts/m9/reference.json", "artifacts/m8/snapshots", "artifacts/m8/validation"):
        path = LEGACY / relative
        paths[path.relative_to(REPO).as_posix()] = tree(path)["sha256"] if path.is_dir() else digest(path)
    manifest = {"protocol_id": PROTOCOL_ID, "created_utc": datetime.now(timezone.utc).isoformat(),
                "ensemble_zip": ensemble, "local_extension_zip": extension, "report": pdf,
                "extension_report_git": {"dev_commit": ANCHOR, "exRL_commit": CHERRY_PICK, "tree": ext_tree},
                "current_git": git("rev-parse", "HEAD").decode().strip(), "old_roots": before,
                "legacy_source_sha256": snapshot["source_sha256"], "source_file_or_directory_sha256": paths,
                "runtime": runtime, "banks": bank_index,
                "old_gates": {g: read_json(LEGACY / "docs/gates" / f"{g}.json")["status"] for g in ("G07", "G08", "G09")}}
    save("docs/source_manifest.json", manifest)
    save("artifacts/imports/manifest.json", {"protocol_id": PROTOCOL_ID, "checkpoints": models})
    save("artifacts/verification/RG00/banks.json", bank_index)
    locked = sorted(f"{row.metadata['Name']}=={row.version}" for row in importlib.metadata.distributions()
                    if row.metadata["Name"].casefold() != "pip")
    local_path("requirements.lock").write_text("\n".join(locked) + "\n", encoding="utf-8")
    print("PASS: 1536/384 unique tasks, 4 test banks hash-verified, 5 checkpoints loaded, roots unchanged")


if __name__ == "__main__":
    main()
