"""Exercise G05 without evaluating strategies on the final external bank."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from rl_query.benchmarks.external.openml_binary import ESTIMATORS, RECIPE, source_records
from rl_query.benchmarks.general import default_registry
from rl_query.configuration import read_config
from rl_query.experiments.benchmark import execute, verify_run
from rl_query.experiments.evidence import encode
from rl_query.tasks.store import read_bank, write_bank


EXTENSION = Path(__file__).resolve().parents[1]


def main():
    source_suite = EXTENSION / "source/rl_benchmark_suite"
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-q"],
                   cwd=source_suite, check=True)
    registry = default_registry()
    config = read_config(EXTENSION / "configs/external_openml.json")
    benchmark = registry.get(config["benchmark_id"])
    options = config["dataset"]
    seed = config.get("seed", 20261129)
    built = benchmark.build_bank(config["split"], seed=seed, config=options)
    validation = benchmark.validate(built)
    assert validation.task_count == 20
    assert all(not set(task.metadata["train_row_ids"]).intersection(task.metadata["holdout_row_ids"])
               for task in built.tasks)
    manifest = write_bank(built, benchmark_id=config["benchmark_id"], seed=seed, config=options)
    cache = read_bank(built.dataset_id, benchmark_id=config["benchmark_id"])
    assert cache == built
    rebuilt = benchmark.build_bank(config["split"], seed=seed, config=options)
    assert rebuilt == cache
    counts = Counter(task.metadata["source"] for task in cache.tasks)

    fixture = registry.get("b3_hidden_5")
    bank = fixture.build_bank("fixture", seed=seed, config={})
    smoke = execute(fixture, bank, ("random", "strong3"), seed=seed, random_repeats=1)
    assert smoke.summary["all_certified"]
    replayed = verify_run(smoke.run_id)
    assert replayed > 0

    directory = EXTENSION / "artifacts/verification/G05"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reference.json").write_bytes(encode({
        "source_manifests": [{**asdict(spec), "member_sha256": sha256(data).hexdigest(),
                              "cache_file": spec.filename, "acquisition": "publisher HTTPS archive",
                              "raw_redistributed": False} for spec, data in source_records()],
        "frozen_bank_manifest": manifest, "estimator_order": ESTIMATORS, "recipe": RECIPE,
        "development_fixture": {"run_id": smoke.run_id, "fixture_bank": bank.dataset_id,
                                "policies": ("random", "strong3"), "replayed_proofs": replayed},
    }))
    (directory / "summary.json").write_bytes(encode({
        "external_tasks": len(cache.tasks), "by_source": dict(counts),
        "external_dataset_id": cache.dataset_id, "offline_rebuild_equal": True,
        "fixture_tasks": len(bank.tasks), "replayed_proofs": replayed,
        "external_strategies_evaluated": 0,
    }))
    print(f"External bank {cache.dataset_id}: {dict(counts)}, exact row counts and offline rebuild passed")
    print(f"PairBench development fixture: {replayed} certified proofs replayed")


if __name__ == "__main__":
    main()
