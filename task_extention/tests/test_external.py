from fractions import Fraction as F

import pytest

from rl_query.benchmarks.external.empirical import correctness_to_task
from rl_query.benchmarks.external.sources import SOURCES, verify_source
from rl_query.benchmarks.general import default_registry
from rl_query.tasks import TaskBank
from rl_query.tasks.store import read_bank, write_bank


def test_empirical_data_has_exact_common_row_moments():
    task = correctness_to_task([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0]],
                               task_id="fixture", family="external_openml5", metadata={})
    assert task.law[16] == task.law[24] == task.law[12] == F(1, 3)
    assert task.public_marginals() == (F(2, 3), F(2, 3), F(1, 3), F(0), F(0))
    assert task.full_moments()[:4] == (F(1, 3), F(0), F(0), F(0))
    with pytest.raises(ValueError, match="binary"):
        correctness_to_task([[1, 2, 0, 0, 0]], task_id="invalid", family="external_openml5", metadata={})


def test_raw_source_rejects_unpinned_bytes(tmp_path):
    spec = SOURCES["uci-144"]
    (tmp_path / spec.filename).write_bytes(b"unverified data")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_source(spec, cache_dir=tmp_path)


def test_host_accepts_pairbench_profile_and_rebuilds_bank_id():
    pytest.importorskip("pairbench")
    benchmark = default_registry().get("b3_hidden_5")
    bank = benchmark.build_bank("fixture", seed=1, config={})
    assert bank.dataset_id == TaskBank.create("fixture", bank.tasks, bank.probabilities).dataset_id
    assert benchmark.validate(bank).task_count == 10
    assert len({task.metadata["pairbench_bank"] for task in bank.tasks}) == 1


def test_external_test_bank_is_unavailable_to_training():
    benchmark = default_registry().get("external_openml5")
    with pytest.raises(ValueError, match="external-test"):
        benchmark.build_bank("train", seed=1, config={})
    task = correctness_to_task([[1, 1, 1, 1, 1]], task_id="external-loader-test",
                               family="external_openml5", metadata={})
    bank = TaskBank.create("external-test", [task])
    write_bank(bank, benchmark_id="external_openml5", seed=0)
    assert read_bank(bank.dataset_id).dataset_id == bank.dataset_id
    with pytest.raises(ValueError, match="train split"):
        read_bank(bank.dataset_id, training=True)
