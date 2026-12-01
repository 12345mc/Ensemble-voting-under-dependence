import sys

import numpy as np
import pytest

from rl_stage2.adapters.legacy import ROOT, read_json
from rl_stage2.learning.batches import ColumnReplay
from rl_stage2.learning.hybrid import MixedReplay, allocate, new_counts

sys.path.insert(0, str(ROOT / "tools"))
from verify_offline import read_arrays


@pytest.fixture(scope="module")
def published():
    source = ROOT / "artifacts/verification/RG03/offline.json"
    if not source.is_file():
        pytest.skip("R03 offline pilot is not published")
    metadata = read_json(source)
    return metadata, read_arrays(metadata)


def test_largest_remainder_and_empty_strata():
    assert allocate(128, (0, 1, 2, 3)) == {0: 32, 1: 45, 2: 32, 3: 19}
    assert allocate(64, (0, 2)) == {0: 32, 2: 32}
    assert allocate(3, (3,)) == {3: 3}
    with pytest.raises(ValueError, match="empty"):
        allocate(64, ())


def test_offline_loader_rejects_validation_and_test_metadata(published):
    metadata, _ = published
    for split in ("validation", "test-id", "external-test"):
        with pytest.raises(ValueError, match="train-only"):
            read_arrays({**metadata, "split": split, "array": "unreadable-path.npz"})


@pytest.mark.parametrize("balanced", [False, True])
def test_mixed_ratio_and_legal_bootstrap_indices(published, balanced):
    _, arrays = published
    offline = ColumnReplay(len(arrays["terminal"]))
    offline.append(arrays)
    online = ColumnReplay(len(arrays["terminal"]))
    online.append(arrays)
    replay = MixedReplay(offline, 128, "cpu", balanced=balanced)
    replay.update_online(online)
    first_rng = np.random.default_rng(11)
    second_rng = np.random.default_rng(11)
    first, second = new_counts(), new_counts()
    pretrain = replay.sample_offline(first_rng, first)
    again = replay.sample_offline(second_rng, second)
    np.testing.assert_array_equal(pretrain["actions"], again["actions"])
    assert first == second and first["offline"]["samples"] == 128 and not first["online"]
    if balanced:
        assert [first["offline"][key] for key in ("early", "middle", "late", "terminal")] == [32, 45, 32, 19]
    batch = replay.sample_mixed(first_rng, first)
    assert first["offline"]["samples"] == 192 and first["online"]["samples"] == 64
    np.testing.assert_array_equal(batch["active"].numpy(), np.flatnonzero(~batch["terminal"].numpy()))
    assert batch["mask"].gather(1, batch["actions"][:, None]).all()
