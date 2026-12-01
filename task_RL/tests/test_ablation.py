from fractions import Fraction as F
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl_stage2.adapters.legacy import EPSILON, ROOT, activate_legacy, digest, local_path, read_json
from rl_stage2.core.features import EDGES, TRIPLES, encode_public
from rl_stage2.learning.ablation import PilotSpec, network_for, pilot_targets, trajectory_return

activate_legacy()
from rl_query.core import InformationState
from rl_query.core.observation import make_observation


def test_missing_bounds_and_zero_joint_error_denominator():
    p = (F(1), F(3, 4), F(4, 5), F(7, 10), F(4, 5))
    state = InformationState(p).reveal((0, 1), F(3, 4))
    original = make_observation(state, F(4, 5), EPSILON)
    assessment = SimpleNamespace(state=state, observation=original, robust=SimpleNamespace(lower=F(4, 5)),
                                 certification=SimpleNamespace(u_lower=None, u_upper=None, status="UNRESOLVED"))
    features = encode_public(assessment)
    np.testing.assert_array_equal(features.edge[:, :4], original.edge)
    np.testing.assert_array_equal(features.global_features[:4], original.global_features)
    np.testing.assert_allclose(features.global_features[4:], [0, 1, 0, 0, 0.2, 0, 0, 1, 0])
    assert features.edge[0, 0] == 1 and features.edge[0, 4] == 0
    assert features.gap == F(1, 5) and not features.node.flags.writeable
    assert features.triangle.shape == (10, 6) and not features.action_mask[0]


@pytest.mark.parametrize("certified", [False, True])
@pytest.mark.parametrize("triangles", [False, True])
def test_graph_scores_are_equivariant_under_node_permutation(certified, triangles):
    torch.manual_seed(317)
    spec = PilotSpec(certified_features=certified, triangles=triangles)
    net = network_for(spec).eval()
    node = torch.randn(2, 5, 1)
    edge = torch.randn(2, 10, spec.edge_width)
    global_features = torch.randn(2, spec.global_width)
    trip = torch.randn(2, 10, 6)
    perm = [4, 2, 0, 3, 1]
    ep = [EDGES.index(tuple(sorted(perm[i] for i in entry))) for entry in EDGES]
    tp = [TRIPLES.index(tuple(sorted(perm[i] for i in entry))) for entry in TRIPLES]
    a = (node, edge, global_features) + ((trip,) if triangles else ())
    b = (node[:, perm], edge[:, ep], global_features) + ((trip[:, tp],) if triangles else ())
    torch.testing.assert_close(net(*a)[:, ep], net(*b), atol=1e-6, rtol=1e-5)


def test_forward_target_masks_terminal_and_respects_online_legal_argmax():
    class Scores:
        def __init__(self, values):
            self.values = values

        def __call__(self, inputs):
            return self.values.expand(len(inputs), -1)

    online = Scores(torch.tensor([8., 3., -1.]))
    target = Scores(torch.tensor([11., 12., 17.]))
    mask = torch.tensor([[False, True, True], [False, False, False]])
    returns = torch.tensor([-3., -2.])
    actual = pilot_targets(online, target, (torch.zeros(2, 1),), mask, returns, torch.tensor([0]))
    torch.testing.assert_close(actual, torch.tensor([9., -2.]))
    terminal = pilot_targets(None, None, (torch.zeros(2, 1),), mask, returns, torch.empty(0, dtype=torch.long))
    torch.testing.assert_close(terminal, returns)


def test_exact_telescoping_with_and_without_termination():
    gaps = [F(3, 10), F(1, 5), F(1, 10), F(1, 50)]
    assert trajectory_return(gaps, steps=3, terminal=True, alpha=5) == F(-3, 2)
    assert trajectory_return(gaps, steps=3, terminal=False, alpha=5) == F(-8, 5)
    assert trajectory_return(gaps[:2], steps=1, terminal=False, alpha=0) == -1


def test_real_archive_targets_and_schema():
    location = ROOT / "artifacts/verification/RG04/trajectory-data.json"
    if not location.is_file():
        pytest.skip("R04 trajectory archive is not published")
    sys.path.insert(0, str(ROOT / "tools"))
    from train_ablation import FrozenBatches

    manifest = read_json(location)
    ledger = local_path(manifest["audit"])
    assert digest(ledger) == manifest["audit_sha256"]
    rows = [json.loads(line) for line in ledger.read_bytes().splitlines()]
    assert len(rows) == 2048
    archive = FrozenBatches(manifest, "cpu")
    for index, row in enumerate(rows):
        length = len(row["consecutive"])
        gaps = [F(gap) for gap in row["gap_path"]]
        assert archive.arrays["three_unshaped"][index] == -length
        assert row["three_terminal"] or length == 3
        assert len(set(item[0] for item in row["prefix"] + row["consecutive"])) == len(row["prefix"]) + length
        for steps, terminal, name in ((1, row["one_terminal"], "one"), (length, row["three_terminal"], "three")):
            result = trajectory_return(gaps[:steps + 1], steps=steps, terminal=terminal, alpha=5)
            assert archive.arrays[f"{name}_shaped"][index] == np.float32(result)
    with pytest.raises(ValueError, match="train trajectory"):
        FrozenBatches({**manifest, "split": "validation"}, "cpu")
