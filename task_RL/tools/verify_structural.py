"""R06 mathematical and model acceptance checks for the frozen fixtures."""

from fractions import Fraction as F
from io import BytesIO
from itertools import combinations

import numpy as np
import torch

from audit_inputs import save
from rl_stage2.adapters.legacy import local_path, read_json
from rl_stage2.adapters.pairbench import fixture
from rl_stage2.core.edge_index import EdgeIndex
from rl_stage2.env.structural import Episode, assess, verify_end
from rl_stage2.learning.ablation import PilotGraph, PilotSpec
from rl_stage2.learning.structural import StructuralLearner
from pairbench.laws import hidden


def audit_fixtures():
    rows = {}
    for n in (5, 7):
        index = EdgeIndex(n)
        hidden_weights = {}
        for name in ("b3_hidden", "b3_biased", "b3_shift", "b4_redundancy", "b34_mixed"):
            fx = fixture(f"{name}_{n}")
            triples = set()
            checked = 0
            for task in fx.bank.tasks:
                episode = Episode.from_fixture(fx, task)
                full = tuple(zip(index.edges, task.full_moments(), strict=True))
                known = assess(episode.p, full, fx.epsilon, fx.profile)
                assert known.proof.status == "PASS"
                assert known.proof.u_upper == known.lower == F(task.metadata["full_value"])
                if known.proof.method == "zero_triangle":
                    triangle = tuple(task.metadata["triple"])
                    assert task.law == hidden(n, triangle)
                    assert known.proof.evidence["triangle"] == triangle
                    triples.add(triangle)
                    internal = tuple(combinations(triangle, 2))
                    for omitted in internal:
                        partial = tuple(pair for pair in full if pair[0] != omitted)
                        alternative = assess(episode.p, partial, fx.epsilon, fx.profile)
                        assert alternative.proof.status == "CONTINUE"
                        assert alternative.proof.evidence["missing_edge"] == omitted
                        checked += 1
                    actions = [index.edges.index(edge) for edge in internal]
                else:
                    assert task.law[0] == F(1, 4) and task.law[-1] == F(3, 4)
                    assert all(not value for value in task.law[1:-1])
                    actions = [index.edges.index((0, j)) for j in range(1, n - 1)]
                for action in actions:
                    assert episode.features.action_mask[action]
                    episode.step(action)
                    assert not episode.features.action_mask[action]
                    try:
                        episode.step(action)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("Repeated action accepted")
                assert not episode.features.action_mask.any()
                verify_end(task, fx.profile, fx.epsilon, actions)
            if name != "b4_redundancy":
                assert triples == set(index.triples)
            if name.startswith("b3_"):
                hidden_weights[name] = dict(zip((tuple(t.metadata["triple"]) for t in fx.bank.tasks),
                                                fx.bank.probabilities, strict=True))
            rows[fx.name] = {"tasks": len(fx.bank.tasks), "missing_internal_edge_checks": checked,
                             "manifest_sha256": fx.manifest_sha256, "dataset": fx.bank.dataset_id,
                             "prior": list(map(str, fx.bank.probabilities)), "epsilon": str(fx.epsilon),
                             "profile": fx.profile}
        assert list(hidden_weights["b3_hidden"].values()) == [F(1, len(index.triples))] * len(index.triples)
        assert hidden_weights["b3_shift"] != hidden_weights["b3_biased"]
        assert hidden_weights["b3_shift"].keys() == hidden_weights["b3_biased"].keys()
    general = fixture("b8_mixed_7")
    sample = general.bank.tasks[0]
    outside = assess(sample.public_marginals(), (), general.epsilon, "structural_proof")
    assert outside.proof.status == "UNRESOLVED"
    return rows


def audit_network():
    torch.manual_seed(606)
    torch.set_num_threads(1)
    classical = PilotGraph(PilotSpec(certified_features=True, triangles=True, nstep=3))
    learner = StructuralLearner(classical.state_dict(), "cpu")
    restore = BytesIO()
    torch.save(learner.state_dict(), restore)
    restore.seek(0)
    replay = StructuralLearner(None, "cpu")
    replay.load_state_dict(torch.load(restore, weights_only=True))
    for n in (5, 7):
        fx = fixture(f"b3_hidden_{n}")
        task = fx.bank.tasks[0]
        episode = Episode.from_fixture(fx, task)
        current = episode.features
        episode.step(0)
        successor = episode.features
        assert current.triangle.shape == (len(episode.index.triples), 6)
        fields = ("node", "edge", "global_features", "triangle")
        batch = {"current": tuple(torch.tensor(np.stack([getattr(current, field)] * 2)) for field in fields),
                 "successor": tuple(torch.tensor(np.stack([getattr(successor, field)] * 2)) for field in fields),
                 "mask": torch.tensor(np.stack([successor.action_mask, np.zeros_like(successor.action_mask)])),
                 "actions": torch.tensor([0, 0]), "returns": torch.tensor([-1.0, -3.0]),
                 "active": torch.tensor([0])}
        logits = learner.online(*batch["current"])
        assert logits.shape == (2, len(episode.index.edges))
        if n == 5:
            assert torch.equal(logits, classical(*batch["current"]))
        assert torch.equal(learner.update(batch), replay.update(batch))
        assert all(torch.equal(a, b) for a, b in zip(learner.online.parameters(), replay.online.parameters()))
    return {"mixed_size_shapes": True, "n5_logits_bitwise": True, "checkpoint_next_updates_bitwise_cpu": True}


def main():
    if read_json(local_path("docs/gates/RG05.json"))["status"] != "PASS":
        raise ValueError("R06 requires RG05 PASS")
    output = {"fixtures": audit_fixtures(), "model": audit_network()}
    save("artifacts/verification/RG06/structural.json", output)
    print("R06 structural checks passed for all ten fixtures")


if __name__ == "__main__":
    main()
