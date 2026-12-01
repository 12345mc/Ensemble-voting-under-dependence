"""Measure action-selection overhead on the shared certified training histories."""

from copy import deepcopy
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_pipeline import checked_shard
from profile_learner import checkpoint_weights, old_rows
from audit_inputs import save
from rl_stage2.env.rollout import score
from rl_stage2.learning.learner import Learner

import torch


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, checksum, shard = checked_shard()
    rows = old_rows(shard)
    public = [rows[index].observation for index in range(0, len(rows), max(1, len(rows) // 128))][:128]
    cpu = Learner(checkpoint_weights(), "cpu").online.eval()
    gpu = deepcopy(cpu).to("cuda").eval()
    result = []
    for device, model, width in (("cpu", cpu, 1), ("cpu", cpu, 8), ("cuda", gpu, 1), ("cuda", gpu, 8)):
        output = []
        for repetition in range(6):
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            choices = []
            for offset in range(0, len(public), width):
                values = score(model, public[offset:offset + width], device=device)
                choices.extend(values.argmax(dim=1).tolist())
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if not all(row.action_mask[action] for row, action in zip(public, choices, strict=True)):
                raise ValueError("Actor selected a masked edge")
            if repetition:
                output.append(elapsed)
        result.append({"device": device, "batch": width, "seconds_for_128": output,
                       "median_seconds_for_128": median(output)})
        print(f"{device} actor batch {width}: {median(output):.6f} s per 128 histories", flush=True)
    save("artifacts/verification/RG01/actor.json", {"hosts": result, "legal_actions": True,
         "shared_public_histories": len(public), "shard_sha256": checksum})


if __name__ == "__main__":
    main()
