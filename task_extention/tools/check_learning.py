"""Run and report reproducible learning on the two exact reference benchmarks."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path

import torch

from rl_query.benchmarks.general import default_registry
from rl_query.experiments.evidence import encode
from rl_query.learning.experiment import train
from rl_query.learning.trainer import TrainingOptions


EXTENSION = Path(__file__).resolve().parents[1]
EVIDENCE = EXTENSION / "artifacts/verification/G06"
TARGETS = {
    "r3_table1": (F(7, 3), F(15, 100), 3000),
    "hidden_triple5": (F(51, 10), F(1, 2), 4000),
}
PRESET = TrainingOptions(hidden=32, lr=0.001, warmup=128, batch=32, target_sync=120,
                         exploration_steps=2400, update_every=4, updates=2)
RECHECK = {
    "r3_table1": (10000, 500, TrainingOptions(warmup=256, batch=64, target_sync=200, exploration_steps=6000)),
    "hidden_triple5": (8000, 800, TrainingOptions(warmup=256, batch=64, target_sync=240, exploration_steps=4800)),
}


def device_smoke():
    if not torch.cuda.is_available():
        return {"cuda": False, "torch": str(torch.__version__)}
    a = torch.tensor(((1.0, 2.0), (3.0, 4.0)), device="cuda", requires_grad=True)
    (a @ a).sum().backward()
    assert torch.isfinite(a.grad).all()
    return {"cuda": True, "runtime": torch.version.cuda, "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__)}


def run_one(name, *, diagnostic=False):
    optimum, margin, requested = TARGETS[name]
    steps, cadence, options = RECHECK[name] if diagnostic else (requested, 400, PRESET)
    benchmark = default_registry().get(name)
    training, validation = (benchmark.build_bank(split, seed=11, config={}) for split in ("train", "validation"))
    result = train(benchmark, training, validation, seed=11, interactions=steps, validation_every=cadence,
                   options=options)
    assert result["status"] == "completed" and result["gradient_steps"] > 0
    assert result["attempt_statuses"].keys() == {"certified"}
    cost = result["best"]["mean_cost"]
    gap = cost - optimum
    assert gap >= 0
    return {"benchmark": name, "optimum": optimum, "allowed_gap": margin, "gap": gap, "diagnostic": diagnostic,
            "learning_target": "MET" if gap <= margin else "NOT_MET", **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=tuple(TARGETS))
    parser.add_argument("--assemble", action="store_true", help="Assemble independently executed checks")
    parser.add_argument("mode", nargs="?", choices=("initial", "recheck"), default="initial")
    args = parser.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if args.benchmark:
        result = run_one(args.benchmark)
        (EVIDENCE / f"{args.benchmark}.json").write_bytes(encode(result))
        print(f"{args.benchmark}: gap={result['gap']}, target={result['learning_target']}")
        return
    if args.mode == "recheck":
        archived = json.loads((EVIDENCE / "reference.json").read_bytes())
        rows = [row for row in archived["training_runs"] if not row.get("diagnostic")]
        rows.extend(run_one(row["benchmark"], diagnostic=True)
                    for row in tuple(rows) if row["learning_target"] == "NOT_MET")
    elif args.assemble:
        rows = [json.loads((EVIDENCE / f"{name}.json").read_bytes()) for name in TARGETS]
    else:
        rows = [run_one(name) for name in TARGETS]
    for row in rows:
        print(f"{row['benchmark']}: {row['gradient_steps']} updates, best={row['best']['mean_cost']}, "
              f"gap={row['gap']} ({row['learning_target']})")
    runtime = device_smoke()
    print(runtime)
    (EVIDENCE / "reference.json").write_bytes(encode({"training_runs": rows, "runtime": runtime}))
    quality = {name: "MET" if any(row["learning_target"] == "MET" for row in rows if row["benchmark"] == name)
               else "NOT_MET" for name in TARGETS}
    (EVIDENCE / "summary.json").write_bytes(encode({
        "functionality": "PASS", "runtime": runtime,
        "learning_targets": quality,
    }))


if __name__ == "__main__":
    main()
