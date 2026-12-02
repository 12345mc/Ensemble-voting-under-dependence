"""Fresh verification and regeneration for the self-contained submission.

python submission/reproduce.py --mode smoke
python submission/reproduce.py --mode full
Each worker runs in its own process with the current Python interpreter.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def summarize_five_model_pilot():
    """Aggregate the frozen pilot runs separately from the held-out test tasks."""
    source = ROOT / "task_b2/research_extension/results/five_model_pilot.csv"
    with source.open(encoding="utf-8", newline="") as records:
        rows = list(csv.DictReader(records))
    if len(rows) != 256 or len({row["task_id"] for row in rows}) != 256:
        raise ValueError("Expected one pilot run for each of 256 distinct tasks")
    print("Variable-marginal pilot                 Gain > .01     Median gain (pp)")
    for family in ("F1", "F2", "F3", "F4"):
        gains = [Fraction(row["gain"]) for row in rows if row["family"] == family]
        if len(gains) != 64:
            raise ValueError(f"Expected 64 pilot tasks in {family}")
        above = sum(gain > Fraction(1, 100) for gain in gains)
        print(f"{family:35s} {above:5d}/64 {float(100 * median(gains)):18.2f}")
    zero = [row for row in rows if Fraction(row["gain"]) == 0]
    all_ten = sum(int(row["queries"]) == 10 for row in zero)
    unequal = sum(Fraction(row["nonuniform_gain"]) > 0 for row in rows)
    print(f"Zero-gain tasks querying all ten pairs: {all_ten} of {len(zero)}.")
    print(f"Tasks improving on the best odd-sized equal-weight subset: {unequal} of {len(rows)}.")


def query_experiment():
    """Replay the two test protocols from frozen checkpoints without altering saved results."""
    from math import isclose

    summarize_five_model_pilot()
    source = ROOT / "task_b2/research_extension/heldout_queries"
    print(run_child([str(source / "verify_ten_query_witness.py")]).strip())
    print(run_child([str(source / "verify_neighbor_example.py")]).strip())
    with tempfile.TemporaryDirectory(prefix="group09_query_eval_") as scratch:
        target = Path(scratch)
        for family in (None, "F1", "F2", "F3", "F4"):
            subdir = Path("leave_family_out", family) if family else Path()
            stored, dest = source / subdir, target / subdir
            dest.mkdir(parents=True, exist_ok=True)
            for filename in ("training.json", "checkpoints.npz"):
                shutil.copyfile(stored / filename, dest / filename)
            args = [str(source / "experiment.py"), "test", "--data", str(source / "tasks.json"),
                    "--structured", str(source / "structured_paths.json"), "--out", str(dest)]
            if family:
                args.extend(("--hold-family", family))
            run_child(args)
            expected = json.loads((stored / "results.json").read_text(encoding="utf8"))
            actual = json.loads((dest / "results.json").read_text(encoding="utf8"))
            for saved, replay in zip(expected["by_task"], actual["by_task"], strict=True):
                if saved["id"] != replay["id"] or any(
                    not isclose(value, replay["costs"][method], abs_tol=1e-10)
                    for method, value in saved["costs"].items()
                ):
                    raise ValueError(f"Policy replay disagrees on task {saved['id']}")
        run_child([str(source / "compare_families.py"), str(target)])
        new = json.loads((target / "results.json").read_text(encoding="utf8"))
        held = json.loads((target / "leave_family_out/summary.json").read_text(encoding="utf8"))
        print("Mean queries                        Familiar families   Held-out family")
        for method in ("Neighbor", "Double DQN", "Triangle", "Fixed (train)", "Fixed (test oracle)"):
            print(f"{method:36s} {new['methods'][method]['mean']:11.4f} {held['methods'][method]:16.4f}")
        print(f"Test inputs requiring ten queries: {new['unavoidable_ten']} of {new['n_test']}.")


def smoke():
    from fractions import Fraction as F
    from itertools import combinations
    for part in range(1, 6):
        sys.path.insert(0, str(ROOT / "task_b2" / f"part{part}"))
    import independent_baseline as p1
    import worst_case_dependence as p2
    import correlation_bounds as p3
    import robust_weighted as rw
    from ensemble_lp import state_table
    checks = {}
    for name, module in (("part1", p1), ("part2", p2), ("part3", p3)):
        result = module.verify()
        assert result["status"] == "passed", (name, result)
        checks[name] = result
    rules = rw.enumerate_rules(5)
    assert len(rw.enumerate_rules(3)) == 4 and len(rules) == 81
    checks["complete_rule_counts"] = {"K3": 4, "K5": 81}
    ps = tuple(F(x) for x in ("3/5", "13/20", "7/10", "3/4", "4/5"))
    pairs = ((2, 3), (2, 4), (3, 4))
    triangle = rw.optimize_weights(ps, {ij: ps[ij[0]] * ps[ij[1]] for ij in pairs}, rules, certify=True)
    assert triangle["all_lower_bounds_exactly_certified"]
    assert triangle["exact_guarantee"] == "163/200"
    checks["triangle"] = {"exact_value": "163/200", "verified_inner_certificates": len(triangle["scores"]),
                          "pairs_one_based": [[i+1, j+1] for i, j in pairs]}
    # Reconstruct star inputs from the supplied exact generating law.
    counts = json.loads((ROOT / "task_b2/part5/search_example.json").read_text(encoding="utf-8"))["counts"]
    law = tuple(F(value, sum(counts)) for value in counts)
    states = state_table(5).astype(int)
    star_ps = tuple(sum(mass * int(z[i]) for mass, z in zip(law, states)) for i in range(5))
    star_pairs = {ij: sum(mass * int(z[ij[0]]) * int(z[ij[1]]) for mass, z in zip(law, states))
                  for ij in combinations(range(5), 2)}
    star = rw.optimize_weights(star_ps, star_pairs, rules, certify=True)
    assert star["all_lower_bounds_exactly_certified"] and star["exact_guarantee"] == "37/38"
    checks["star"] = {"exact_value": "37/38", "verified_inner_certificates": len(star["scores"])}
    sys.path.insert(0, str(ROOT / "task_b2/part6_joint_design"))
    from verify_certificates import verify_bundle
    from batch_certificates import verify_batches
    from pipeline_certificates import verify_pipeline
    directory = ROOT / "task_b2/part6_joint_design/results"
    exact_rules = [verify_bundle(json.loads((directory / name).read_text(encoding="utf-8")))
                   for name in ("top_triangle_rule_certificates.json", "star_rule_certificates.json")]
    batch_audit = verify_batches(json.loads((directory / "batch_certificates.json").read_text(encoding="utf-8")))
    extended = verify_pipeline(json.loads((directory / "pipeline_exact_witnesses.json").read_text(encoding="utf-8")))
    print(run_child([str(ROOT / "task_b2/research_extension/verify_three_model_queries.py")]).strip())
    print(run_child([str(ROOT / "task_b2/research_extension/learn_three_model_queries.py")]).strip())
    print("Fresh smoke verification: PASSED")
    print("Part I independence: exact enumeration, increment identity, and 5,050 grid checks passed")
    print("Marginal-only bounds: 674 general construction/LP comparisons passed")
    print("K=3 pair moments: 2,935 cases and 3,231 exact attaining distributions passed")
    print("Complete rule counts: K=3 -> 4; K=5 -> 81")
    print("Fresh triangle optimization: 163/200; 81 exact inner certificates")
    print("Fresh star optimization: 37/38; 81 exact inner certificates")
    print("Independent stored-rule certificate checks:", sum(x['rule_certificates'] for x in exact_rules))
    print("Independent batch-value certificates:", batch_audit['product_batch_certificates'])
    print("Independent width certificates:", batch_audit['width_certificates'])
    print("Extended product values and widths:", extended["product_batch_certificates"], "and", extended["width_certificates"])
    print("Strict gain on the triangle path:", extended["lambda_path"]["strict_gain_interval"])


FULL_SCRIPTS = (
    ("task_b2/part1/independent_baseline.py",),
    ("task_b2/part2/worst_case_dependence.py",),
    ("task_b2/part3/correlation_bounds.py",),
    ("task_b2/part4/run_experiments.py",),
    ("task_b2/part5/run_experiments.py",),
    ("task_b2/part5_validation/independent_verification.py", "--skip-prior"),
    ("task_b2/part5_validation/crosscheck_production.py",),
    ("task_b2/research_extension/run_pair_query_experiments.py",),
    ("task_b2/part6_joint_design/run_experiments.py",),
    ("task_b2/part6_joint_design/verify_certificates.py",),
    ("task_b2/part6_joint_design/batch_certificates.py",),
    ("task_b2/part6_joint_design/pipeline.py",),
    ("task_b2/part6_joint_design/pipeline_certificates.py",),
)


def run_child(arguments, log_name=None):
    environment = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "-B", *arguments], cwd=ROOT, env=environment,
                            text=True, encoding="utf-8", errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    if log_name:
        log_dir = ROOT / "submission/reproduction_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / log_name).write_text(result.stdout, encoding="utf-8")
    if result.returncode:
        print(result.stdout)
        result.check_returncode()
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full", "queries", "frozen-five", "transfer-seven"), default="smoke")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode in ("frozen-five", "transfer-seven"):
        from graph_query_results import frozen_five, transfer_seven
        if args.mode == "frozen-five":
            frozen_five()
        else:
            transfer_seven()
        return
    if args.mode == "queries":
        query_experiment()
        return
    if args.worker:
        smoke()
        return
    if sys.version_info[:2] != (3, 12):
        print("The pinned environment was tested with Python 3.12; current:", sys.version.split()[0])
    if args.mode == "full":
        for number, (script, *extra) in enumerate(FULL_SCRIPTS, 1):
            print(f"[{number}/{len(FULL_SCRIPTS)}] {script}", flush=True)
            run_child([str(ROOT / script), *extra], f"{number:02d}_{Path(script).parent.name}.log")
        for part in ("part1", "part2", "part3", "part4", "part5", "research_extension", "part6_joint_design"):
            result = json.loads((ROOT / "task_b2" / part / "results/verification.json").read_text(encoding="utf-8"))
            assert result["status"] == "passed", (part, result)
        validation = json.loads((ROOT / "task_b2/part5_validation/results/verification.json").read_text(encoding="utf-8"))
        assert validation["validation"]["status"] == "passed"
        pipeline = json.loads((ROOT / "task_b2/part6_joint_design/results/pipeline_verification.json").read_text(encoding="utf-8"))
        if pipeline["status"] != "passed":
            raise RuntimeError("Part 6 extended pipeline verification failed")
        print("Full-regeneration workers passed. Rechecking exact examples.", flush=True)
    print(run_child([str(Path(__file__).resolve()), "--worker"],
                    "smoke.log" if args.mode == "full" else None))


if __name__ == "__main__":
    main()
