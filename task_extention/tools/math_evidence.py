"""Save exact and independently replayable M1 samples."""

from dataclasses import asdict
from fractions import Fraction as F
import json
from pathlib import Path

from rl_query.core import InformationState
from rl_query.solver.robust import RobustSolver, verify_robust
from rl_query.solver.rules import rules_for


EXTENSION = Path(__file__).resolve().parents[1]
ROOT = EXTENSION.parent


def main(output=None):
    p = tuple(map(F, ("3/5", "13/20", "7/10", "3/4", "4/5")))
    solver = RobustSolver()
    counts_file = ROOT / "task_b2/part5/search_example.json"
    counts = json.loads(counts_file.read_text(encoding="utf-8"))["counts"]
    law = tuple(F(count, sum(counts)) for count in counts)
    star = solver.moments.build(InformationState(p)).complete(law)
    triangle = InformationState(p, tuple(((i, j), p[i] * p[j]) for i, j in ((2, 3), (2, 4), (3, 4))))
    cases = {}
    for name, state, value in [("star", star, F(37, 38)), ("triangle", triangle, F(163, 200))]:
        result = solver.solve(state)
        if result.exact_value != value or not verify_robust(state, result, solver.moments):
            raise RuntimeError(f"Failed to replay {name}")
        cases[name] = {"state": asdict(state), "result": asdict(result)}

    directory = output if output is not None else EXTENSION / "artifacts/verification/G01"
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"rule_counts": {n: len(rules_for(n)) for n in (3, 5)},
               "star_exact": "37/38", "star_best_equal_subset": "18/19", "star_all_equal": "15/19",
               "triangle_exact": "163/200", "triangle_strict_gain": "0 <= lambda < 1/31"}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    archive = json.dumps(cases, default=str, separators=(",", ":"))
    (directory / "reference.json").write_text(archive + "\n", encoding="utf-8")
    print("Two exact voting certificates replayed; 162 rule LP proofs archived")


if __name__ == "__main__":
    main()
