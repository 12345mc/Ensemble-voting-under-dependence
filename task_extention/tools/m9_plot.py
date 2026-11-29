"""Render paired mean-query differences from an already exported M9 report."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EXTENSION = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    target = args.figure.resolve()
    if not target.is_relative_to(EXTENSION) or target.suffix not in {".pdf", ".png", ".svg"}:
        parser.error("Figure must be PDF, PNG, or SVG inside task_extention")
    data = json.loads(args.report.read_bytes())
    rows = []
    for name, case in data["cases"].items():
        for contrast, record in sorted(case["comparisons"].items()):
            if "ci95" in record:
                value = float(Fraction(record["mean_cost_difference"]))
                rows.append((f"{name.split(':')[-1]}  {contrast.replace('_minus_', ' − ')}",
                             value, record["ci95"]))
    if not rows:
        parser.error("Report does not contain completed paired comparisons with intervals")
    figure, axis = plt.subplots(figsize=(8, max(3, 0.32 * len(rows) + 1.2)), layout="constrained")
    axis.axvline(0, color="0.35", linestyle="--", linewidth=1)
    for row, (_, value, (lower, upper)) in enumerate(rows):
        axis.hlines(row, lower, upper, color="#24557a", linewidth=1.4)
        axis.plot(value, row, "o", color="#24557a", markersize=5)
    axis.set_yticks(range(len(rows)), [label for label, *_ in rows])
    axis.invert_yaxis()
    axis.set_xlabel("Paired mean difference in certified queries (95% profile bootstrap interval)")
    axis.spines[["top", "right", "left"]].set_visible(False)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180)


if __name__ == "__main__":
    main()
