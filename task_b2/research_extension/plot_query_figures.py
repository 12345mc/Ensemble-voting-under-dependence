"""Rebuild the paper's query tree and paired test-set histograms."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from learn_three_model_queries import EDGE_NAMES, EMPTY, MAJORITY, SINGLE, certified_weights, reveal
from verify_three_model_queries import EXAMPLE_MARGINAL_ERRORS, EXAMPLE_PAIR_ERRORS


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "heldout_queries"
INK = "#243543"
BLUE = "#315e78"
TEAL = "#236656"


def accuracy_bounds(history):
    """Exact V and U from the three-model formulas, in units of 1/20."""
    best_error = min(EXAMPLE_MARGINAL_ERRORS)
    pair_sum = sum(d for d in history if d is not None)
    if None not in history:
        value = max(20 - best_error, 20 - pair_sum)
        return value, value
    gap = max(0, best_error - max(pair_sum, sum(EXAMPLE_MARGINAL_ERRORS) - 20))
    return 20 - best_error, 20 - best_error + gap


def draw_tree_node(ax, x, y, history, action=None):
    v, u = accuracy_bounds(history)
    vote = certified_weights(history)
    if (action is None) != (vote is not None) or (v == u) != (vote is not None):
        raise ValueError(f"Displayed action disagrees with the certificate at {history}")
    if vote is None:
        label, edge, fill = f"Query {EDGE_NAMES[action]}", BLUE, "#eff4f7"
    else:
        label = {SINGLE: "Use model 1", MAJORITY: "Use majority"}[vote]
        edge, fill = TEAL, "#eaf3ee"
    box = FancyBboxPatch((x - 34, y - 11.5), 68, 23, boxstyle="round,pad=0,rounding_size=2",
                         facecolor=fill, edgecolor=edge, linewidth=0.75)
    ax.add_patch(box)
    ax.text(x, y + 3.8, label, ha="center", va="center", fontsize=9, fontweight="bold", color=edge)
    ax.text(x, y - 5, f"({v / 20:.2f}, {u / 20:.2f})", ha="center", va="center", fontsize=8.5)


def query_tree(path):
    fig = plt.figure(figsize=(5.5, 1.48))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 396), ylim=(0, 106.56))
    ax.set_axis_off()
    xs = (36, 141, 248, 360)
    ys = (78, 46, 14)
    for x, label in zip(xs, ("Start", "After 1 query", "After 2 queries", "After 3 queries")):
        ax.text(x, 100, label, ha="center", va="center", fontsize=8, color=INK)
    draw_tree_node(ax, xs[0], ys[1], EMPTY, action=0)
    split = xs[0] + 40
    ax.plot([xs[0] + 34, split], [ys[1], ys[1]], color=INK, lw=0.8)
    ax.plot([split, split], [ys[-1], ys[0]], color=INK, lw=0.8)

    # An optimal tree on the three-point prior. Certificates still use every feasible completion.
    orders = ((0, 1), (0, 2), (0, 1, 2))
    for row, order, y in zip(EXAMPLE_PAIR_ERRORS, orders, ys, strict=True):
        history = EMPTY
        for depth, edge in enumerate(order, start=1):
            reply = row[edge]
            history = reveal(history, edge, reply)
            left = split if depth == 1 else xs[depth - 1] + 34
            right = xs[depth] - 34
            ax.annotate("", xy=(right - 0.6, y), xytext=(left, y),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8,
                                        shrinkA=0, shrinkB=0, mutation_scale=6))
            reply_label = f"{reply / 20:.2f}" if reply else "0"
            ax.text((left + right) / 2, y + 2.2, reply_label, ha="center", va="bottom", fontsize=8.5)
            next_edge = order[depth] if depth < len(order) else None
            draw_tree_node(ax, xs[depth], y, history, action=next_edge)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def task_savings(rows):
    savings = {}
    for row in rows:
        costs = row["costs"]
        delta = costs["Fixed (train)"] - costs["Neighbor"]
        if delta != int(delta) or row["id"] in savings:
            raise ValueError(f"Expected one integer cost difference for task {row['id']}")
        savings[row["id"]] = int(delta)
    return savings


def paired_savings(path):
    def test_rows(source):
        return json.loads(source.read_text(encoding="utf-8"))["by_task"]

    familiar = task_savings(test_rows(RESULTS / "results.json"))
    held_out = task_savings(row for fold in range(1, 5)
                            for row in test_rows(RESULTS / "leave_family_out" / f"F{fold}" / "results.json"))
    if len(familiar) != 64 or familiar.keys() != held_out.keys():
        raise ValueError("The protocols must use the same 64 test inputs")
    counts = [Counter(familiar.values()), Counter(held_out.values())]
    bins = range(min(min(c) for c in counts), max(max(c) for c in counts) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.60), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.82, bottom=.28, wspace=.17)
    for ax, panel, freq in zip(axes, ("Familiar families", "Held-out family"), counts):
        heights = [freq[b] for b in bins]
        colors = ["#a55d3b" if b < 0 else "#838b90" if b == 0 else BLUE for b in bins]
        bars = ax.bar(bins, heights, width=.70, color=colors, zorder=3)
        ax.bar_label(bars, labels=[str(n) if n else "" for n in heights], padding=1, fontsize=8)
        ax.set_title(panel, fontsize=9.5, fontweight="bold", pad=3)
        ax.set_xticks(list(bins), [f"+{b}" if b > 0 else str(b).replace("-", "−") for b in bins])
        ax.set_xlim(min(bins) - .6, max(bins) + .6)
        ax.set_ylim(0, max(max(c.values()) for c in counts) * 1.20)
        ax.set_yticks([0, 20, 40])
        ax.grid(axis="y", color="#dedfe0", lw=.55, zorder=0)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#858a8e")
        ax.tick_params(length=0, pad=3, labelsize=8)
    axes[0].set_ylabel("Tasks", fontsize=9)
    fig.supxlabel("Queries saved per task  (fixed order minus neighbor)", y=.015, fontsize=9)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "STIXGeneral", "pdf.fonttype": 42, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK}):
        query_tree(args.output_dir / "three_model_query_tree.pdf")
        paired_savings(args.output_dir / "paired_query_savings.pdf")


if __name__ == "__main__":
    main()
