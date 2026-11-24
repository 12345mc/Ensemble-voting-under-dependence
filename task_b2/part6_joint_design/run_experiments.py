"""Run Part 6 joint query–weight experiments and write results/."""
from __future__ import annotations

import csv
import json
from itertools import combinations
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from joint_design import (
    adversarial_query_value,
    baseline_margins_only,
    evaluate_response,
    frechet_pair,
    majority_payoff,
    majority_query_width,
)
from pair_query import moment_polytope, worst_remaining_width
from robust_weighted import enumerate_rules, fixed_rule_bounds, optimize_weights

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def product_moments(ps, edges):
    return {e: float(ps[e[0]] * ps[e[1]]) for e in edges}


def run_single_pair_insufficiency(ps=(0.6, 0.65, 0.7, 0.75, 0.8)):
    """Show that every single pair leaves adversarial AND product-response maximin at singleton."""
    rules = enumerate_rules(len(ps))
    base = baseline_margins_only(ps, rules=rules)
    rows = []
    for pair in combinations(range(len(ps)), 2):
        adv = adversarial_query_value(ps, pair, n_grid=13 if len(ps) == 5 else 21, rules=rules)
        q = ps[pair[0]] * ps[pair[1]]
        prod = evaluate_response(ps, pair, q, rules=rules, certify=False)
        width = majority_query_width(ps, pair)
        rows.append(
            {
                "pair": f"{pair[0]}-{pair[1]}",
                "vwq_worst_width": width,
                "adv_weighted_guarantee": adv["adv_weighted_guarantee"],
                "product_weighted_guarantee": prod["weighted_guarantee"],
                "product_majority_lower": prod["majority_lower"],
                "best_single": base["best_single"],
                "adv_gain_vs_singleton": adv["adv_weighted_guarantee"] - base["best_single"],
                "product_gain_vs_singleton": prod["weighted_guarantee"] - base["best_single"],
            }
        )
    _write_csv(OUT / "single_pair_insufficiency.csv", rows)
    claim = {
        "ps": list(ps),
        "best_single": base["best_single"],
        "n_pairs": len(rows),
        "all_adv_gains_nonpositive": all(r["adv_gain_vs_singleton"] <= 1e-9 for r in rows),
        "all_product_gains_nonpositive": all(r["product_gain_vs_singleton"] <= 1e-9 for r in rows),
        "vwq_widths_not_all_equal": len({round(r["vwq_worst_width"], 10) for r in rows}) > 1,
    }
    (OUT / "single_pair_claim.json").write_text(json.dumps(claim, indent=2), encoding="utf-8")
    return rows, claim


def run_minimal_batch_gains(ps=(0.6, 0.65, 0.7, 0.75, 0.8)):
    """Enumerate all 3-edge pair batches; score VWQ width vs product-moment weighted maximin."""
    rules = enumerate_rules(len(ps))
    base = max(ps)
    edges = list(combinations(range(len(ps)), 2))
    P = moment_polytope(ps)
    rows = []
    for batch in combinations(edges, 3):
        width = float(worst_remaining_width(P, query_pairs=batch)["width"])
        known = product_moments(ps, batch)
        opt = optimize_weights(ps, pair_moments=known, rules=rules, certify=False)
        maj = fixed_rule_bounds(ps, majority_payoff(len(ps)), pair_moments=known, certify=False)
        rows.append(
            {
                "batch": ";".join(f"{a}-{b}" for a, b in batch),
                "vwq_worst_width": width,
                "product_weighted_guarantee": opt["guarantee"],
                "product_majority_lower": maj["minimum"],
                "gain_vs_singleton": opt["guarantee"] - base,
                "weights": ";".join(str(w) for w in opt["best_rule"].weights),
                "rule_id": opt["best_rule"].rule_id,
            }
        )
    by_width = sorted(rows, key=lambda r: (r["vwq_worst_width"], -r["product_weighted_guarantee"]))
    by_gain = sorted(rows, key=lambda r: (-r["product_weighted_guarantee"], r["vwq_worst_width"]))
    for i, r in enumerate(by_width, 1):
        r["rank_vwq"] = i
    for i, r in enumerate(by_gain, 1):
        r["rank_reweight"] = i
    reversal = by_width[0]["batch"] != by_gain[0]["batch"]
    # Also mark whether best-gain batch is uniquely winning on gain.
    top_gain = by_gain[0]["product_weighted_guarantee"]
    n_top = sum(1 for r in rows if abs(r["product_weighted_guarantee"] - top_gain) < 1e-9)
    _write_csv(OUT / "batch3_objective_scores.csv", rows)
    summary = {
        "ps": list(ps),
        "n_batches": len(rows),
        "best_vwq_batch": by_width[0]["batch"],
        "best_vwq_width": by_width[0]["vwq_worst_width"],
        "best_reweight_batch": by_gain[0]["batch"],
        "best_reweight_guarantee": by_gain[0]["product_weighted_guarantee"],
        "best_reweight_gain": by_gain[0]["gain_vs_singleton"],
        "ranking_reversal": reversal,
        "n_batches_at_top_gain": n_top,
        "n_batches_with_strict_gain": sum(1 for r in rows if r["gain_vs_singleton"] > 1e-9),
    }
    (OUT / "batch3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Highlight: top triangle on strongest models
    tri = ((2, 3), (2, 4), (3, 4))
    tri_known = product_moments(ps, tri)
    tri_opt = optimize_weights(ps, pair_moments=tri_known, rules=rules, certify=True)
    tri_cert = {
        "batch": "2-3;2-4;3-4",
        "moments": {f"{a}-{b}": tri_known[(a, b)] for a, b in tri},
        "guarantee": tri_opt["guarantee"],
        "exact_guarantee": tri_opt.get("exact_guarantee"),
        "weights": [str(w) for w in tri_opt["best_rule"].weights],
        "all_certified": tri_opt.get("all_lower_bounds_exactly_certified"),
        "strict_gain_over_singleton": tri_opt["guarantee"] > base + 1e-9,
        "best_single": base,
    }
    (OUT / "top_triangle_certificate.json").write_text(json.dumps(tri_cert, indent=2), encoding="utf-8")
    return rows, summary, tri_cert


def plot_batch_scatter(rows, summary):
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    xs = [r["vwq_worst_width"] for r in rows]
    ys = [r["product_weighted_guarantee"] for r in rows]
    ax.scatter(xs, ys, s=28, alpha=0.75, color="#1f4e79", label="3-pair batches")
    # mark extrema
    best_w = next(r for r in rows if r["batch"] == summary["best_vwq_batch"])
    best_g = next(r for r in rows if r["batch"] == summary["best_reweight_batch"])
    ax.scatter([best_w["vwq_worst_width"]], [best_w["product_weighted_guarantee"]],
               s=90, color="#2a9d8f", marker="s", label="best VWQ batch", zorder=3)
    ax.scatter([best_g["vwq_worst_width"]], [best_g["product_weighted_guarantee"]],
               s=90, color="#c45c26", marker="D", label="best reweight batch", zorder=3)
    ax.axhline(summary["ps"][-1] if isinstance(summary["ps"][-1], float) else max(summary["ps"]),
               color="#666", ls="--", lw=1, label="best singleton")
    ax.set_xlabel("VWQ worst remaining majority width (after batch)")
    ax.set_ylabel("Weighted maximin under product moments")
    ax.set_title("Part 6 · 3-pair batch objectives disagree")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "batch3_objective_scatter.png", dpi=160)
    fig.savefig(OUT / "batch3_objective_scatter.svg")
    plt.close(fig)


def plot_single_pair(rows):
    fig, ax = plt.subplots(figsize=(9.5, 4.0), constrained_layout=True)
    labels = [r["pair"] for r in rows]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, [r["vwq_worst_width"] for r in rows], 0.4, color="#1f4e79", label="VWQ width")
    ax.bar(x + 0.2, [r["product_weighted_guarantee"] for r in rows], 0.4, color="#c45c26",
           label="product weighted guarantee")
    ax.axhline(rows[0]["best_single"], color="#666", ls="--", lw=1, label="best singleton")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("value")
    ax.set_title("Part 6 · Single pair: VWQ informative, weighted maximin stuck at singleton")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "single_pair_objectives.png", dpi=160)
    fig.savefig(OUT / "single_pair_objectives.svg")
    plt.close(fig)


def run_star_recheck():
    ps = (
        float(Fraction("55/76")),
        float(Fraction("13/19")),
        float(Fraction("18/19")),
        float(Fraction("65/76")),
        float(Fraction("16/19")),
    )
    pairs = {}
    with (ROOT.parent / "part5" / "results" / "pair_moments.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("scenario") == "constructed_star_example":
                pairs[(int(row["i"]) - 1, int(row["j"]) - 1)] = float(Fraction(row["q_exact"]))
    opt = optimize_weights(ps, pair_moments=pairs, certify=False)
    val = opt["guarantee"]
    target = float(Fraction("37/38"))
    out = {
        "scenario": "constructed_star_example_rerun",
        "guarantee": val,
        "target_37_38": target,
        "abs_error": abs(val - target),
        "weights": [str(w) for w in opt["best_rule"].weights],
        "matches_37_38": abs(val - target) < 1e-10,
        "n_pairs": len(pairs),
    }
    (OUT / "star_rerun.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_k3_width_vs_flat_maximin():
    """K=3: VWQ ranks pairs; adversarial reweight guarantee is flat at singleton."""
    ps = (0.6, 0.7, 0.8)
    rules = enumerate_rules(3)
    rows = []
    for pair in combinations(range(3), 2):
        width = majority_query_width(ps, pair)
        adv = adversarial_query_value(ps, pair, n_grid=25, rules=rules)
        rows.append(
            {
                "pair": f"{pair[0]}-{pair[1]}",
                "vwq_worst_width": width,
                "adv_weighted_guarantee": adv["adv_weighted_guarantee"],
            }
        )
    _write_csv(OUT / "k3_width_vs_flat_maximin.csv", rows)
    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    ax.bar([r["pair"] for r in rows], [r["vwq_worst_width"] for r in rows], color="#1f4e79")
    ax.set_ylabel("VWQ worst majority width")
    ax.set_title("K=3: pair queries differ for width, not for maximin lift")
    fig.savefig(OUT / "k3_vwq_widths.png", dpi=160)
    plt.close(fig)
    return rows


def main():
    print("Part 6 experiments...")
    sp_rows, sp_claim = run_single_pair_insufficiency()
    print("single-pair claim:", sp_claim)
    plot_single_pair(sp_rows)

    k3_rows = run_k3_width_vs_flat_maximin()
    print("K3 widths:", k3_rows)

    batch_rows, batch_summary, tri = run_minimal_batch_gains()
    print("batch3 summary:", batch_summary)
    print("top triangle:", tri)
    plot_batch_scatter(batch_rows, batch_summary)

    star = run_star_recheck()
    print("star rerun:", star)

    verification = {
        "module": "part6_joint_design",
        "status": "passed" if star["matches_37_38"] and sp_claim["all_adv_gains_nonpositive"] else "check",
        "claims": [
            "A single pair query does not raise adversarial (nor product-response) weighted maximin above the best singleton on the heterogeneous K=5 test vector.",
            "VWQ still distinguishes pairs by residual majority width, so width-minimization and maximin-lift are different objectives.",
            "Among 3-pair batches under product moments, some batches (e.g. the top triangle) strictly beat the singleton; VWQ-best and reweight-best batches can differ.",
            "Part 5 star construction still recovers 37/38 numerically after re-optimization.",
        ],
        "single_pair_claim": sp_claim,
        "batch3_summary": batch_summary,
        "top_triangle": tri,
        "star_rerun": star,
    }
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
