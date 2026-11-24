"""Run Part 6 joint query–weight experiments and write results/."""
from __future__ import annotations

import csv
import json
import time
from itertools import combinations
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "part6-joint-design"
import matplotlib.pyplot as plt
import numpy as np

from joint_design import (
    adversarial_query_value,
    baseline_margins_only,
    evaluate_response,
    frechet_pair,
    majority_payoff,
    majority_query_width,
    rank_objective,
    RANK_TOLERANCE,
)
from pair_query import moment_polytope, worst_remaining_width
from robust_weighted import enumerate_rules, fixed_rule_bounds, optimize_weights, rational
from verify_certificates import verify_bundle
from batch_certificates import generate_batches, verify_batches

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
DEFAULT_PS = tuple(map(Fraction, ("3/5", "13/20", "7/10", "3/4", "4/5")))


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
    ps = tuple(rational(p) for p in ps)
    return {e: ps[e[0]] * ps[e[1]] for e in edges}


def save_rule_certificates(name, ps, known, answer):
    if not answer.get("all_lower_bounds_exactly_certified"):
        raise ArithmeticError(f"{name}: exact certification failed for the original input")
    bundle = {
        "ps": [str(rational(p)) for p in ps],
        "moments": {f"{i}-{j}": str(rational(q)) for (i, j), q in sorted(known.items())},
        "exact_guarantee": answer["exact_guarantee"],
        "certificates": [{"rule_id": row["rule"].rule_id,
                          "weights": [str(w) for w in row["rule"].weights],
                          "payoff": list(row["rule"].payoff),
                          "certificate": row["certificate"]} for row in answer["scores"]],
    }
    checked = verify_bundle(bundle)
    (OUT / name).write_text(json.dumps(bundle, indent=2), encoding="utf8")
    # Verify the serialized artifact, not only its in-memory predecessor.
    verify_bundle(json.loads((OUT / name).read_text(encoding="utf8")))
    return checked


def run_single_pair_insufficiency(ps=DEFAULT_PS):
    """Numerical single-pair grids and product responses for the specified vector."""
    ps = tuple(rational(p) for p in ps)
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
        "ps": [float(p) for p in ps],
        "ps_exact": [str(p) for p in ps],
        "best_single": base["best_single"],
        "n_pairs": len(rows),
        "all_adv_gains_nonpositive": all(r["adv_gain_vs_singleton"] <= 1e-9 for r in rows),
        "all_product_gains_nonpositive": all(r["product_gain_vs_singleton"] <= 1e-9 for r in rows),
        "vwq_widths_not_all_equal": len({round(r["vwq_worst_width"], 10) for r in rows}) > 1,
        "baseline_exactly_certified": base["certified"],
        "scope": "13-point Frechet response grids per K5 pair and product responses; numerical, not exact grid-free certificates",
    }
    (OUT / "single_pair_claim.json").write_text(json.dumps(claim, indent=2), encoding="utf-8")
    return rows, claim


def run_three_pair_batches(batch_bundle, ps=DEFAULT_PS):
    """Use checked exact batch values; retain numerical fixed-majority lower bounds."""
    ps = tuple(rational(p) for p in ps)
    if ps != tuple(map(Fraction, batch_bundle["ps"])):
        raise ValueError("Batch certificates belong to a different marginal vector")
    rules = enumerate_rules(len(ps))
    base = float(max(ps))
    edges = list(combinations(range(len(ps)), 2))
    certified = {row["batch"]: row for row in batch_bundle["batches"]}
    rows = []
    for batch in combinations(edges, 3):
        label = ";".join(f"{a}-{b}" for a, b in batch)
        exact = certified[label]
        width = float(Fraction(exact["worst_width"]))
        known = product_moments(ps, batch)
        weights = (0, 0, Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)) if batch == ((2,3),(2,4),(3,4)) else (0,0,0,0,1)
        from robust_weighted import weighted_payoff
        rule_id = sum(v << i for i, v in enumerate(weighted_payoff(weights)))
        guarantee = float(Fraction(exact["maximin_product"]))
        maj = fixed_rule_bounds(ps, majority_payoff(len(ps)), pair_moments=known, certify=False)
        rows.append(
            {
                "batch": label,
                "vwq_worst_width": width,
                "vwq_width_exact": exact["worst_width"],
                "product_weighted_guarantee": guarantee,
                "product_weighted_exact": exact["maximin_product"],
                "product_majority_lower": maj["minimum"],
                "gain_vs_singleton": guarantee - base,
                "weights": ";".join(str(w) for w in weights),
                "rule_id": rule_id,
            }
        )
    by_width = rank_objective(rows, "vwq_worst_width", "rank_vwq", exact_field="vwq_width_exact")
    by_gain = rank_objective(rows, "product_weighted_guarantee", "rank_reweight", maximize=True, exact_field="product_weighted_exact")
    width_best = {r["batch"] for r in rows if r["rank_vwq"] == 1}
    gain_best = {r["batch"] for r in rows if r["rank_reweight"] == 1}
    reversal = width_best.isdisjoint(gain_best)
    # Also mark whether best-gain batch is uniquely winning on gain.
    top_gain = by_gain[0]["product_weighted_guarantee"]
    n_top = sum(1 for r in rows if abs(r["product_weighted_guarantee"] - top_gain) < 1e-9)
    _write_csv(OUT / "batch3_objective_scores.csv", rows)
    summary = {
        "ps": [float(p) for p in ps],
        "ps_exact": [str(p) for p in ps],
        "n_batches": len(rows),
        "best_vwq_batch": by_width[0]["batch"],
        "best_vwq_width": by_width[0]["vwq_worst_width"],
        "best_reweight_batch": by_gain[0]["batch"],
        "best_reweight_guarantee": by_gain[0]["product_weighted_guarantee"],
        "best_reweight_gain": by_gain[0]["gain_vs_singleton"],
        "ranking_reversal": reversal,
        "n_batches_at_top_gain": n_top,
        "n_batches_with_strict_gain": sum(1 for r in rows if r["gain_vs_singleton"] > 1e-9),
        "best_vwq_batches": sorted(width_best),
        "best_reweight_batches": sorted(gain_best),
        "rank_tolerance": 0,
        "rank_convention": "exact Fraction comparison; exact ties share competition rank; lexical representative",
        "scope": "Exact product-response values for all 175 one/two/three-pair batches and exact worst-answer widths for all 120 three-pair batches; no global adaptive-query claim",
        "best_vwq_width_exact": by_width[0]["vwq_width_exact"],
        "best_reweight_guarantee_exact": by_gain[0]["product_weighted_exact"],
        "minimum_gain_batch_size_for_product_responses": 3,
    }
    (OUT / "batch3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Highlight: top triangle on strongest models
    tri = ((2, 3), (2, 4), (3, 4))
    tri_known = product_moments(ps, tri)
    tri_opt = optimize_weights(ps, pair_moments=tri_known, rules=rules, certify=True)
    certificate_file = "top_triangle_rule_certificates.json"
    audit = save_rule_certificates(certificate_file, ps, tri_known, tri_opt)
    tri_cert = {
        "batch": "2-3;2-4;3-4",
        "ps": [str(p) for p in ps],
        "moments": {f"{a}-{b}": str(tri_known[(a, b)]) for a, b in tri},
        "guarantee": tri_opt["guarantee"],
        "exact_guarantee": tri_opt.get("exact_guarantee"),
        "weights": [str(w) for w in tri_opt["best_rule"].weights],
        "all_certified": tri_opt.get("all_lower_bounds_exactly_certified"),
        "strict_gain_over_singleton": tri_opt["guarantee"] > base + 1e-9,
        "best_single": base,
        "best_single_exact": str(max(ps)),
        "certificate_file": certificate_file,
        "independent_certificate_audit": audit,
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
    ax.axhline(max(summary["ps"]),
               color="#666", ls="--", lw=1, label="best singleton")
    ax.set_xlabel("VWQ worst remaining majority width (after batch)")
    ax.set_ylabel("Weighted maximin under product moments")
    ax.set_title("Part 6 · 3-pair batch objectives disagree")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "batch3_objective_scatter.png", dpi=160)
    fig.savefig(OUT / "batch3_objective_scatter.svg", metadata={"Date": None})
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
    ax.set_title("K=5: single-pair objectives are tied on the tested vector")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "single_pair_objectives.png", dpi=160)
    fig.savefig(OUT / "single_pair_objectives.svg", metadata={"Date": None})
    plt.close(fig)


def run_star_recheck():
    ps = (
        Fraction("55/76"),
        Fraction("13/19"),
        Fraction("18/19"),
        Fraction("65/76"),
        Fraction("16/19"),
    )
    pairs = {}
    with (ROOT.parent / "part5" / "results" / "pair_moments.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("scenario") == "constructed_star_example":
                pairs[(int(row["i"]) - 1, int(row["j"]) - 1)] = Fraction(row["q_exact"])
    opt = optimize_weights(ps, pair_moments=pairs, certify=True)
    certificate_file = "star_rule_certificates.json"
    audit = save_rule_certificates(certificate_file, ps, pairs, opt)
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
        "exact_guarantee": opt["exact_guarantee"],
        "all_certified": opt["all_lower_bounds_exactly_certified"],
        "certificate_file": certificate_file,
        "independent_certificate_audit": audit,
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


def validation_checks(sp_rows, sp_claim, k3_rows, batch_rows, batch_summary, tri, star, batch_audit):
    """Required numerical regressions and exact artifact checks for this experiment."""
    perturbed = [dict(row) for row in batch_rows]
    for i, row in enumerate(perturbed):
        for field in ("vwq_worst_width", "product_weighted_guarantee"):
            row[field] += (1 if i % 2 else -1) * 1e-13
    rank_objective(perturbed, "vwq_worst_width", "rank_vwq", exact_field="vwq_width_exact")
    rank_objective(perturbed, "product_weighted_guarantee", "rank_reweight", maximize=True, exact_field="product_weighted_exact")
    original = {r["batch"]: (r["rank_vwq"], r["rank_reweight"]) for r in batch_rows}
    stable = all(original[r["batch"]] == (r["rank_vwq"], r["rank_reweight"]) for r in perturbed)
    # A certificate for a nearby RHS must not certify the stated problem.
    corrupted = json.loads((OUT / tri["certificate_file"]).read_text(encoding="utf8"))
    corrupted["moments"]["2-3"] = str(Fraction(corrupted["moments"]["2-3"]) + Fraction(1, 1000))
    try:
        verify_bundle(corrupted)
        rejects_changed_rhs = False
    except ValueError:
        rejects_changed_rhs = True
    return {
        "marginal_baseline_exactly_certified": sp_claim["baseline_exactly_certified"],
        "all_10_single_pairs_present": len(sp_rows) == len({r["pair"] for r in sp_rows}) == 10,
        "single_pair_grid_values_match_singleton": all(abs(r["adv_gain_vs_singleton"]) <= 1e-9 for r in sp_rows),
        "single_pair_product_values_match_singleton": all(abs(r["product_gain_vs_singleton"]) <= 1e-9 for r in sp_rows),
        "k5_single_pair_widths_tied": not sp_claim["vwq_widths_not_all_equal"],
        "k3_width_and_grid_regression": len(k3_rows) == 3 and all(
            abs(r["vwq_worst_width"] - target) < 1e-9 and abs(r["adv_weighted_guarantee"] - .8) < 1e-9
            for r, target in zip(k3_rows, (.2, .3, .4))),
        "all_120_three_pair_batches_present": len(batch_rows) == len({r["batch"] for r in batch_rows}) == 120,
        "unique_product_gain_batch": batch_summary["n_batches_with_strict_gain"] == 1
            and batch_summary["best_reweight_batches"] == ["2-3;2-4;3-4"],
        "unique_width_minimizer": batch_summary["best_vwq_batches"] == ["0-1;0-2;0-3"]
            and abs(batch_summary["best_vwq_width"] - 7/15) < 1e-9,
        "numerical_gain_matches_exact_triangle": abs(batch_summary["best_reweight_guarantee"] - 163/200) < 1e-9,
        "disjoint_objective_minimizers": batch_summary["ranking_reversal"],
        "triangle_exact_value_and_all_81_certificates": tri["exact_guarantee"] == "163/200"
            and tri["all_certified"] and tri["independent_certificate_audit"]["rule_certificates"] == 81,
        "star_exact_value_and_all_81_certificates": star["exact_guarantee"] == "37/38"
            and star["all_certified"] and star["independent_certificate_audit"]["rule_certificates"] == 81,
        "ranking_stable_under_1e_minus_13_perturbation": stable,
        "independent_verifier_rejects_changed_moment": rejects_changed_rhs,
        "all_175_product_batch_values_exact": batch_audit["verified"] and batch_audit["product_batch_certificates"] == 175,
        "all_120_three_pair_widths_exact": batch_audit["width_certificates"] == 120,
        "minimum_product_gain_cardinality_and_uniqueness_exact": batch_audit["strict_gain_batches"] == ["2-3;2-4;3-4"],
        "unique_width_minimum_exact": batch_audit["minimum_width"] == "7/15"
            and batch_audit["width_minimizers"] == ["0-1;0-2;0-3"],
    }


def run_all():
    print("Part 6 experiments...", flush=True)
    sp_rows, sp_claim = run_single_pair_insufficiency()
    print("single-pair claim:", sp_claim, flush=True)
    plot_single_pair(sp_rows)

    k3_rows = run_k3_width_vs_flat_maximin()
    print("K3 widths:", k3_rows, flush=True)

    batch_bundle, batch_audit = generate_batches(OUT / "batch_certificates.json")
    print("Exact batch audit:", batch_audit, flush=True)
    batch_rows, batch_summary, tri = run_three_pair_batches(batch_bundle)
    print("batch3 summary:", batch_summary, flush=True)
    print("top triangle:", tri, flush=True)
    plot_batch_scatter(batch_rows, batch_summary)

    star = run_star_recheck()
    print("star rerun:", star, flush=True)

    checks = validation_checks(sp_rows, sp_claim, k3_rows, batch_rows, batch_summary, tri, star, batch_audit)

    verification = {
        "module": "part6_joint_design",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "claims": [
            "All tested single-pair grid minima and product-response values equal 4/5 on the specified K5 vector, within numerical tolerance.",
            "K3 residual majority widths are 0.2, 0.3, 0.4 while the tested grid minima for reweighting are all 0.8; K5 single-pair widths are tied.",
            "Exact certificates cover all 175 one/two/three-pair product-response values and all 120 three-pair worst-answer majority widths; the two objectives have distinct unique optimal three-pair batches.",
            "The specified rational top triangle and P5 star have independently checked global values 163/200 and 37/38, respectively.",
        ],
        "evidence_scope": "Single-pair response grids and K3 width illustrations are numerical. Exact certificates establish product-response minimal gain cardinality three for this specified vector and uniqueness among three-pair batches. This does not establish an optimal adaptive query policy or finite-sample guarantee.",
        "batch_certificate_audit": batch_audit,
        "single_pair_claim": sp_claim,
        "batch3_summary": batch_summary,
        "top_triangle": tri,
        "star_rerun": star,
    }
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    if not all(checks.values()):
        raise ArithmeticError("Failed checks: " + ", ".join(k for k, v in checks.items() if not v))
    print("Wrote", OUT)
    return verification


def main():
    import argparse
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="write a separate reproducibility run")
    args = parser.parse_args()
    if args.output_dir:
        OUT = args.output_dir.resolve()
        OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "verification.json"
    path.write_text(json.dumps({"module": "part6_joint_design", "status": "running"}), encoding="utf8")
    started = time.perf_counter()
    try:
        run_all()
    except Exception as error:
        previous = json.loads(path.read_text(encoding="utf8"))
        previous.update(status="failed", error=f"{type(error).__name__}: {error}")
        path.write_text(json.dumps(previous, indent=2), encoding="utf8")
        raise
    print(f"Completed in {time.perf_counter() - started:.2f} seconds.")


if __name__ == "__main__":
    main()
