"""Part 6 experimental pipeline (no report packaging).

Stages
------
A. Single-pair insufficiency across scenarios
B. Budget sweep: batch size b=1..Bmax under product moments
C. Full enumeration of size-3 batches + VWQ vs reweight ranking
D. Lambda sweep on the top triangle (independence → comonotone)
E. Exact certificates for all batches with strict gain
F. Star regression check

Run:  python task_b2/part6_joint_design/pipeline.py
"""
from __future__ import annotations

import csv
import json
import time
from fractions import Fraction
from itertools import combinations
from pathlib import Path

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

SCENARIOS = {
    "het_linear": (Fraction("3/5"), Fraction("13/20"), Fraction("7/10"), Fraction("3/4"), Fraction("4/5")),
    "het_spread": (Fraction("11/20"), Fraction("13/20"), Fraction("7/10"), Fraction("4/5"), Fraction("9/10")),
    "near_equal": (Fraction("17/25"), Fraction("7/10"), Fraction("18/25"), Fraction("37/50"), Fraction("19/25")),
}


def _f(ps):
    return tuple(float(x) for x in ps)


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _pair_str(batch):
    return ";".join(f"{a}-{b}" for a, b in batch)


def product_q(ps, edge):
    return ps[edge[0]] * ps[edge[1]]


def lambda_q(ps, edge, lam: Fraction):
    """Convex path from product moments (lam=0) to upper Frechet (lam=1)."""
    i, j = edge
    indep = ps[i] * ps[j]
    hi = min(ps[i], ps[j])
    return (1 - lam) * indep + lam * hi


def stage_A_single_pair():
    print("=== Stage A: single-pair insufficiency ===")
    rows = []
    claims = {}
    for name, ps in SCENARIOS.items():
        ps_f = _f(ps)
        rules = enumerate_rules(len(ps_f))
        base = float(max(ps))
        scene_rows = []
        for edge in combinations(range(len(ps_f)), 2):
            width = majority_query_width(ps_f, edge)
            adv = adversarial_query_value(ps_f, edge, n_grid=11, rules=rules)
            prod = evaluate_response(ps_f, edge, float(product_q(ps, edge)), rules=rules)
            row = {
                "scenario": name,
                "pair": f"{edge[0]}-{edge[1]}",
                "vwq_width": width,
                "adv_guarantee": adv["adv_weighted_guarantee"],
                "product_guarantee": prod["weighted_guarantee"],
                "best_single": base,
                "adv_gain": adv["adv_weighted_guarantee"] - base,
                "product_gain": prod["weighted_guarantee"] - base,
            }
            rows.append(row)
            scene_rows.append(row)
        claims[name] = {
            "best_single": str(max(ps)),
            "all_adv_nonpositive": all(r["adv_gain"] <= 1e-9 for r in scene_rows),
            "all_product_nonpositive": all(r["product_gain"] <= 1e-9 for r in scene_rows),
            "vwq_widths_vary": len({round(r["vwq_width"], 10) for r in scene_rows}) > 1,
        }
        print(f"  {name}: {claims[name]}")
    _write_csv(OUT / "pipeline_A_single_pair.csv", rows)
    (OUT / "pipeline_A_claims.json").write_text(json.dumps(claims, indent=2), encoding="utf-8")
    return claims


def stage_B_budget_sweep(scenario="het_linear", bmax=4):
    """For each budget b, evaluate all batches under product moments (gain vs singleton)."""
    print(f"=== Stage B: budget sweep on {scenario}, b=1..{bmax} ===")
    ps = SCENARIOS[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    base = float(max(ps))
    edges = list(combinations(range(len(ps_f)), 2))
    P = moment_polytope(ps_f)
    rows = []
    summary = []
    for b in range(1, bmax + 1):
        t0 = time.time()
        best_gain = -1.0
        best_batch = None
        best_vwq = None
        n_gain = 0
        n_batches = 0
        # For b>=4, C(10,4)=210 is OK; still enumerate.
        for batch in combinations(edges, b):
            n_batches += 1
            known = {e: float(product_q(ps, e)) for e in batch}
            opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=False)
            gain = opt["guarantee"] - base
            width = float(worst_remaining_width(P, query_pairs=batch)["width"])
            if gain > 1e-9:
                n_gain += 1
            if gain > best_gain + 1e-12 or (
                abs(gain - best_gain) <= 1e-12 and (best_vwq is None or width < best_vwq)
            ):
                best_gain = gain
                best_batch = batch
                best_vwq = width
            rows.append(
                {
                    "scenario": scenario,
                    "budget": b,
                    "batch": _pair_str(batch),
                    "product_guarantee": opt["guarantee"],
                    "gain_vs_singleton": gain,
                    "vwq_width": width,
                    "weights": ";".join(str(w) for w in opt["best_rule"].weights),
                }
            )
        summary.append(
            {
                "scenario": scenario,
                "budget": b,
                "n_batches": n_batches,
                "n_with_strict_gain": n_gain,
                "best_gain": best_gain,
                "best_batch": _pair_str(best_batch) if best_batch else None,
                "best_batch_vwq_width": best_vwq,
                "seconds": round(time.time() - t0, 2),
            }
        )
        print(f"  b={b}: n={n_batches}, gains={n_gain}, best_gain={best_gain:.6f}, "
              f"batch={_pair_str(best_batch)}, t={summary[-1]['seconds']}s")
    _write_csv(OUT / "pipeline_B_budget_batches.csv", rows)
    _write_csv(OUT / "pipeline_B_budget_summary.csv", summary)
    (OUT / "pipeline_B_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def stage_C_ranking(scenario="het_linear", budget=3):
    print(f"=== Stage C: ranking reversal budget={budget} on {scenario} ===")
    ps = SCENARIOS[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    base = float(max(ps))
    edges = list(combinations(range(len(ps_f)), 2))
    P = moment_polytope(ps_f)
    rows = []
    for batch in combinations(edges, budget):
        known = {e: float(product_q(ps, e)) for e in batch}
        opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=False)
        width = float(worst_remaining_width(P, query_pairs=batch)["width"])
        rows.append(
            {
                "batch": _pair_str(batch),
                "vwq_width": width,
                "product_guarantee": opt["guarantee"],
                "gain": opt["guarantee"] - base,
                "weights": ";".join(str(w) for w in opt["best_rule"].weights),
            }
        )
    by_w = sorted(rows, key=lambda r: (r["vwq_width"], -r["product_guarantee"]))
    by_g = sorted(rows, key=lambda r: (-r["product_guarantee"], r["vwq_width"]))
    for i, r in enumerate(by_w, 1):
        r["rank_vwq"] = i
    for i, r in enumerate(by_g, 1):
        r["rank_reweight"] = i
    summary = {
        "scenario": scenario,
        "budget": budget,
        "best_vwq": by_w[0]["batch"],
        "best_reweight": by_g[0]["batch"],
        "ranking_reversal": by_w[0]["batch"] != by_g[0]["batch"],
        "best_gain": by_g[0]["gain"],
        "n_strict_gain": sum(1 for r in rows if r["gain"] > 1e-9),
    }
    _write_csv(OUT / f"pipeline_C_rank_b{budget}_{scenario}.csv", rows)
    (OUT / f"pipeline_C_summary_b{budget}_{scenario}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(" ", summary)
    return summary


def stage_D_lambda_triangle(scenario="het_linear"):
    """Sweep lam in [0,1] on the top triangle; record weighted maximin."""
    print(f"=== Stage D: lambda sweep on top triangle ({scenario}) ===")
    ps = SCENARIOS[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    # top-3 models by accuracy: last three indices
    k = len(ps)
    tri = tuple(combinations(range(k - 3, k), 2))
    base = float(max(ps))
    rows = []
    for lam_num in range(0, 11):
        lam = Fraction(lam_num, 10)
        known = {e: float(lambda_q(ps, e, lam)) for e in tri}
        opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=False)
        maj = fixed_rule_bounds(ps_f, majority_payoff(k), pair_moments=known, certify=False)
        rows.append(
            {
                "lambda": float(lam),
                "lambda_exact": str(lam),
                "guarantee": opt["guarantee"],
                "gain": opt["guarantee"] - base,
                "majority_lower": maj["minimum"],
                "weights": ";".join(str(w) for w in opt["best_rule"].weights),
            }
        )
    _write_csv(OUT / f"pipeline_D_lambda_triangle_{scenario}.csv", rows)
    # exact endpoints
    certs = {}
    for lam, tag in ((Fraction(0), "indep"), (Fraction(1), "comonotone")):
        known = {e: float(lambda_q(ps, e, lam)) for e in tri}
        # Prefer exact Fraction products when lam=0
        if lam == 0:
            known = {e: float(product_q(ps, e)) for e in tri}
        opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=True)
        certs[tag] = {
            "lambda": str(lam),
            "moments": {f"{a}-{b}": str(lambda_q(ps, (a, b), lam)) for a, b in tri},
            "exact_guarantee": opt.get("exact_guarantee"),
            "guarantee": opt["guarantee"],
            "weights": [str(w) for w in opt["best_rule"].weights],
            "all_certified": opt.get("all_lower_bounds_exactly_certified"),
            "best_single": str(max(ps)),
        }
    (OUT / f"pipeline_D_lambda_certs_{scenario}.json").write_text(
        json.dumps(certs, indent=2), encoding="utf-8"
    )
    print("  endpoint certs:", {k: v.get("exact_guarantee") for k, v in certs.items()})
    return rows, certs


def stage_E_certify_gaining_batches(scenario="het_linear", budget=3):
    print(f"=== Stage E: exact certificates for gaining batches ({scenario}, b={budget}) ===")
    ps = SCENARIOS[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    base = max(ps)
    edges = list(combinations(range(len(ps_f)), 2))
    certs = []
    for batch in combinations(edges, budget):
        known_f = {e: float(product_q(ps, e)) for e in batch}
        # quick float screen
        opt_f = optimize_weights(ps_f, pair_moments=known_f, rules=rules, certify=False)
        if opt_f["guarantee"] <= float(base) + 1e-9:
            continue
        opt = optimize_weights(ps_f, pair_moments=known_f, rules=rules, certify=True)
        certs.append(
            {
                "batch": _pair_str(batch),
                "moments": {f"{a}-{b}": str(product_q(ps, (a, b))) for a, b in batch},
                "exact_guarantee": opt.get("exact_guarantee"),
                "guarantee": opt["guarantee"],
                "best_single": str(base),
                "weights": [str(w) for w in opt["best_rule"].weights],
                "all_certified": opt.get("all_lower_bounds_exactly_certified"),
                "strict_gain": (
                    opt.get("exact_guarantee") is not None
                    and Fraction(opt["exact_guarantee"]) > base
                ),
            }
        )
        print("  gain batch", certs[-1]["batch"], certs[-1]["exact_guarantee"], certs[-1]["strict_gain"])
    (OUT / f"pipeline_E_gain_certs_b{budget}_{scenario}.json").write_text(
        json.dumps(certs, indent=2), encoding="utf-8"
    )
    return certs


def stage_F_star_regression():
    print("=== Stage F: star regression ===")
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
    target = float(Fraction("37/38"))
    out = {
        "guarantee": opt["guarantee"],
        "abs_error": abs(opt["guarantee"] - target),
        "matches_37_38": abs(opt["guarantee"] - target) < 1e-10,
        "weights": [str(w) for w in opt["best_rule"].weights],
    }
    (OUT / "pipeline_F_star.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(" ", out)
    return out


def plot_budget_and_lambda():
    import matplotlib.pyplot as plt

    # Budget summary
    summary = json.loads((OUT / "pipeline_B_summary.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
    bs = [r["budget"] for r in summary]
    ax.plot(bs, [r["best_gain"] for r in summary], "o-", color="#c45c26", label="best gain vs singleton")
    ax.bar(bs, [r["n_with_strict_gain"] / max(r["n_batches"], 1) for r in summary],
           alpha=0.25, color="#1f4e79", label="fraction batches with gain")
    ax.set_xlabel("query budget (#pairs)")
    ax.set_ylabel("gain / fraction")
    ax.set_title("Part 6 pipeline · budget sweep (product moments)")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "pipeline_B_budget_sweep.png", dpi=160)
    plt.close(fig)

    # Lambda sweep
    rows = list(csv.DictReader((OUT / "pipeline_D_lambda_triangle_het_linear.csv").open(encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
    xs = [float(r["lambda"]) for r in rows]
    ax.plot(xs, [float(r["guarantee"]) for r in rows], "o-", color="#c45c26", label="weighted maximin")
    ax.plot(xs, [float(r["majority_lower"]) for r in rows], "s--", color="#1f4e79", label="majority LB")
    ax.axhline(float(max(SCENARIOS["het_linear"])), color="#666", ls=":", label="best singleton")
    ax.set_xlabel("λ (0=product, 1=upper Frechet)")
    ax.set_ylabel("accuracy")
    ax.set_title("Part 6 pipeline · top-triangle λ sweep")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "pipeline_D_lambda_triangle.png", dpi=160)
    plt.close(fig)


def main():
    t0 = time.time()
    A = stage_A_single_pair()
    B = stage_B_budget_sweep("het_linear", bmax=4)
    C3 = stage_C_ranking("het_linear", budget=3)
    C4 = stage_C_ranking("het_linear", budget=4)
    # Also ranking on spread scenario at b=3
    C3b = stage_C_ranking("het_spread", budget=3)
    D_rows, D_certs = stage_D_lambda_triangle("het_linear")
    E3 = stage_E_certify_gaining_batches("het_linear", budget=3)
    E4 = stage_E_certify_gaining_batches("het_linear", budget=4)
    F = stage_F_star_regression()
    plot_budget_and_lambda()

    verification = {
        "module": "part6_joint_design.pipeline",
        "status": "passed" if F["matches_37_38"] and all(v["all_adv_nonpositive"] for v in A.values()) else "check",
        "elapsed_seconds": round(time.time() - t0, 2),
        "stage_A": A,
        "stage_B": B,
        "stage_C": {"het_linear_b3": C3, "het_linear_b4": C4, "het_spread_b3": C3b},
        "stage_D_endpoints": D_certs,
        "stage_E": {"b3_n_certs": len(E3), "b4_n_certs": len(E4), "b3": E3, "b4_preview": E4[:10]},
        "stage_F": F,
    }
    (OUT / "pipeline_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    try:
        from logutil import record_run

        record_run(
            stage="pipeline_A_F",
            command="python task_b2/part6_joint_design/pipeline.py",
            summary={
                "status": verification["status"],
                "elapsed_seconds": verification["elapsed_seconds"],
                "stage_B": B,
                "stage_C": verification["stage_C"],
                "stage_E_counts": {
                    "b3": verification["stage_E"]["b3_n_certs"],
                    "b4": verification["stage_E"]["b4_n_certs"],
                },
                "star_ok": F.get("matches_37_38"),
            },
            note="Stages A–F completed; see EXPERIMENT_LOG.md Step 3.",
        )
    except Exception as exc:  # noqa: BLE001 — logging must not fail the run
        print("logutil warning:", exc)
    print("DONE", verification["status"], "elapsed", verification["elapsed_seconds"], "s")
    print("Artifacts in", OUT)


if __name__ == "__main__":
    main()
