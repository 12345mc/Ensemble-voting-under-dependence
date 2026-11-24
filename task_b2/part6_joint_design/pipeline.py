"""Reproduce and independently certify all six extended Part 6 stages.

Run: python task_b2/part6_joint_design/pipeline.py [--output-dir PATH]
All probabilities stay rational through certification. Any stage or certificate
failure writes status=failed and exits unsuccessfully. Runtime is console-only.
"""
from __future__ import annotations
import argparse
import csv
import json
import time
from fractions import Fraction as F
from pathlib import Path

from joint_design import majority_payoff, rank_objective
from pair_query import moment_polytope, worst_remaining_width
from robust_weighted import enumerate_rules, optimize_weights
from batch_certificates import generate_batches, verify_batches
from pipeline_certificates import generate_pipeline, verify_pipeline
from verify_certificates import require, verify_bundle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SCENARIOS = {
    "het_linear": tuple(map(F, ("3/5", "13/20", "7/10", "3/4", "4/5"))),
    "het_spread": tuple(map(F, ("11/20", "13/20", "7/10", "4/5", "9/10"))),
    "near_equal": tuple(map(F, ("17/25", "7/10", "18/25", "37/50", "19/25"))),
}
TRIANGLE = ((2, 3), (2, 4), (3, 4))
_OPT_CACHE = {}


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_batch(name):
    return tuple(tuple(map(int, edge.split("-"))) for edge in name.split(";"))


def product_q(ps, edge):
    return ps[edge[0]] * ps[edge[1]]


def lambda_q(ps, edge, lam):
    i, j = edge
    return (1-lam)*ps[i]*ps[j] + lam*min(ps[i], ps[j])


def certified_optimum(ps, known):
    """Verify all 81 inner LPs with a separate Fraction implementation."""
    key = (ps, tuple(sorted(known.items())))
    if key not in _OPT_CACHE:
        answer = optimize_weights(ps, pair_moments=known, rules=enumerate_rules(5), certify=True)
        require(answer.get("all_lower_bounds_exactly_certified"), "incomplete exact rule certificates")
        bundle = {
            "ps": list(map(str, ps)),
            "moments": {f"{i}-{j}": str(q) for (i, j), q in sorted(known.items())},
            "exact_guarantee": answer["exact_guarantee"],
            "certificates": [{"rule_id": r["rule"].rule_id,
                              "weights": list(map(str, r["rule"].weights)),
                              "payoff": list(r["rule"].payoff), "certificate": r["certificate"]}
                             for r in answer["scores"]],
        }
        _OPT_CACHE[key] = answer, bundle, verify_bundle(bundle)
    return _OPT_CACHE[key]


def save_rule_archive(name, bundles):
    write_json(name, bundles)
    return {key: verify_bundle(bundle) for key, bundle in
            json.loads((OUT / name).read_text(encoding="utf-8")).items()}


def make_catalog(base_bundle, extended_bundle):
    catalog = {("het_linear", size): [] for size in (1, 2, 3)}
    for row in base_bundle["batches"]:
        catalog[("het_linear", len(parse_batch(row["batch"])))].append(dict(row))
    for group in extended_bundle["groups"].values():
        key = (group["scenario"], group["batch_size"])
        # Linear one-pair values occur in both archives; retain one copy.
        if key not in catalog:
            catalog[key] = [dict(row) for row in group["batches"]]
    for (scenario, size), rows in catalog.items():
        ps = SCENARIOS[scenario]
        polytope = moment_polytope(tuple(map(float, ps)))
        for row in rows:
            value = F(row["maximin_product"])
            if "weights" not in row:
                row["weights"] = (["0", "0", "1/3", "1/3", "1/3"]
                                  if value > max(ps) else ["0", "0", "0", "0", "1"])
            if "worst_width" in row:
                row["width"] = float(F(row["worst_width"]))
                row["width_evidence"] = "exact_primal_dual_certificate"
            else:
                row["width"] = float(worst_remaining_width(polytope, query_pairs=parse_batch(row["batch"]))["width"])
                row["width_evidence"] = "numerical_LP"
    return catalog


def stage_A(catalog, extended):
    rows, claims = [], {}
    for scenario, ps in SCENARIOS.items():
        base = max(ps)
        adversary = extended["marginal_adversaries"][scenario]
        scene_rows = []
        for item in catalog[(scenario, 1)]:
            value = F(item["maximin_product"])
            row = {"scenario": scenario, "pair": item["batch"],
                   "vwq_width": item["width"], "width_evidence": item["width_evidence"],
                   "adversarial_response_exact": adversary["pair_responses"][item["batch"]],
                   "product_response_exact": str(product_q(ps, parse_batch(item["batch"])[0])),
                   "adv_guarantee": float(base), "adv_guarantee_exact": str(base),
                   "product_guarantee": float(value), "product_guarantee_exact": str(value),
                   "best_single": float(base), "adv_gain": 0.0, "product_gain": float(value-base)}
            rows.append(row)
            scene_rows.append(row)
        claims[scenario] = {
            "best_single": str(base), "n_pairs": len(scene_rows),
            "all_adv_nonpositive": F(adversary["maximin_exact"]) == base,
            "all_product_nonpositive": all(F(r["product_guarantee_exact"]) == base for r in scene_rows),
            "vwq_widths_vary": len({round(r["vwq_width"], 10) for r in scene_rows}) > 1,
            "accuracy_evidence": "independent exact common-law upper bounds and singleton lower bounds",
            "oracle_scope": "Worst-answer min_q max_rule min_law after observing one exact pair moment; product-response value conditions on q_ij=p_i*p_j.",
        }
    write_csv("pipeline_A_single_pair.csv", rows)
    write_json("pipeline_A_claims.json", claims)
    print("A: all 30 product responses and three common-U adversaries certified", flush=True)
    return claims


def stage_B(catalog):
    rows, summary = [], []
    base = max(SCENARIOS["het_linear"])
    for budget in (1, 2, 3, 4):
        items = catalog[("het_linear", budget)]
        best = max(F(r["maximin_product"]) for r in items)
        optima = sorted(r["batch"] for r in items if F(r["maximin_product"]) == best)
        representative = next(r for r in items if r["batch"] == optima[0])
        for item in items:
            value = F(item["maximin_product"])
            rows.append({"scenario": "het_linear", "budget": budget, "batch": item["batch"],
                         "product_guarantee": float(value), "product_guarantee_exact": str(value),
                         "gain_vs_singleton": float(value-base), "gain_exact": str(value-base),
                         "vwq_width": item["width"], "vwq_width_exact": item.get("worst_width", ""),
                         "width_evidence": item["width_evidence"], "weights": ";".join(item["weights"])})
        summary.append({
            "scenario": "het_linear", "budget": budget, "n_batches": len(items),
            "n_with_strict_gain": sum(F(r["maximin_product"]) > base for r in items),
            "best_gain": float(best-base), "best_gain_exact": str(best-base),
            "best_batch": optima[0], "best_batch_vwq_width": representative["width"],
            "optimal_reweight_batches": optima,
            "representative_convention": "lexicographically first exact optimum",
        })
    write_csv("pipeline_B_budget_batches.csv", rows)
    write_csv("pipeline_B_budget_summary.csv", [dict(r, optimal_reweight_batches="|".join(r["optimal_reweight_batches"])) for r in summary])
    write_json("pipeline_B_summary.json", summary)
    print("B: strict gains by budget:", [r["n_with_strict_gain"] for r in summary], flush=True)
    return summary


def stage_C(catalog, scenario, budget):
    base = max(SCENARIOS[scenario])
    rows = [{"batch": r["batch"], "vwq_width": r["width"], "vwq_width_exact": r["worst_width"],
             "product_guarantee": float(F(r["maximin_product"])), "product_guarantee_exact": r["maximin_product"],
             "gain": float(F(r["maximin_product"])-base), "weights": ";".join(r["weights"])}
            for r in catalog[(scenario, budget)]]
    rank_objective(rows, "vwq_width", "rank_vwq", exact_field="vwq_width_exact")
    rank_objective(rows, "product_guarantee", "rank_reweight", maximize=True, exact_field="product_guarantee_exact")
    best_w = sorted(r["batch"] for r in rows if r["rank_vwq"] == 1)
    best_g = sorted(r["batch"] for r in rows if r["rank_reweight"] == 1)
    intersection = sorted(set(best_w) & set(best_g))
    summary = {
        "scenario": scenario, "budget": budget, "best_vwq": best_w[0], "best_reweight": best_g[0],
        "best_vwq_batches": best_w, "best_reweight_batches": best_g,
        "optimal_set_intersection": intersection, "optimal_sets_intersect": bool(intersection),
        "ranking_reversal": not intersection,
        "reversal_definition": "disjoint exact argmin-width and argmax-reweight batch sets",
        "minimum_width_exact": str(min(F(r["vwq_width_exact"]) for r in rows)),
        "best_gain": max(r["gain"] for r in rows),
        "n_strict_gain": sum(F(r["product_guarantee_exact"]) > base for r in rows),
        "rank_convention": "competition ranks; equal rational values have equal rank",
    }
    write_csv(f"pipeline_C_rank_b{budget}_{scenario}.csv", rows)
    write_json(f"pipeline_C_summary_b{budget}_{scenario}.json", summary)
    print(f"C {scenario}/{budget}: width optima={len(best_w)}, reweight optima={len(best_g)}, disjoint={not intersection}", flush=True)
    return summary


def stage_D(path_audit):
    ps = SCENARIOS["het_linear"]
    rows, bundles, knots = [], {}, {}
    for lam in sorted({F(i, 10) for i in range(11)} | {F(1, 31)}):
        known = {edge: lambda_q(ps, edge, lam) for edge in TRIANGLE}
        answer, bundle, audit = certified_optimum(ps, known)
        value = F(answer["exact_guarantee"])
        require(value == max(F(4, 5), (163-93*lam)/200), "sample contradicts exact path formula")
        majority = next(r for r in bundle["certificates"] if tuple(r["payoff"]) == tuple(majority_payoff(5)))
        lower = F(majority["certificate"]["primal_value"])
        rows.append({"lambda": float(lam), "lambda_exact": str(lam),
                     "guarantee": float(value), "exact_guarantee": str(value),
                     "gain": float(value-max(ps)), "gain_exact": str(value-max(ps)),
                     "majority_lower": float(lower), "majority_lower_exact": str(lower),
                     "weights": ";".join(map(str, answer["best_rule"].weights)), "all_certified": True})
        bundles[str(lam)] = bundle
        if lam in (F(0), F(1, 31), F(1)):
            tag = {F(0): "indep", F(1, 31): "transition", F(1): "comonotone"}[lam]
            knots[tag] = {"lambda": str(lam), "moments": bundle["moments"],
                          "exact_guarantee": str(value), "guarantee": float(value),
                          "weights": list(map(str, answer["best_rule"].weights)),
                          "all_certified": True, "best_single": str(max(ps)),
                          "independent_certificate_audit": audit}
    audits = save_rule_archive("pipeline_D_rule_certificates.json", bundles)
    write_csv("pipeline_D_lambda_triangle_het_linear.csv", rows)
    write_json("pipeline_D_lambda_certs_het_linear.json", knots)
    summary = {"n_sample_points": len(rows), "all_81_rule_certificates_verified": all(a["verified"] for a in audits.values()),
               "continuous_path_certificate": path_audit, "knots": knots}
    print("D: 12 rational sample points certified; exact transition lambda=1/31", flush=True)
    return rows, summary


def stage_E(catalog, budget):
    ps = SCENARIOS["het_linear"]
    certs, bundles = [], {}
    for item in catalog[("het_linear", budget)]:
        if F(item["maximin_product"]) <= max(ps):
            continue
        known = {edge: product_q(ps, edge) for edge in parse_batch(item["batch"])}
        answer, bundle, audit = certified_optimum(ps, known)
        require(F(answer["exact_guarantee"]) == F(item["maximin_product"]), "gaining-batch mismatch")
        certs.append({"batch": item["batch"], "moments": bundle["moments"],
                      "exact_guarantee": answer["exact_guarantee"], "guarantee": float(F(answer["exact_guarantee"])),
                      "best_single": str(max(ps)), "weights": list(map(str, answer["best_rule"].weights)),
                      "all_certified": True, "strict_gain": F(answer["exact_guarantee"]) > max(ps),
                      "independent_certificate_audit": audit})
        bundles[item["batch"]] = bundle
    save_rule_archive(f"pipeline_E_rule_certificates_b{budget}.json", bundles)
    write_json(f"pipeline_E_gain_certs_b{budget}_het_linear.json", certs)
    print(f"E budget {budget}: {len(certs)} gaining batches, 81 rules certified each", flush=True)
    return certs


def stage_F():
    ps = tuple(map(F, ("55/76", "13/19", "18/19", "65/76", "16/19")))
    with (ROOT.parent / "part5" / "results" / "pair_moments.csv").open(encoding="utf-8") as stream:
        known = {(int(r["i"])-1, int(r["j"])-1): F(r["q_exact"]) for r in csv.DictReader(stream)
                 if r["scenario"] == "constructed_star_example"}
    require(len(known) == 10, "missing star regression moments")
    answer, bundle, audit = certified_optimum(ps, known)
    save_rule_archive("pipeline_F_rule_certificates.json", {"star": bundle})
    result = {"guarantee": float(F(answer["exact_guarantee"])), "exact_guarantee": answer["exact_guarantee"],
              "matches_37_38": F(answer["exact_guarantee"]) == F(37, 38),
              "weights": list(map(str, answer["best_rule"].weights)), "independent_certificate_audit": audit}
    write_json("pipeline_F_star.json", result)
    print("F: exact star regression", result["exact_guarantee"], flush=True)
    return result


def plot_results(summary, samples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), constrained_layout=True)
    bs = [r["budget"] for r in summary]
    axes[0].plot(bs, [r["best_gain"] for r in summary], "o-", color="#c45c26")
    axes[0].set_ylabel("Best gain over singleton")
    axes[1].bar(bs, [r["n_with_strict_gain"]/r["n_batches"] for r in summary], color="#1f4e79")
    axes[1].set_ylabel("Fraction of batches with strict gain")
    for ax in axes:
        ax.set_xlabel("Query budget (number of pairs)")
        ax.set_xticks(bs)
    fig.savefig(OUT / "pipeline_B_budget_sweep.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), constrained_layout=True)
    for ax, right in zip(axes, (1.0, 0.08)):
        xs = np.linspace(0, right, 501)
        ax.plot(xs, np.maximum(0.8, (163-93*xs)/200), color="#c45c26", lw=2, label="Exact weighted maximin")
        selected = [r for r in samples if r["lambda"] <= right]
        ax.scatter([r["lambda"] for r in selected], [r["guarantee"] for r in selected],
                   color="#c45c26", s=20, zorder=4, label="81-rule certificate checks")
        ax.axhline(0.8, color="#555555", ls=":", label="Best singleton (4/5)")
        ax.axvline(1/31, color="#1f4e79", ls="--", lw=1, label="Transition: 1/31")
        ax.set_xlim(0, right)
        ax.set_ylim(0.797, 0.818)
        ax.set_xlabel("Dependence parameter $\\lambda$")
        ax.set_ylabel("Guaranteed accuracy")
    axes[0].set_title("Entire moment path")
    axes[1].set_title("Near the transition")
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[1].annotate("$\\lambda=1/31$", xy=(1/31, 0.8), xytext=(0.043, 0.808),
                     arrowprops={"arrowstyle": "->", "color": "#1f4e79"}, fontsize=9)
    fig.savefig(OUT / "pipeline_D_lambda_triangle.png", dpi=180)
    plt.close(fig)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    write_json("pipeline_verification.json", {"module": "part6_joint_design.pipeline", "status": "running"})
    try:
        base, base_audit = generate_batches(OUT / "pipeline_base_witnesses.json")
        extended, extended_audit = generate_pipeline(OUT / "pipeline_exact_witnesses.json")
        require(verify_batches(base) == base_audit, "base audit mismatch")
        require(verify_pipeline(extended) == extended_audit, "extended audit mismatch")
        print("Independent exact batch and continuous-path certificates generated and verified", flush=True)
        catalog = make_catalog(base, extended)
        A = stage_A(catalog, extended)
        B = stage_B(catalog)
        C = {f"{scene}_b{size}": stage_C(catalog, scene, size)
             for scene, size in (("het_linear", 3), ("het_linear", 4), ("het_spread", 3))}
        D_rows, D = stage_D(extended_audit["lambda_path"])
        E3, E4 = stage_E(catalog, 3), stage_E(catalog, 4)
        star = stage_F()
        plot_results(B, D_rows)
        checks = {
            "base_175_product_and_120_width_certificates": base_audit["verified"] and base_audit["product_batch_certificates"] == 175 and base_audit["width_certificates"] == 120,
            "extended_360_product_and_330_width_certificates": extended_audit["verified"] and extended_audit["product_batch_certificates"] == 360 and extended_audit["width_certificates"] == 330,
            "A_three_scenarios_30_pairs": len(A) == 3 and all(r["n_pairs"] == 10 and r["all_adv_nonpositive"] and r["all_product_nonpositive"] for r in A.values()),
            "B_complete_counts_and_exact_strict_gains": [r["n_batches"] for r in B] == [10, 45, 120, 210] and [r["n_with_strict_gain"] for r in B] == [0, 0, 1, 7],
            "C_linear_three_pair_unique_disjoint_optima": C["het_linear_b3"]["ranking_reversal"] and len(C["het_linear_b3"]["best_reweight_batches"]) == len(C["het_linear_b3"]["best_vwq_batches"]) == 1,
            "C_linear_four_pair_disjoint_optimal_sets": C["het_linear_b4"]["ranking_reversal"] and len(C["het_linear_b4"]["best_reweight_batches"]) == 7,
            "C_spread_all_120_tied_no_reversal": not C["het_spread_b3"]["ranking_reversal"] and len(C["het_spread_b3"]["best_reweight_batches"]) == 120,
            "D_rational_samples_and_continuous_path": D["n_sample_points"] == 12 and D["all_81_rule_certificates_verified"] and D["continuous_path_certificate"]["verified"] and D["continuous_path_certificate"]["knots"] == ["0", "1/31", "1"],
            "E_every_strict_gain_has_81_exact_certificates": len(E3) == 1 and len(E4) == 7 and all(r["all_certified"] and r["strict_gain"] and r["independent_certificate_audit"]["rule_certificates"] == 81 for r in E3+E4),
            "F_exact_star_37_38": star["matches_37_38"] and star["independent_certificate_audit"]["verified"],
            "figures_exist": all((OUT / name).is_file() for name in ("pipeline_B_budget_sweep.png", "pipeline_D_lambda_triangle.png")),
        }
        verification = {"module": "part6_joint_design.pipeline", "status": "passed" if all(checks.values()) else "failed",
                        "checks": checks, "base_certificate_audit": base_audit, "extended_certificate_audit": extended_audit,
                        "stage_A": A, "stage_B": B, "stage_C": C, "stage_D": D,
                        "stage_E": {"b3_n_certs": len(E3), "b4_n_certs": len(E4), "b3": E3, "b4": E4}, "stage_F": star,
                        "evidence_scope": "Exact population moments for specified synthetic vectors. Conditional product-response design and worst-answer width are distinct objectives. No training data, finite-sample or globally optimal adaptive-policy claim. Single/two-pair widths are numerical illustrations."}
        write_json("pipeline_verification.json", verification)
        require(all(checks.values()), "pipeline checks failed: " + ", ".join(k for k, ok in checks.items() if not ok))
    except Exception as error:
        verification = json.loads((OUT / "pipeline_verification.json").read_text(encoding="utf-8"))
        verification.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json("pipeline_verification.json", verification)
        raise
    print(f"DONE passed; {len(checks)} checks; elapsed {time.perf_counter()-started:.2f} s (console only)", flush=True)


if __name__ == "__main__":
    main()
