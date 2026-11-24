"""Next Part 6 experiments (sequential): adaptive policies → more p → b=5.

Does not touch the course report. Writes results/pipeline_G|H|I_*.

Run:  python task_b2/part6_joint_design/pipeline_next.py
"""
from __future__ import annotations

import csv
import json
import time
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from adaptive_policies import compare_policies
from joint_design import majority_payoff
from pair_query import moment_polytope, worst_remaining_width
from pipeline import SCENARIOS, _f, _pair_str, _write_csv, product_q
from robust_weighted import enumerate_rules, optimize_weights

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

# Extra scenarios for stage H (Fractions for exact product moments)
EXTRA_SCENARIOS = {
    "het_steep": (Fraction("1/2"), Fraction("3/5"), Fraction("7/10"), Fraction("4/5"), Fraction("9/10")),
    "mid_high": (Fraction("13/20"), Fraction("7/10"), Fraction("3/4"), Fraction("4/5"), Fraction("17/20")),
    "two_strong": (Fraction("11/20"), Fraction("3/5"), Fraction("13/20"), Fraction("17/20"), Fraction("9/10")),
    "k3_classic": (Fraction("3/5"), Fraction("7/10"), Fraction("4/5")),
}


def stage_G_adaptive(horizon=5):
    print("=== Stage G: adaptive policies ===")
    scenarios = {
        "het_linear": SCENARIOS["het_linear"],
        "het_spread": SCENARIOS["het_spread"],
        "het_steep": EXTRA_SCENARIOS["het_steep"],
        "k3_classic": EXTRA_SCENARIOS["k3_classic"],
    }
    all_rows = []
    summaries = {}
    for name, ps in scenarios.items():
        print(f"  scenario {name}")
        # K=3 uses smaller rule set; horizon min(#pairs, horizon)
        k = len(ps)
        H = min(horizon, k * (k - 1) // 2)
        cmp = compare_policies(_f(ps), horizon=H, seed=0)
        final = {}
        for policy, path in cmp.items():
            for row in path:
                all_rows.append(
                    {
                        "scenario": name,
                        "policy": policy,
                        "step": row["step"],
                        "edge": row.get("edge"),
                        "guarantee": row["guarantee"],
                        "gain": row["gain"],
                        "majority_width": row["majority_width"],
                        "weights": ";".join(row["weights"]),
                    }
                )
            last = path[-1]
            final[policy] = {
                "final_guarantee": last["guarantee"],
                "final_gain": last["gain"],
                "final_width": last["majority_width"],
                "path_edges": [r["edge"] for r in path[1:]],
                "first_positive_gain_step": next(
                    (r["step"] for r in path if r["gain"] > 1e-9), None
                ),
            }
            print(f"    {policy}: gain={last['gain']:.6f}, edges={final[policy]['path_edges']}")
        summaries[name] = final

        # plot guarantees vs step
        fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True)
        for policy, path in cmp.items():
            ax.plot(
                [r["step"] for r in path],
                [r["guarantee"] for r in path],
                "o-",
                label=policy,
            )
        ax.axhline(float(max(ps)), color="#666", ls="--", lw=1, label="best singleton")
        ax.set_xlabel("adaptive step (#pairs revealed, product oracle)")
        ax.set_ylabel("weighted maximin")
        ax.set_title(f"Stage G · adaptive policies · {name}")
        ax.legend(fontsize=8)
        fig.savefig(OUT / f"pipeline_G_adaptive_{name}.png", dpi=160)
        plt.close(fig)

    _write_csv(OUT / "pipeline_G_adaptive_paths.csv", all_rows)
    (OUT / "pipeline_G_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


def stage_H_more_scenarios(budgets=(1, 2, 3)):
    print("=== Stage H: more p-vectors, budgets", budgets, "===")
    rows = []
    summary = []
    for name, ps in EXTRA_SCENARIOS.items():
        if len(ps) == 3 and max(budgets) > 3:
            local_budgets = [b for b in budgets if b <= 3]
        else:
            local_budgets = list(budgets)
        ps_f = _f(ps)
        rules = enumerate_rules(len(ps_f))
        base = float(max(ps))
        edges = list(combinations(range(len(ps_f)), 2))
        P = moment_polytope(ps_f)
        for b in local_budgets:
            t0 = time.time()
            n_gain = 0
            best_gain = -1.0
            best_batch = None
            best_vwq_batch = None
            best_width = 1e9
            n = 0
            for batch in combinations(edges, b):
                n += 1
                known = {e: float(product_q(ps, e)) for e in batch}
                opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=False)
                gain = opt["guarantee"] - base
                width = float(worst_remaining_width(P, query_pairs=batch)["width"])
                if gain > 1e-9:
                    n_gain += 1
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_batch = batch
                if width < best_width - 1e-12:
                    best_width = width
                    best_vwq_batch = batch
                rows.append(
                    {
                        "scenario": name,
                        "K": len(ps),
                        "budget": b,
                        "batch": _pair_str(batch),
                        "gain": gain,
                        "guarantee": opt["guarantee"],
                        "vwq_width": width,
                    }
                )
            summary.append(
                {
                    "scenario": name,
                    "K": len(ps),
                    "p": ";".join(str(x) for x in ps),
                    "budget": b,
                    "n_batches": n,
                    "n_strict_gain": n_gain,
                    "best_gain": best_gain if best_gain >= 0 else 0.0,
                    "best_reweight_batch": _pair_str(best_batch) if best_batch else None,
                    "best_vwq_batch": _pair_str(best_vwq_batch) if best_vwq_batch else None,
                    "ranking_reversal": (
                        best_batch is not None
                        and best_vwq_batch is not None
                        and best_batch != best_vwq_batch
                    ),
                    "seconds": round(time.time() - t0, 2),
                }
            )
            print(
                f"  {name} b={b}: gains={n_gain}/{n}, best_gain={summary[-1]['best_gain']:.6f}, "
                f"reversal={summary[-1]['ranking_reversal']}, t={summary[-1]['seconds']}s"
            )
    _write_csv(OUT / "pipeline_H_extra_batches.csv", rows)
    _write_csv(OUT / "pipeline_H_summary.csv", summary)
    (OUT / "pipeline_H_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def stage_I_budget5(scenario="het_linear"):
    print(f"=== Stage I: b=5 full enumeration on {scenario} ===")
    # merge scenario dicts
    all_sc = {**SCENARIOS, **EXTRA_SCENARIOS}
    ps = all_sc[scenario]
    assert len(ps) == 5
    ps_f = _f(ps)
    rules = enumerate_rules(5)
    base = float(max(ps))
    edges = list(combinations(range(5), 2))
    P = moment_polytope(ps_f)
    rows = []
    t0 = time.time()
    n_gain = 0
    best_gain = -1.0
    best_batch = None
    best_vwq = None
    best_width = 1e9
    for batch in combinations(edges, 5):
        known = {e: float(product_q(ps, e)) for e in batch}
        opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=False)
        gain = opt["guarantee"] - base
        width = float(worst_remaining_width(P, query_pairs=batch)["width"])
        if gain > 1e-9:
            n_gain += 1
        if gain > best_gain + 1e-12:
            best_gain = gain
            best_batch = batch
        if width < best_width - 1e-12:
            best_width = width
            best_vwq = batch
        rows.append(
            {
                "batch": _pair_str(batch),
                "gain": gain,
                "guarantee": opt["guarantee"],
                "vwq_width": width,
                "weights": ";".join(str(w) for w in opt["best_rule"].weights),
                "contains_top_triangle": all(
                    e in batch for e in ((2, 3), (2, 4), (3, 4))
                ),
            }
        )
    elapsed = round(time.time() - t0, 2)
    by_g = sorted(rows, key=lambda r: -r["gain"])
    by_w = sorted(rows, key=lambda r: r["vwq_width"])
    for i, r in enumerate(by_w, 1):
        r["rank_vwq"] = i
    for i, r in enumerate(by_g, 1):
        r["rank_reweight"] = i

    # certify top few gaining batches
    certs = []
    seen = set()
    for r in by_g:
        if r["gain"] <= 1e-9:
            break
        if r["batch"] in seen:
            continue
        seen.add(r["batch"])
        if len(certs) >= 15:
            break
        batch = tuple(tuple(map(int, x.split("-"))) for x in r["batch"].split(";"))
        known = {e: float(product_q(ps, e)) for e in batch}
        opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=True)
        certs.append(
            {
                "batch": r["batch"],
                "exact_guarantee": opt.get("exact_guarantee"),
                "all_certified": opt.get("all_lower_bounds_exactly_certified"),
                "weights": [str(w) for w in opt["best_rule"].weights],
                "contains_top_triangle": r["contains_top_triangle"],
            }
        )

    summary = {
        "scenario": scenario,
        "budget": 5,
        "n_batches": len(rows),
        "n_strict_gain": n_gain,
        "best_gain": best_gain if best_gain >= 0 else 0.0,
        "best_reweight_batch": _pair_str(best_batch),
        "best_vwq_batch": _pair_str(best_vwq),
        "ranking_reversal": best_batch != best_vwq,
        "fraction_gains_contain_top_triangle": (
            sum(1 for r in rows if r["gain"] > 1e-9 and r["contains_top_triangle"]) / max(n_gain, 1)
        ),
        "seconds": elapsed,
        "top_certs": certs,
    }
    _write_csv(OUT / f"pipeline_I_b5_{scenario}.csv", rows)
    (OUT / f"pipeline_I_summary_{scenario}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"  n={len(rows)}, gains={n_gain}, best_gain={summary['best_gain']:.6f}, "
        f"reversal={summary['ranking_reversal']}, "
        f"triangle_in_gains={summary['fraction_gains_contain_top_triangle']:.3f}, t={elapsed}s"
    )

    # scatter
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    ax.scatter(
        [r["vwq_width"] for r in rows],
        [r["guarantee"] for r in rows],
        s=12,
        alpha=0.5,
        c=["#c45c26" if r["contains_top_triangle"] else "#1f4e79" for r in rows],
    )
    ax.axhline(base, color="#666", ls="--", label="singleton")
    ax.set_xlabel("VWQ worst width")
    ax.set_ylabel("product-moment weighted maximin")
    ax.set_title(f"Stage I · b=5 batches · {scenario} (orange=contains top triangle)")
    fig.savefig(OUT / f"pipeline_I_b5_scatter_{scenario}.png", dpi=160)
    plt.close(fig)
    return summary


def main():
    t0 = time.time()
    G = stage_G_adaptive(horizon=5)
    H = stage_H_more_scenarios(budgets=(1, 2, 3, 4))
    I = stage_I_budget5("het_linear")
    # also b=5 on steep for robustness
    I2 = stage_I_budget5("het_steep")
    verification = {
        "module": "part6_joint_design.pipeline_next",
        "elapsed_seconds": round(time.time() - t0, 2),
        "stage_G_policies": {
            name: {
                p: {
                    "final_gain": v["final_gain"],
                    "first_positive_gain_step": v["first_positive_gain_step"],
                    "path_edges": v["path_edges"],
                }
                for p, v in pols.items()
            }
            for name, pols in G.items()
        },
        "stage_H_n_rows": len(H),
        "stage_I": {"het_linear": I, "het_steep": I2},
        "status": "passed",
    }
    (OUT / "pipeline_next_verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )
    try:
        from logutil import record_run

        record_run(
            stage="pipeline_G_I",
            command="python task_b2/part6_joint_design/pipeline_next.py",
            summary={
                "elapsed_seconds": verification["elapsed_seconds"],
                "stage_I": {
                    k: {
                        "n_strict_gain": v.get("n_strict_gain"),
                        "best_gain": v.get("best_gain"),
                        "ranking_reversal": v.get("ranking_reversal"),
                        "fraction_gains_contain_top_triangle": v.get(
                            "fraction_gains_contain_top_triangle"
                        ),
                    }
                    for k, v in verification["stage_I"].items()
                },
                "stage_H_n_rows": verification["stage_H_n_rows"],
            },
            note="Stages G–I completed; see EXPERIMENT_LOG.md Steps 4–6.",
        )
    except Exception as exc:  # noqa: BLE001
        print("logutil warning:", exc)
    print("DONE elapsed", verification["elapsed_seconds"], "s")


if __name__ == "__main__":
    main()
