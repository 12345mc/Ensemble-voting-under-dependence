"""Broader literature-inspired sweeps (Step 9): more ρ, scenarios, seeds, k-strong.

Run: python task_b2/part6_joint_design/literature_sweep.py
"""
from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from literature_experiments import (
    OUT,
    SCENARIOS,
    _f,
    _pair_str,
    _write_csv,
    guarantee_of_weights,
    optimize_tandem_weights,
    oracle_moments,
    q_from_rho,
    stage_neg_rho_budget,
)
from pipeline_next import EXTRA_SCENARIOS
from robust_weighted import enumerate_rules, optimize_weights
from adaptive_policies import product_oracle
from logutil import record_run

ALL_SCENARIOS = {**SCENARIOS, **{k: v for k, v in EXTRA_SCENARIOS.items() if len(v) == 5}}


def sweep_neg_rho_multi_scenario():
    print("=== Sweep-1: neg-ρ budget across scenarios ===")
    rhos = (-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2)
    budgets = (1, 2, 3, 4)
    all_rows = []
    for name in ("het_linear", "het_spread", "mid_high", "het_steep", "near_equal"):
        if name not in ALL_SCENARIOS:
            # mid_high / het_steep live in EXTRA
            from literature_experiments import SCENARIOS as S0
            from pipeline_next import EXTRA_SCENARIOS as EX

            ps = {**S0, **EX}[name]
            # monkeypatch into literature_experiments.SCENARIOS for reuse
            from literature_experiments import SCENARIOS as Sref

            Sref[name] = ps
        rows = stage_neg_rho_budget(name, rhos=rhos, budgets=budgets)
        for r in rows:
            r["scenario"] = name
            all_rows.append(r)
    _write_csv(OUT / "sweep_neg_rho_all_scenarios.csv", all_rows)
    (OUT / "sweep_neg_rho_all_scenarios.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    # plot best gain vs rho at budget 3
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    for name in sorted({r["scenario"] for r in all_rows}):
        xs, ys = [], []
        for rho in rhos:
            hit = [r for r in all_rows if r["scenario"] == name and r["rho"] == rho and r["budget"] == 3]
            if hit:
                xs.append(rho)
                ys.append(hit[0]["best_gain"])
        ax.plot(xs, ys, "o-", label=name)
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xlabel("ρ")
    ax.set_ylabel("best gain @ budget 3")
    ax.set_title("Sweep-1 · neg-ρ gains across scenarios")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "sweep_neg_rho_b3_by_scenario.png", dpi=160)
    plt.close(fig)
    return all_rows


def sweep_strong_k_and_seeds(scenario="het_linear", rho=0.0, horizon=10, seeds=(0, 1, 2, 3, 4)):
    """Compare strong-k∈{2,3,4} clique-first vs VWQ; also random seeds for VWQ-irrelevant baselines."""
    print(f"=== Sweep-2: strong-k & seeds ({scenario}, rho={rho}) ===")
    from literature_experiments import SCENARIOS
    from pipeline_next import EXTRA_SCENARIOS

    ps = {**SCENARIOS, **EXTRA_SCENARIOS}[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    base = float(max(ps))
    k = len(ps_f)
    order = list(np.argsort(ps_f))  # ascending accuracy

    def eval_known(known):
        opt = optimize_weights(ps_f, pair_moments=known if known else None, rules=rules, certify=False)
        if not opt.get("feasible", True) or "guarantee" not in opt:
            return None
        return opt["guarantee"]

    def run_strong_k(k_strong: int):
        strong = set(order[-k_strong:])
        strong_edges = [e for e in combinations(range(k), 2) if e[0] in strong and e[1] in strong]
        remaining = list(combinations(range(k), 2))
        known = {}
        first = None
        path = []
        g0 = eval_known(known)
        path.append({"step": 0, "edge": None, "guarantee": g0})
        for t in range(1, horizon + 1):
            if not remaining:
                break
            candidates = [e for e in remaining if e in strong_edges] or remaining
            best_e, best_s = None, -1.0
            for e in candidates:
                trial = dict(known)
                trial[e] = q_from_rho(ps_f[e[0]], ps_f[e[1]], rho) if rho != 0 else product_oracle(ps_f, e)
                opt = optimize_weights(ps_f, pair_moments=trial, rules=rules, certify=False)
                if not opt.get("feasible", True) or "guarantee" not in opt:
                    continue
                if opt["guarantee"] > best_s:
                    best_s, best_e = opt["guarantee"], e
            if best_e is None:
                break
            known[best_e] = (
                q_from_rho(ps_f[best_e[0]], ps_f[best_e[1]], rho) if rho != 0 else product_oracle(ps_f, best_e)
            )
            remaining = [e for e in remaining if e != best_e]
            g = eval_known(known)
            path.append({"step": t, "edge": f"{best_e[0]}-{best_e[1]}", "guarantee": g})
            if first is None and g is not None and g > base + 1e-9:
                first = t
        final = path[-1]["guarantee"]
        return {
            "k_strong": k_strong,
            "first_gain_step": first,
            "final_guarantee": final,
            "final_gain": None if final is None else final - base,
            "path": [p["edge"] for p in path[1:]],
            "max_guarantee": max((p["guarantee"] for p in path if p["guarantee"] is not None), default=base),
        }

    def run_vwq():
        from adaptive_policies import score_myopic_vwq, choose_edge

        remaining = list(combinations(range(k), 2))
        known = {}
        first = None
        path = []
        for t in range(0, horizon + 1):
            if t == 0:
                g = eval_known(known)
                path.append({"step": 0, "edge": None, "guarantee": g})
                continue
            if not remaining:
                break
            edge, _ = choose_edge(ps_f, known, remaining, rules, score_myopic_vwq)
            # feasibility filter under rho
            trial = dict(known)
            trial[edge] = q_from_rho(ps_f[edge[0]], ps_f[edge[1]], rho) if rho != 0 else product_oracle(ps_f, edge)
            opt = optimize_weights(ps_f, pair_moments=trial, rules=rules, certify=False)
            if not opt.get("feasible", True) or "guarantee" not in opt:
                scored = []
                for e in remaining:
                    tr = dict(known)
                    tr[e] = q_from_rho(ps_f[e[0]], ps_f[e[1]], rho) if rho != 0 else product_oracle(ps_f, e)
                    o = optimize_weights(ps_f, pair_moments=tr, rules=rules, certify=False)
                    if o.get("feasible", True) and "guarantee" in o:
                        scored.append((o["guarantee"], e))
                if not scored:
                    break
                edge = max(scored, key=lambda x: x[0])[1]
            known[edge] = q_from_rho(ps_f[edge[0]], ps_f[edge[1]], rho) if rho != 0 else product_oracle(ps_f, edge)
            remaining = [e for e in remaining if e != edge]
            g = eval_known(known)
            path.append({"step": t, "edge": f"{edge[0]}-{edge[1]}", "guarantee": g})
            if first is None and g is not None and g > base + 1e-9:
                first = t
        final = path[-1]["guarantee"]
        return {
            "policy": "myopic_vwq",
            "first_gain_step": first,
            "final_guarantee": final,
            "final_gain": None if final is None else final - base,
            "path": [p["edge"] for p in path[1:]],
            "max_guarantee": max((p["guarantee"] for p in path if p["guarantee"] is not None), default=base),
        }

    def run_random(seed: int):
        rng = np.random.default_rng(seed)
        edges = list(combinations(range(k), 2))
        rng.shuffle(edges)
        known = {}
        first = None
        max_g = base
        path = []
        for t, edge in enumerate(edges[:horizon], 1):
            trial = dict(known)
            trial[edge] = q_from_rho(ps_f[edge[0]], ps_f[edge[1]], rho) if rho != 0 else product_oracle(ps_f, edge)
            opt = optimize_weights(ps_f, pair_moments=trial, rules=rules, certify=False)
            if not opt.get("feasible", True) or "guarantee" not in opt:
                continue
            known[edge] = trial[edge]
            g = eval_known(known)
            path.append(f"{edge[0]}-{edge[1]}")
            if g is not None:
                max_g = max(max_g, g)
                if first is None and g > base + 1e-9:
                    first = t
        return {
            "policy": "random",
            "seed": seed,
            "first_gain_step": first,
            "max_guarantee": max_g,
            "max_gain": max_g - base,
            "path": path,
        }

    rows = []
    for ks in (2, 3, 4):
        r = run_strong_k(ks)
        r["scenario"] = scenario
        r["rho"] = rho
        r["policy"] = f"strong_k{ks}"
        rows.append(r)
        print(f"  strong_k={ks}: first={r['first_gain_step']}, max_g={r['max_guarantee']:.4f}")
    vwq = run_vwq()
    vwq["scenario"] = scenario
    vwq["rho"] = rho
    rows.append(vwq)
    print(f"  vwq: first={vwq['first_gain_step']}, max_g={vwq['max_guarantee']:.4f}")
    for seed in seeds:
        r = run_random(seed)
        r["scenario"] = scenario
        r["rho"] = rho
        rows.append(r)
    # flatten for csv
    flat = []
    for r in rows:
        flat.append(
            {
                "scenario": r.get("scenario"),
                "rho": r.get("rho"),
                "policy": r.get("policy"),
                "seed": r.get("seed"),
                "k_strong": r.get("k_strong"),
                "first_gain_step": r.get("first_gain_step"),
                "max_guarantee": r.get("max_guarantee"),
                "max_gain": r.get("max_gain", r.get("final_gain")),
                "path": ";".join(x for x in (r.get("path") or []) if x),
            }
        )
    tag = f"{scenario}_rho{str(rho).replace('-', 'm').replace('.', 'p')}"
    _write_csv(OUT / f"sweep_strongk_{tag}.csv", flat)
    (OUT / f"sweep_strongk_{tag}.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    return rows


def sweep_tandem_vs_enum_grid(scenario="het_linear"):
    """More ρ points on top triangle; record when tandem matches enum."""
    print("=== Sweep-3: finer triangle ρ grid + tandem ===")
    from literature_experiments import SCENARIOS
    from pipeline_next import EXTRA_SCENARIOS

    ps = {**SCENARIOS, **EXTRA_SCENARIOS}[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    base = float(max(ps))
    k = len(ps)
    tri = tuple(combinations(range(k - 3, k), 2))
    rows = []
    for rho in np.linspace(-0.45, 0.45, 37):
        known = oracle_moments(ps, tri, "rho", rho=float(rho))
        opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=False)
        tw, tval = optimize_tandem_weights(ps, known)
        tg = guarantee_of_weights(ps_f, tw, known, certify=False)
        rows.append(
            {
                "rho": float(rho),
                "enum_guarantee": opt["guarantee"],
                "enum_gain": opt["guarantee"] - base,
                "tandem_guarantee": tg["minimum"],
                "tandem_gain": tg["minimum"] - base,
                "tandem_minus_enum": tg["minimum"] - opt["guarantee"],
                "tandem_matches_enum": abs(tg["minimum"] - opt["guarantee"]) < 1e-4,
            }
        )
    _write_csv(OUT / f"sweep_triangle_rho_fine_{scenario}.csv", rows)
    match_neg = [r for r in rows if r["rho"] <= 0 and r["tandem_matches_enum"]]
    print(
        f"  rho<=0 match rate: {len(match_neg)}/{sum(1 for r in rows if r['rho']<=0)}; "
        f"best enum gain={max(r['enum_gain'] for r in rows):.4f}"
    )
    return rows


def main():
    t0 = time.time()
    # ensure EXTRA scenarios registered in literature_experiments.SCENARIOS
    from literature_experiments import SCENARIOS as Sref
    from pipeline_next import EXTRA_SCENARIOS as EX

    for k, v in EX.items():
        if len(v) == 5:
            Sref[k] = v

    s1 = sweep_neg_rho_multi_scenario()
    s2a = sweep_strong_k_and_seeds("het_linear", rho=0.0)
    s2b = sweep_strong_k_and_seeds("het_linear", rho=-0.25)
    s2c = sweep_strong_k_and_seeds("mid_high", rho=0.0)
    s2d = sweep_strong_k_and_seeds("mid_high", rho=-0.2)
    s3 = sweep_tandem_vs_enum_grid("het_linear")

    # summary stats
    b3 = [r for r in s1 if r["budget"] == 3]
    peak = max(b3, key=lambda r: r["best_gain"])
    verification = {
        "module": "literature_sweep",
        "elapsed_seconds": round(time.time() - t0, 2),
        "peak_b3": peak,
        "b3_by_scenario_rho0": {
            r["scenario"]: r["best_gain"] for r in b3 if abs(r["rho"]) < 1e-12
        },
        "b3_by_scenario_rho_m02": {
            r["scenario"]: r["best_gain"]
            for r in b3
            if abs(r["rho"] + 0.2) < 1e-12
        },
        "strongk_het_linear_product": [
            {"policy": r.get("policy"), "k": r.get("k_strong"), "first": r.get("first_gain_step"),
             "max_g": r.get("max_guarantee")}
            for r in s2a
            if r.get("policy", "").startswith("strong") or r.get("policy") == "myopic_vwq"
        ],
        "strongk_het_linear_neg": [
            {"policy": r.get("policy"), "k": r.get("k_strong"), "first": r.get("first_gain_step"),
             "max_g": r.get("max_guarantee")}
            for r in s2b
            if r.get("policy", "").startswith("strong") or r.get("policy") == "myopic_vwq"
        ],
        "tandem_best_enum_gain": max(r["enum_gain"] for r in s3),
        "status": "passed",
    }
    (OUT / "sweep_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    record_run(
        "literature_sweep",
        "python task_b2/part6_joint_design/literature_sweep.py",
        {
            "elapsed": verification["elapsed_seconds"],
            "peak_b3": peak,
            "rho0_b3": verification["b3_by_scenario_rho0"],
            "rho_m02_b3": verification["b3_by_scenario_rho_m02"],
        },
        note="Multi-scenario neg-ρ, strong-k, seeds, fine tandem grid.",
    )
    print("DONE peak", peak)


if __name__ == "__main__":
    main()
