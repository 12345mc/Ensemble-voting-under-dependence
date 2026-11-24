"""Literature-inspired gain experiments (Step 8).

1. Negative-dependence oracle (Kuncheva-style): q from target correlation ρ≤0
2. Tandem-loss / joint-error quadratic weights vs Part-5 threshold enumeration
3. Strong-clique query heuristic vs myopic VWQ (adaptive, product or neg-ρ oracle)

Does not touch the course report. Logs via logutil + EXPERIMENT_LOG.md.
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
from scipy.optimize import minimize

from adaptive_policies import evaluate_known, product_oracle, run_policy
from joint_design import frechet_pair, majority_payoff
from pair_query import moment_polytope, worst_remaining_width
from pipeline import SCENARIOS, _f, _pair_str, _write_csv, product_q
from robust_weighted import (
    enumerate_rules,
    fixed_rule_bounds,
    optimize_weights,
    weighted_payoff,
)
from logutil import record_run

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)


def q_from_rho(pi, pj, rho: float) -> float:
    """Map target Corr(Zi,Zj)=rho to pair success moment, clipped to Frechet."""
    pi, pj = float(pi), float(pj)
    lo, hi = frechet_pair(pi, pj)
    denom = np.sqrt(pi * (1 - pi) * pj * (1 - pj))
    if denom < 1e-15:
        return float(np.clip(pi * pj, lo, hi))
    q = pi * pj + float(rho) * denom
    return float(np.clip(q, lo, hi))


def oracle_moments(ps, edges, mode: str, rho: float = 0.0):
    """Build pair moments for a batch under a structured oracle."""
    out = {}
    for e in edges:
        if mode == "product":
            out[e] = float(product_q(ps, e))
        elif mode == "rho":
            out[e] = q_from_rho(ps[e[0]], ps[e[1]], rho)
        elif mode == "lower_frechet":
            lo, _ = frechet_pair(float(ps[e[0]]), float(ps[e[1]]))
            out[e] = lo
        else:
            raise ValueError(mode)
    return out


def tandem_joint_error(ps, qmap, i, j):
    """P(Zi=0,Zj=0)=1-pi-pj+qij."""
    return 1.0 - float(ps[i]) - float(ps[j]) + float(qmap[(min(i, j), max(i, j))])


def optimize_tandem_weights(ps, qmap):
    """Minimize w^T T w where T_ij = P(both err); simplex constraints."""
    k = len(ps)
    T = np.zeros((k, k))
    for i in range(k):
        T[i, i] = 1.0 - float(ps[i])  # P(Zi=0)
        for j in range(i + 1, k):
            # missing pairs: use product as default filler for the QP surrogate
            key = (i, j)
            q = qmap[key] if key in qmap else float(ps[i] * ps[j])
            t = 1.0 - float(ps[i]) - float(ps[j]) + q
            T[i, j] = T[j, i] = t

    def obj(w):
        return float(w @ T @ w)

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * k
    best = None
    for seed in range(8):
        w0 = np.ones(k) / k
        if seed > 0:
            rng = np.random.default_rng(seed)
            w0 = rng.dirichlet(np.ones(k))
        res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons,
                       options={"ftol": 1e-12, "maxiter": 500})
        if res.success:
            val = obj(res.x)
            if best is None or val < best[0]:
                best = (val, res.x.copy())
    if best is None:
        raise RuntimeError("tandem QP failed")
    w = best[1]
    w = np.clip(w, 0, None)
    w /= w.sum()
    return tuple(float(x) for x in w), float(best[0])


def guarantee_of_weights(ps, weights, pair_moments, certify=False):
    from fractions import Fraction as F

    raw = [F(float(x)).limit_denominator(1_000_000) for x in weights]
    s = sum(raw)
    ws = tuple(w / s for w in raw)
    payoff = weighted_payoff(ws)
    return fixed_rule_bounds(tuple(float(p) for p in ps), payoff, pair_moments=pair_moments, certify=certify)


def stage_neg_rho_budget(scenario="het_linear", rhos=(-0.3, -0.2, -0.1, 0.0), budgets=(1, 2, 3, 4)):
    print("=== Lit-1: negative-ρ oracle budget sweep ===")
    ps = SCENARIOS[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    base = float(max(ps))
    edges = list(combinations(range(len(ps_f)), 2))
    rows = []
    summary = []
    for rho in rhos:
        for b in budgets:
            t0 = time.time()
            n_gain = 0
            best_gain = -1.0
            best_batch = None
            best_g = None
            n_infeas = 0
            for batch in combinations(edges, b):
                known = oracle_moments(ps, batch, "rho", rho=rho)
                opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=False)
                if not opt.get("feasible", True) or "guarantee" not in opt:
                    n_infeas += 1
                    continue
                gain = opt["guarantee"] - base
                if gain > 1e-9:
                    n_gain += 1
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_batch = batch
                    best_g = opt["guarantee"]
            n_batches = len(list(combinations(edges, b)))
            summary.append(
                {
                    "scenario": scenario,
                    "rho": rho,
                    "budget": b,
                    "n_batches": n_batches,
                    "n_infeasible": n_infeas,
                    "n_strict_gain": n_gain,
                    "best_gain": max(best_gain, 0.0) if best_g is not None else 0.0,
                    "best_guarantee": best_g if best_g is not None else base,
                    "best_batch": _pair_str(best_batch) if best_batch else None,
                    "seconds": round(time.time() - t0, 2),
                }
            )
            print(
                f"  rho={rho:+.2f} b={b}: gains={n_gain}, infeas={n_infeas}, "
                f"best_gain={summary[-1]['best_gain']:.4f}, batch={summary[-1]['best_batch']}"
            )
            # store only summary-level (full rows too heavy); optional best row
            rows.append(summary[-1])
    _write_csv(OUT / "lit_neg_rho_budget_summary.csv", rows)
    (OUT / "lit_neg_rho_budget_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # heatmap-like line plot
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    for rho in rhos:
        xs = [r["budget"] for r in summary if r["rho"] == rho]
        ys = [r["best_gain"] for r in summary if r["rho"] == rho]
        ax.plot(xs, ys, "o-", label=f"ρ={rho}")
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xlabel("query budget")
    ax.set_ylabel("best gain vs singleton")
    ax.set_title(f"Lit-1 · negative-ρ oracle · {scenario}")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "lit_neg_rho_budget_gains.png", dpi=160)
    plt.close(fig)
    return summary


def stage_triangle_rho_sweep(scenario="het_linear"):
    """Fix top triangle; sweep ρ; compare enum optimum vs tandem weights."""
    print("=== Lit-2: triangle ρ sweep + tandem weights ===")
    ps = SCENARIOS[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    base = float(max(ps))
    k = len(ps)
    tri = tuple(combinations(range(k - 3, k), 2))
    rows = []
    for rho in np.linspace(-0.4, 0.4, 17):
        known = oracle_moments(ps, tri, "rho", rho=float(rho))
        # Feasibility: all q must be Frechet-ok (already clipped)
        opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=False)
        maj = fixed_rule_bounds(ps_f, majority_payoff(k), pair_moments=known, certify=False)
        tw, tval = optimize_tandem_weights(ps, known)
        tg = guarantee_of_weights(ps_f, tw, known, certify=False)
        rows.append(
            {
                "rho": float(rho),
                "enum_guarantee": opt["guarantee"],
                "enum_gain": opt["guarantee"] - base,
                "enum_weights": ";".join(str(w) for w in opt["best_rule"].weights),
                "majority_lower": maj["minimum"],
                "tandem_surrogate": tval,
                "tandem_weights": ";".join(f"{x:.4f}" for x in tw),
                "tandem_guarantee": tg["minimum"],
                "tandem_gain": tg["minimum"] - base,
            }
        )
    _write_csv(OUT / "lit_triangle_rho_tandem.csv", rows)

    # certify endpoints of interest
    certs = {}
    for rho, tag in ((-0.3, "neg03"), (0.0, "indep"), (0.3, "pos03")):
        known = oracle_moments(ps, tri, "rho", rho=rho)
        opt = optimize_weights(ps_f, pair_moments=known, rules=rules, certify=True)
        tw, _ = optimize_tandem_weights(ps, known)
        tg = guarantee_of_weights(ps_f, tw, known, certify=True)
        certs[tag] = {
            "rho": rho,
            "moments": {f"{a}-{b}": known[(a, b)] for a, b in tri},
            "enum_exact": opt.get("exact_guarantee"),
            "enum_guarantee": opt["guarantee"],
            "enum_weights": [str(w) for w in opt["best_rule"].weights],
            "enum_certified": opt.get("all_lower_bounds_exactly_certified"),
            "tandem_weights": list(tw),
            "tandem_guarantee": tg["minimum"],
            "tandem_exact": tg.get("lower", {}).get("certificate", {}).get("primal_value")
            if tg.get("lower")
            else None,
            "best_single": str(max(ps)),
        }
    (OUT / "lit_triangle_rho_certs.json").write_text(json.dumps(certs, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    ax.plot([r["rho"] for r in rows], [r["enum_guarantee"] for r in rows], "o-", color="#c45c26", label="enum maximin")
    ax.plot([r["rho"] for r in rows], [r["tandem_guarantee"] for r in rows], "s--", color="#2a9d8f", label="tandem weights")
    ax.plot([r["rho"] for r in rows], [r["majority_lower"] for r in rows], "^:", color="#1f4e79", label="majority LB")
    ax.axhline(base, color="#666", ls="--", label="singleton")
    ax.set_xlabel("pairwise correlation ρ (oracle on top triangle)")
    ax.set_ylabel("accuracy guarantee")
    ax.set_title(f"Lit-2 · triangle ρ sweep · {scenario}")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "lit_triangle_rho_tandem.png", dpi=160)
    plt.close(fig)
    print("  certs:", {k: (v.get("enum_exact"), v.get("tandem_guarantee")) for k, v in certs.items()})
    return rows, certs


def _safe_eval(ps_f, known, rules, base):
    """Evaluate known moments; mark NaNs if the moment LP is infeasible."""
    opt = optimize_weights(
        ps_f, pair_moments=known if known else None, rules=rules, certify=False
    )
    if not opt.get("feasible", True) or "guarantee" not in opt:
        return {
            "guarantee": float("nan"),
            "gain": float("nan"),
            "majority_lower": float("nan"),
            "majority_upper": float("nan"),
            "majority_width": float("nan"),
            "weights": [],
            "rule_id": None,
            "infeasible": True,
        }
    maj = fixed_rule_bounds(
        ps_f, majority_payoff(len(ps_f)), pair_moments=known if known else None, certify=False
    )
    return {
        "guarantee": opt["guarantee"],
        "gain": opt["guarantee"] - base,
        "majority_lower": maj["minimum"] if maj.get("feasible") else float("nan"),
        "majority_upper": maj["maximum"] if maj.get("feasible") else float("nan"),
        "majority_width": (maj["maximum"] - maj["minimum"]) if maj.get("feasible") else float("nan"),
        "weights": [str(w) for w in opt["best_rule"].weights],
        "rule_id": opt["best_rule"].rule_id,
        "infeasible": False,
    }


def stage_strong_clique_adaptive(scenario="het_linear", horizon=10, rho=0.0):
    """Compare VWQ / reweight / strong-clique under product or fixed-ρ oracle."""
    print(f"=== Lit-3: strong-clique adaptive (rho={rho}) ===")
    ps = SCENARIOS[scenario]
    ps_f = _f(ps)
    rules = enumerate_rules(len(ps_f))
    base = float(max(ps))
    k = len(ps_f)
    order = list(np.argsort(ps_f))
    strong = set(order[-3:])
    strong_edges = [e for e in combinations(range(k), 2) if e[0] in strong and e[1] in strong]

    def score_trial(known, e):
        trial = dict(known)
        trial[e] = q_from_rho(ps_f[e[0]], ps_f[e[1]], rho) if rho != 0 else product_oracle(ps_f, e)
        opt = optimize_weights(ps_f, pair_moments=trial, rules=rules, certify=False)
        if not opt.get("feasible", True) or "guarantee" not in opt:
            return -1.0
        return opt["guarantee"]

    def run_strong_clique():
        remaining = list(combinations(range(k), 2))
        known = {}
        path = [{"step": 0, "edge": None, "policy": "strong_clique", **_safe_eval(ps_f, known, rules, base)}]
        for t in range(1, horizon + 1):
            if not remaining:
                break
            candidates = [e for e in remaining if e in strong_edges] or remaining
            best_e, best_s = None, None
            for e in candidates:
                score = score_trial(known, e)
                if best_s is None or score > best_s:
                    best_s, best_e = score, e
            known[best_e] = (
                q_from_rho(ps_f[best_e[0]], ps_f[best_e[1]], rho)
                if rho != 0
                else product_oracle(ps_f, best_e)
            )
            remaining = [e for e in remaining if e != best_e]
            path.append(
                {"step": t, "edge": f"{best_e[0]}-{best_e[1]}", "policy": "strong_clique",
                 **_safe_eval(ps_f, known, rules, base)}
            )
        return path

    def run_policy_rho(policy):
        remaining = list(combinations(range(k), 2))
        known = {}
        path = [{"step": 0, "edge": None, "policy": policy, **_safe_eval(ps_f, known, rules, base)}]
        from adaptive_policies import score_myopic_vwq, choose_edge

        for t in range(1, horizon + 1):
            if not remaining:
                break
            if policy == "myopic_vwq":
                # VWQ score can still run; skip edges that make moments infeasible later
                edge, _ = choose_edge(ps_f, known, remaining, rules, score_myopic_vwq)
                # if adding would be infeasible under rho oracle, pick best feasible among remaining
                trial = dict(known)
                trial[edge] = q_from_rho(ps_f[edge[0]], ps_f[edge[1]], rho) if rho != 0 else product_oracle(ps_f, edge)
                opt = optimize_weights(ps_f, pair_moments=trial, rules=rules, certify=False)
                if not opt.get("feasible", True) or "guarantee" not in opt:
                    scored = [(score_trial(known, e), e) for e in remaining]
                    scored = [x for x in scored if x[0] >= 0]
                    if not scored:
                        break
                    edge = max(scored, key=lambda x: x[0])[1]
            elif policy == "myopic_reweight":
                scored = [(score_trial(known, e), e) for e in remaining]
                scored = [x for x in scored if x[0] >= 0]
                if not scored:
                    break
                edge = max(scored, key=lambda x: x[0])[1]
            else:
                raise ValueError(policy)
            known[edge] = (
                q_from_rho(ps_f[edge[0]], ps_f[edge[1]], rho) if rho != 0 else product_oracle(ps_f, edge)
            )
            remaining = [e for e in remaining if e != edge]
            path.append(
                {"step": t, "edge": f"{edge[0]}-{edge[1]}", "policy": policy,
                 **_safe_eval(ps_f, known, rules, base)}
            )
        return path

    paths = {
        "myopic_vwq": run_policy_rho("myopic_vwq"),
        "myopic_reweight": run_policy_rho("myopic_reweight"),
        "strong_clique": run_strong_clique(),
    }
    rows = []
    summary = {}
    for name, path in paths.items():
        for r in path:
            rows.append(
                {
                    "rho": rho,
                    "policy": name,
                    "step": r["step"],
                    "edge": r.get("edge"),
                    "guarantee": r["guarantee"],
                    "gain": r["gain"],
                    "majority_width": r["majority_width"],
                }
            )
        first = next(
            (r["step"] for r in path if isinstance(r["gain"], (int, float)) and r["gain"] > 1e-9),
            None,
        )
        final = path[-1]["gain"]
        summary[name] = {
            "first_positive_gain_step": first,
            "final_gain": None if final != final else final,  # NaN check
            "path_edges": [r.get("edge") for r in path[1:]],
            "hit_infeasible": any(r.get("infeasible") for r in path),
        }
        fg = summary[name]["final_gain"]
        print(
            f"  {name}: first_gain={first}, final_gain={fg if fg is None else f'{fg:.4f}'}, "
            f"path={summary[name]['path_edges'][:6]}..."
        )

    tag = f"rho{str(rho).replace('-', 'm').replace('.', 'p')}"
    _write_csv(OUT / f"lit_adaptive_strong_{tag}.csv", rows)
    (OUT / f"lit_adaptive_strong_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    for name, path in paths.items():
        ax.plot([r["step"] for r in path], [r["guarantee"] for r in path], "o-", label=name)
    ax.axhline(float(max(ps)), color="#666", ls="--", label="singleton")
    ax.set_xlabel("step")
    ax.set_ylabel("weighted maximin")
    ax.set_title(f"Lit-3 · adaptive policies · {scenario} · ρ={rho}")
    ax.legend(fontsize=8)
    fig.savefig(OUT / f"lit_adaptive_strong_{tag}.png", dpi=160)
    plt.close(fig)
    return summary


def main():
    t0 = time.time()
    s1 = stage_neg_rho_budget("het_linear", rhos=(-0.35, -0.25, -0.15, -0.05, 0.0, 0.15), budgets=(1, 2, 3, 4))
    s2_rows, s2_certs = stage_triangle_rho_sweep("het_linear")
    s3a = stage_strong_clique_adaptive("het_linear", horizon=10, rho=0.0)
    s3b = stage_strong_clique_adaptive("het_linear", horizon=10, rho=-0.25)

    # peak gains
    peak = max(s1, key=lambda r: r["best_gain"])
    verification = {
        "module": "literature_experiments",
        "elapsed_seconds": round(time.time() - t0, 2),
        "lit1_peak": peak,
        "lit1_product_b3": next(r for r in s1 if r["rho"] == 0.0 and r["budget"] == 3),
        "lit2_certs": s2_certs,
        "lit3_product": s3a,
        "lit3_neg025": s3b,
        "status": "passed",
    }
    (OUT / "lit_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    record_run(
        stage="literature_experiments",
        command="python task_b2/part6_joint_design/literature_experiments.py",
        summary={
            "elapsed": verification["elapsed_seconds"],
            "peak_gain": peak["best_gain"],
            "peak_rho": peak["rho"],
            "peak_budget": peak["budget"],
            "strong_clique_first_gain_product": s3a["strong_clique"]["first_positive_gain_step"],
            "vwq_first_gain_product": s3a["myopic_vwq"]["first_positive_gain_step"],
            "strong_clique_first_gain_neg": s3b["strong_clique"]["first_positive_gain_step"],
        },
        note="Kuncheva-style neg-ρ, tandem weights, strong-clique heuristic.",
    )
    print("DONE", verification["elapsed_seconds"], "s peak_gain", peak["best_gain"], "at", peak)


if __name__ == "__main__":
    main()
