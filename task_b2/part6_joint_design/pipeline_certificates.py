"""Independent exact witnesses for the expanded Part 6 pipeline.

Default / --verify: check the archived witnesses using only the Python stdlib.
--generate: use HiGHS to discover witnesses, then check all original rational
constraints and write the archive only after verification succeeds.

The archive covers 210 four-pair product-response batches on het_linear,
120 three-pair batches on het_spread, their 330 worst-answer majority widths,
30 single-pair product responses, three common-U adversaries, and the entire
top-triangle lambda path via three endpoint laws and affine interpolation.
Conditional product-response values are distinct from adversarial query values.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction as F
from itertools import combinations
import json
from pathlib import Path

import batch_certificates as bc
from verify_certificates import classified_payoffs, require

DEFAULT_PATH = Path(__file__).parent / "results" / "pipeline_exact_witnesses.json"
SCENARIOS = {
    "het_linear": bc.PS,
    "het_spread": tuple(map(F, ("11/20", "13/20", "7/10", "4/5", "9/10"))),
    "near_equal": tuple(map(F, ("17/25", "7/10", "18/25", "37/50", "19/25"))),
}
GROUPS = {
    "het_linear_b4": ("het_linear", 4, True),
    "het_spread_b3": ("het_spread", 3, True),
    "het_linear_b1": ("het_linear", 1, False),
    "het_spread_b1": ("het_spread", 1, False),
    "near_equal_b1": ("near_equal", 1, False),
}
KNOTS = (F(0), F(1, 31), F(1))
FORMULA = "max(4/5, (163-93*lambda)/200)"


def batch_key(batch):
    return ";".join(f"{i}-{j}" for i, j in batch)


def parse_batch(value):
    return tuple(tuple(map(int, edge.split("-"))) for edge in value.split(";"))


def moment_rhs(ps, batch, moments):
    require(len(batch) == len(moments), "pair-moment dimension")
    return [F(1), *ps, *moments]


def width_problem(ps, batch):
    matrix, _, objective = bc.width_problem(batch)
    return matrix, [F(1), *ps] * 2 + [F(0)] * len(batch), objective


def triangle_bound(ps, moments):
    # The polynomial is <= top-three majority on all 32 states.
    require(len(moments) == 3, "triangle requires three pair moments")
    return 2 * sum(ps[2:]) - 2 - sum(moments)


def lower_product(ps, batch):
    value = max(ps)
    if set(bc.TRIANGLE) <= set(batch):
        value = max(value, triangle_bound(ps, [ps[i]*ps[j] for i, j in bc.TRIANGLE]))
    return value


def lower_weights(ps, cap):
    if cap > max(ps):
        return ["0", "0", "1/3", "1/3", "1/3"]
    best = max(range(5), key=lambda i: ps[i])
    return [str(int(i == best)) for i in range(5)]


def verify_common_law(ps, batch, moments, cap, raw_law, rules):
    law = tuple(map(F, raw_law))
    require(len(law) == 32 and min(law) >= 0, "common-law dimensions/masses")
    matrix, rhs = bc.UNARY + bc.pair_rows(batch), moment_rhs(ps, batch, moments)
    require(all(bc.dot(row, law) == b for row, b in zip(matrix, rhs, strict=True)),
            "common-law moment constraints")
    require(all(bc.dot(rule, law) <= cap for rule in rules), "common-law rule upper bound")
    return law


def verify_width(ps, batch, row):
    matrix, rhs, objective = width_problem(ps, batch)
    cert = row["width_certificate"]
    x, y = tuple(map(F, cert["primal"])), tuple(map(F, cert["dual"]))
    require(len(x) == 64 and len(y) == len(rhs) and min(x) >= 0, "width dimensions/masses")
    require(all(bc.dot(a, x) == b for a, b in zip(matrix, rhs, strict=True)), "width primal constraints")
    require(all(bc.dot(a, y) <= c for a, c in zip(zip(*matrix), objective, strict=True)),
            "width dual inequalities")
    width = F(row["worst_width"])
    require(bc.dot(objective, x) == bc.dot(rhs, y) == -width, "width primal-dual equality")
    return width


def verify_group(name, group, rules):
    scenario, size, has_width = GROUPS[name]
    ps = SCENARIOS[scenario]
    require(group["scenario"] == scenario and group["batch_size"] == size, "group identity")
    require(tuple(map(F, group["ps"])) == ps, "unexpected group marginals")
    expected = set(combinations(bc.EDGES, size))
    values, widths, seen = {}, {}, set()
    for row in group["batches"]:
        batch = parse_batch(row["batch"])
        require(batch in expected and batch not in seen, "invalid or duplicate batch")
        seen.add(batch)
        cap = F(row["maximin_product"])
        moments = [ps[i]*ps[j] for i, j in batch]
        verify_common_law(ps, batch, moments, cap, row["upper_law"], rules)
        require(cap == lower_product(ps, batch), "upper bound differs from constructive lower bound")
        require(row["weights"] == lower_weights(ps, cap), "constructive rule mismatch")
        values[row["batch"]] = cap
        if has_width:
            widths[row["batch"]] = verify_width(ps, batch, row)
    require(seen == expected, "incomplete batch enumeration")
    maximum = max(values.values())
    optimal = sorted(key for key, value in values.items() if value == maximum)
    minimum = min(widths.values()) if widths else None
    minimizing = sorted(key for key, width in widths.items() if width == minimum)
    return {
        "verified": True, "product_batch_certificates": len(values),
        "width_certificates": len(widths),
        "maximin_values": dict(sorted(Counter(map(str, values.values())).items())),
        "maximum_product_value": str(maximum),
        "strict_gain_batches": sorted(key for key, value in values.items() if value > max(ps)),
        "optimal_reweight_batches": optimal,
        "minimum_width": str(minimum) if minimum is not None else None,
        "width_minimizers": minimizing,
        "optimal_sets_intersect": bool(set(optimal) & set(minimizing)) if widths else None,
    }


def lambda_moments(lam):
    ps = SCENARIOS["het_linear"]
    return [(1-lam)*ps[i]*ps[j] + lam*min(ps[i], ps[j]) for i, j in bc.TRIANGLE]


def lambda_value(lam):
    return max(F(4, 5), (163 - 93 * lam) / 200)


def verify_lambda_path(path, rules):
    ps = SCENARIOS["het_linear"]
    require(tuple(map(F, path["ps"])) == ps, "lambda-path marginals")
    require(parse_batch(path["batch"]) == bc.TRIANGLE, "lambda-path batch")
    require(path["formula"] == FORMULA, "lambda-path formula")
    require(tuple(F(row["lambda"]) for row in path["nodes"]) == KNOTS, "lambda knots/order")
    values = []
    for row, lam in zip(path["nodes"], KNOTS, strict=True):
        moments = lambda_moments(lam)
        require(tuple(map(F, row["moments"])) == tuple(moments), "lambda node moments")
        cap = F(row["maximin_exact"])
        require(cap == lambda_value(lam), "lambda node value")
        verify_common_law(ps, bc.TRIANGLE, moments, cap, row["upper_law"], rules)
        require(cap == max(max(ps), triangle_bound(ps, moments)), "lambda constructive lower bound")
        require(row["weights"] == lower_weights(ps, cap), "lambda constructive weights")
        values.append(cap)
    expected_segments = [
        {"left": "0", "right": "1/31", "active_lower_rule": "top_three_majority"},
        {"left": "1/31", "right": "1", "active_lower_rule": "singleton_5"},
    ]
    require(path["segments"] == expected_segments, "lambda interpolation segments")
    # Every moment is affine in lambda. Mixing adjacent endpoint laws therefore
    # produces a compatible law whose payoff for every rule is <= the affine
    # interpolation of endpoint caps. To certify the whole segment, not merely
    # sample it, verify the selected affine lower bound at BOTH endpoints and
    # its dominance over the alternative line there. Linearity propagates each
    # equality/inequality to every point of the closed segment.
    for index, (left, right) in enumerate(zip(KNOTS, KNOTS[1:])):
        for lam in (left, right):
            triangle = triangle_bound(ps, lambda_moments(lam))
            require(triangle == (163 - 93*lam)/200, "triangle affine formula")
            active = triangle if index == 0 else max(ps)
            alternative = max(ps) if index == 0 else triangle
            require(active >= alternative and active == lambda_value(lam), "active affine segment")
        require(values[index] == lambda_value(left) and values[index+1] == lambda_value(right),
                "endpoint caps disagree with interpolation")
    require((F(163, 200) - max(ps)) / F(93, 200) == F(1, 31), "strict-gain breakpoint")
    return {"verified": True, "formula": FORMULA, "knots": list(map(str, KNOTS)),
            "node_values": list(map(str, values)), "interpolation_segments": 2,
            "strict_gain_interval": "0 <= lambda < 1/31"}


def common_uniform_law(ps):
    law = [F(0)] * 32
    cuts = sorted({F(0), F(1), *ps})
    for left, right in zip(cuts, cuts[1:]):
        u = (left + right) / 2
        state = tuple(int(u < p) for p in ps)
        law[bc.STATES.index(state)] += right-left
    return law


def verify_pipeline(bundle):
    require(bundle["format_version"] == 1 and bundle["indexing"] == "zero-based", "archive format")
    require(set(bundle["groups"]) == set(GROUPS), "missing or additional groups")
    rules = sorted(classified_payoffs(5))
    require(len(rules) == 81, "complete K5 rule class")
    # Statewise inequality supplies the constructive triangle lower bound for
    # every moment vector used here, including the full lambda continuum.
    require(all(2*sum(z[2:])-2-sum(z[i]*z[j] for i, j in bc.TRIANGLE)
                <= int(sum(z[2:]) >= 2) for z in bc.STATES), "triangle lower polynomial")
    groups = {name: verify_group(name, bundle["groups"][name], rules) for name in GROUPS}
    require(set(bundle["marginal_adversaries"]) == set(SCENARIOS), "adversary scenarios")
    for scenario, ps in SCENARIOS.items():
        row = bundle["marginal_adversaries"][scenario]
        require(tuple(map(F, row["ps"])) == ps, "adversary marginals")
        cap = F(row["maximin_exact"])
        require(cap == max(ps), "adversary value")
        moments = [min(ps[i], ps[j]) for i, j in bc.EDGES]
        law = verify_common_law(ps, bc.EDGES, moments, cap, row["upper_law"], rules)
        require(law == tuple(common_uniform_law(ps)), "not the declared common-U law")
        require(row["pair_responses"] == {batch_key((edge,)): str(q)
                                         for edge, q in zip(bc.EDGES, moments, strict=True)},
                "adversarial pair responses")
    path_audit = verify_lambda_path(bundle["lambda_path"], rules)
    audit = {
        "verified": True, "groups": groups,
        "product_batch_certificates": sum(g["product_batch_certificates"] for g in groups.values()),
        "width_certificates": sum(g["width_certificates"] for g in groups.values()),
        "common_uniform_adversaries": 3, "lambda_path": path_audit,
        "scope": "Exact fixed-vector conditional product-response optima and worst-answer widths; "
                 "lambda interpolation covers [0,1]. No global adaptive-query optimality claim.",
    }
    if "audit" in bundle:
        require(bundle["audit"] == audit, "stored audit differs from recomputed certificates")
    return audit


def generate_pipeline(path=DEFAULT_PATH):
    import numpy as np
    from scipy.optimize import linprog
    rules = sorted(classified_payoffs(5))
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}

    def reconstruct(value):
        return F(float(value)).limit_denominator(1_000_000)

    def find_law(ps, batch, moments, cap):
        result = linprog(np.zeros(32), A_eq=bc.UNARY + bc.pair_rows(batch),
                         b_eq=list(map(float, moment_rhs(ps, batch, moments))),
                         A_ub=rules, b_ub=[float(cap)]*81, method="highs", options=options)
        require(result.success, "common-law LP failed: " + result.message)
        raw = [str(reconstruct(value)) for value in result.x]
        verify_common_law(ps, batch, moments, cap, raw, rules)
        return raw

    groups = {}
    for name, (scenario, size, has_width) in GROUPS.items():
        ps, rows = SCENARIOS[scenario], []
        for batch in combinations(bc.EDGES, size):
            cap = lower_product(ps, batch)
            row = {"batch": batch_key(batch), "maximin_product": str(cap),
                   "weights": lower_weights(ps, cap),
                   "upper_law": find_law(ps, batch, [ps[i]*ps[j] for i, j in batch], cap)}
            if has_width:
                matrix, rhs, objective = width_problem(ps, batch)
                result = linprog(objective, A_eq=matrix, b_eq=list(map(float, rhs)),
                                 method="highs", options=options)
                require(result.success, "width LP failed: " + result.message)
                x = list(map(reconstruct, result.x))
                row["worst_width"] = str(-bc.dot(objective, x))
                row["width_certificate"] = {"primal": list(map(str, x)),
                                            "dual": [str(reconstruct(v)) for v in result.eqlin.marginals]}
                verify_width(ps, batch, row)
            rows.append(row)
        groups[name] = {"scenario": scenario, "ps": list(map(str, ps)),
                        "batch_size": size, "batches": rows}
    ps = SCENARIOS["het_linear"]
    nodes = []
    for lam in KNOTS:
        moments, cap = lambda_moments(lam), lambda_value(lam)
        nodes.append({"lambda": str(lam), "moments": list(map(str, moments)),
                      "maximin_exact": str(cap), "weights": lower_weights(ps, cap),
                      "upper_law": find_law(ps, bc.TRIANGLE, moments, cap)})
    path_data = {"ps": list(map(str, ps)), "batch": batch_key(bc.TRIANGLE), "formula": FORMULA,
                 "nodes": nodes, "segments": [
                     {"left": "0", "right": "1/31", "active_lower_rule": "top_three_majority"},
                     {"left": "1/31", "right": "1", "active_lower_rule": "singleton_5"}]}
    adversaries = {}
    for name, ps in SCENARIOS.items():
        adversaries[name] = {"ps": list(map(str, ps)), "maximin_exact": str(max(ps)),
                             "upper_law": list(map(str, common_uniform_law(ps))),
                             "pair_responses": {batch_key((edge,)): str(min(ps[edge[0]], ps[edge[1]]))
                                                for edge in bc.EDGES}}
    bundle = {"format_version": 1, "indexing": "zero-based", "groups": groups,
              "marginal_adversaries": adversaries, "lambda_path": path_data}
    audit = verify_pipeline(bundle)
    bundle["audit"] = audit
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    require(verify_pipeline(json.loads(path.read_text(encoding="utf-8"))) == audit, "serialized audit mismatch")
    return bundle, audit


# Explicit aliases for callers that prefer names matching this module.
generate_pipeline_certificates = generate_pipeline
verify_pipeline_certificates = verify_pipeline


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate", action="store_true")
    mode.add_argument("--verify", action="store_true", help="Verify the archive (the default)")
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    result = generate_pipeline(args.path)[1] if args.generate else verify_pipeline(
        json.loads(args.path.read_text(encoding="utf-8")))
    # Keep CLI output compact; the JSON archive retains the complete optimal sets.
    summary = {"verified": result["verified"],
               "product_batch_certificates": result["product_batch_certificates"],
               "width_certificates": result["width_certificates"], "groups": {
                   key: {field: value[field] for field in
                         ("maximin_values", "minimum_width", "optimal_sets_intersect")}
                   for key, value in result["groups"].items()},
               "lambda_path": result["lambda_path"]}
    print(json.dumps(summary, indent=2))
