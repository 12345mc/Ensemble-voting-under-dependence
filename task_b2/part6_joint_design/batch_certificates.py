"""Exact certificates for all 1/2/3-pair batches on the declared K5 vector.

A common law caps all 81 voting rules simultaneously. The matching lower
bound is a singleton, except for the top triangle, where a pointwise
polynomial bounds the top-three majority. Three-pair widths have two-copy
primal/dual certificates. HiGHS discovers candidates; Fraction checks every
constraint against the original rational inputs.
"""
from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path

from verify_certificates import classified_payoffs, require

PS = tuple(map(F, ("3/5", "13/20", "7/10", "3/4", "4/5")))
STATES = list(product((0, 1), repeat=5))
EDGES = list(combinations(range(5), 2))
TRIANGLE = ((2, 3), (2, 4), (3, 4))
UNARY = [[1] * 32] + [list(v) for v in zip(*STATES)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True) if x and y)


def pair_rows(batch):
    return [[z[i]*z[j] for z in STATES] for i, j in batch]


def width_problem(batch):
    matrix = [r + [0]*32 for r in UNARY] + [[0]*32 + r for r in UNARY]
    matrix += [r + [-v for v in r] for r in pair_rows(batch)]
    rhs = [F(1), *PS]*2 + [F(0)]*len(batch)
    objective = [-int(sum(z) >= 3) for z in STATES] + [int(sum(z) >= 3) for z in STATES]
    return matrix, rhs, objective


def triangle_lower_bound():
    # h(z)=2(z2+z3+z4)-2-(z2z3+z2z4+z3z4) <= majority(z2,z3,z4).
    require(all(2*sum(z[2:])-2-sum(z[i]*z[j] for i, j in TRIANGLE)
                <= int(sum(z[2:]) >= 2) for z in STATES), "triangle lower polynomial")
    return 2*sum(PS[2:])-2-sum(PS[i]*PS[j] for i, j in TRIANGLE)


def verify_batches(bundle):
    require(tuple(map(F, bundle["ps"])) == PS, "unexpected input vector")
    rules = classified_payoffs(5)
    require(len(rules) == 81, "incomplete rule class")
    expected = {batch for size in (1, 2, 3) for batch in combinations(EDGES, size)}
    seen, widths = set(), {}
    gain_batches = []
    for row in bundle["batches"]:
        batch = tuple(tuple(map(int, edge.split("-"))) for edge in row["batch"].split(";"))
        require(batch in expected and batch not in seen, "invalid or duplicate batch")
        seen.add(batch)
        law = tuple(map(F, row["upper_law"]))
        cap = F(row["maximin_product"])
        matrix = UNARY + pair_rows(batch)
        rhs = [F(1), *PS, *(PS[i]*PS[j] for i, j in batch)]
        require(len(law) == 32 and min(law) >= 0, "invalid common law")
        require(all(dot(r, law) == b for r, b in zip(matrix, rhs)), "common-law moments")
        require(all(dot(g, law) <= cap for g in rules), "common-law rule upper bound")
        lower = triangle_lower_bound() if batch == TRIANGLE else max(PS)
        require(cap == lower, "upper bound does not match constructive lower bound")
        if cap > max(PS):
            gain_batches.append(row["batch"])
        if len(batch) == 3:
            matrix, rhs, objective = width_problem(batch)
            cert = row["width_certificate"]
            x, y = tuple(map(F, cert["primal"])), tuple(map(F, cert["dual"]))
            require(len(x) == 64 and len(y) == len(rhs) and min(x) >= 0, "width dimensions/masses")
            require(all(dot(r, x) == b for r, b in zip(matrix, rhs)), "width primal moments")
            require(all(dot(col, y) <= c for col, c in zip(zip(*matrix), objective)), "width dual inequalities")
            require(dot(objective, x) == dot(rhs, y) == -F(row["worst_width"]), "width objective equality")
            widths[row["batch"]] = F(row["worst_width"])
    require(seen == expected, "incomplete 1/2/3-pair batch enumeration")
    minimum = min(widths.values())
    return {"verified": True, "product_batch_certificates": len(seen),
            "counts_by_batch_size": {str(k): sum(len(b) == k for b in seen) for k in (1, 2, 3)},
            "width_certificates": len(widths), "strict_gain_batches": sorted(gain_batches),
            "exact_triangle_guarantee": str(triangle_lower_bound()),
            "minimum_width": str(minimum),
            "width_minimizers": sorted(b for b, w in widths.items() if w == minimum),
            "triangle_width": str(widths["2-3;2-4;3-4"])}


def generate_batches(path):
    import numpy as np
    from scipy.optimize import linprog
    rules = sorted(classified_payoffs(5))
    rows = []
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    reconstruct = lambda v: F(float(v)).limit_denominator(1_000_000)
    for size in (1, 2, 3):
        for batch in combinations(EDGES, size):
            cap = triangle_lower_bound() if batch == TRIANGLE else max(PS)
            matrix = UNARY + pair_rows(batch)
            rhs = [F(1), *PS, *(PS[i]*PS[j] for i, j in batch)]
            answer = linprog(np.zeros(32), A_eq=matrix, b_eq=list(map(float, rhs)),
                             A_ub=rules, b_ub=[float(cap)]*81, method="highs", options=options)
            require(answer.success, "common-law LP failed: " + answer.message)
            row = {"batch": ";".join(f"{i}-{j}" for i, j in batch),
                   "maximin_product": str(cap), "upper_law": [str(reconstruct(v)) for v in answer.x]}
            if size == 3:
                matrix, rhs, objective = width_problem(batch)
                answer = linprog(objective, A_eq=matrix, b_eq=list(map(float, rhs)), method="highs", options=options)
                require(answer.success, "width LP failed: " + answer.message)
                x = list(map(reconstruct, answer.x))
                row["worst_width"] = str(-dot(objective, x))
                row["width_certificate"] = {"primal": list(map(str, x)),
                                            "dual": [str(reconstruct(v)) for v in answer.eqlin.marginals]}
            rows.append(row)
    bundle = {"ps": list(map(str, PS)), "indexing": "zero-based", "batches": rows}
    audit = verify_batches(bundle)
    path.write_text(json.dumps(bundle, indent=2), encoding="utf8")
    require(verify_batches(json.loads(path.read_text(encoding="utf8"))) == audit, "serialized audit mismatch")
    return bundle, audit


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--path", type=Path, default=Path(__file__).parent / "results" / "batch_certificates.json")
    args = parser.parse_args()
    audit = generate_batches(args.path)[1] if args.generate else verify_batches(json.loads(args.path.read_text(encoding="utf8")))
    print(json.dumps(audit, indent=2))
