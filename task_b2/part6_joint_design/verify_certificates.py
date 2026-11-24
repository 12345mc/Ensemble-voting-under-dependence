"""Independently check saved P6 rational LP certificates with stdlib arithmetic.

No solver is run. The small rule catalog is reconstructed from the analytical
K=3/K=5 classification, separately from the production margin-LP enumerator.
"""
from fractions import Fraction as F
from itertools import permutations, product
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classified_payoffs(k):
    if k == 3:
        representatives = [(3, 1, 1), (1, 1, 1)]
    elif k == 5:
        representatives = [(5, 1, 1, 1, 1), (1, 1, 1, 1, 1),
                           (3, 3, 1, 1, 1), (5, 3, 3, 1, 1),
                           (4, 2, 2, 2, 1), (3, 1, 1, 1, 1),
                           (3, 3, 3, 1, 1)]
    else:
        raise ValueError("Only K=3 and K=5 are classified here")
    states = list(product((0, 1), repeat=k))
    return {tuple(int(2 * sum(a*b for a, b in zip(w, z)) > sum(w)) for z in states)
            for rep in representatives for w in set(permutations(rep))}


def verify_bundle(bundle):
    ps = tuple(F(x) for x in bundle["ps"])
    k = len(ps)
    pairs = sorted((tuple(map(int, name.split("-"))), F(q))
                   for name, q in bundle["moments"].items())
    states = list(product((0, 1), repeat=k))
    features = [tuple([1, *z, *(z[i]*z[j] for (i, j), q in pairs)]) for z in states]
    rhs = (F(1), *ps, *(q for pair, q in pairs))
    expected = classified_payoffs(k)
    require(len(expected) == {3: 4, 5: 81}[k], "analytical rule catalog size")
    seen = set()
    values = []
    for row in bundle["certificates"]:
        payoff = tuple(row["payoff"])
        require(payoff in expected and payoff not in seen, "missing, duplicate, or invalid rule")
        seen.add(payoff)
        weights = tuple(F(v) for v in row["weights"])
        require(len(weights) == k and min(weights) >= 0 and sum(weights) == 1, "invalid weights")
        margins = [sum(w*z for w, z in zip(weights, state)) - F(1, 2) for state in states]
        require(all(v != 0 for v in margins), "weight witness has ties")
        require(tuple(int(v > 0) for v in margins) == payoff, "weight/payoff mismatch")
        require(row["rule_id"] == sum(v << i for i, v in enumerate(payoff)), "rule ID mismatch")
        cert = row["certificate"]
        x = tuple(F(v) for v in cert["distribution"])
        dual = tuple(F(v) for v in cert["dual"])
        require(len(x) == len(states) and len(dual) == len(rhs), "certificate dimensions")
        require(min(x) >= 0, "negative primal mass")
        require(all(sum(xi * a[j] for xi, a in zip(x, features)) == b for j, b in enumerate(rhs)),
                "primal moment constraint")
        require(all(sum(y*a for y, a in zip(dual, feature)) <= c for feature, c in zip(features, payoff)),
                "dual inequality")
        primal_value = sum(xi*c for xi, c in zip(x, payoff))
        dual_value = sum(y*b for y, b in zip(dual, rhs))
        require(primal_value == dual_value == F(cert["primal_value"]) == F(cert["dual_value"]),
                "primal-dual objective mismatch")
        values.append(primal_value)
    require(seen == expected, "incomplete rule catalog")
    optimum = max(values)
    require(optimum == F(bundle["exact_guarantee"]), "outer maximum mismatch")
    return {"verified": True, "rule_certificates": len(values), "exact_guarantee": str(optimum)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    args = parser.parse_args()
    paths = args.paths or [Path(__file__).parent / "results" / name for name in
                          ("top_triangle_rule_certificates.json", "star_rule_certificates.json")]
    for path in paths:
        print(path.name, json.dumps(verify_bundle(json.loads(path.read_text(encoding="utf8")))))
