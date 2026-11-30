"""Enumerate exact rational facets for the feasible (p,q) polytope and voting-rule epigraphs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import reduce
from itertools import permutations, product
from math import gcd, lcm
from pathlib import Path

from label_tasks import EDGES, configure

STATES = list(product((0,1), repeat=5))
FEATURES = [[1,*s,*(s[i]*s[j] for i,j in EDGES)] for s in STATES]


def orbits(root):
    configure(root)
    from rl_query.solver.rules import rules_for
    games = {tuple(r.payoff) for r in rules_for(5)}
    group = list(permutations(range(5)))
    transforms = [[sum(s[p[i]] << (4-i) for i in range(5)) for s in STATES] for p in group]
    remaining = set(games)
    out = []
    while remaining:
        base = min(remaining)
        members = {tuple(base[i] for i in tr):perm for tr,perm in zip(transforms,group)}
        remaining.difference_update(members)
        out.append((base, list(members.values())))
    if sum(len(m) for _,m in out) != len(games):
        raise AssertionError("rule catalogue is not permutation closed")
    return out


def integers(row):
    den = lcm(*(x.denominator for x in row))
    vals = [int(x*den) for x in row]
    divisor = reduce(gcd, vals)
    return [v//divisor for v in vals]


def compute(args):
    import cdd.gmp as cdd
    index, game, out_dir = args
    name = out_dir / f"facets-{index}.json"
    if name.exists():
        return index,len(json.loads(name.read_text()))
    generators = FEATURES if game is None else [[*row,g] for row,g in zip(FEATURES,game)] + [[0]*16+[1]]
    rep = cdd.matrix_from_array(generators,rep_type=cdd.RepType.GENERATOR)
    poly = cdd.polyhedron_from_matrix(rep)
    rows = cdd.copy_inequalities(poly).array
    retained = [integers(row) for row in rows if game is None or row[-1]>0]
    if not retained or any(sum(a*b for a,b in zip(row,g)) < 0 for row in retained for g in generators):
        raise ArithmeticError("invalid facet")
    name.write_text(json.dumps(retained,separators=(",",":")),encoding="utf8")
    return index,len(retained)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exrl-root",required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    reps=orbits(args.exrl_root)
    (args.cache/"orbits.json").write_text(json.dumps(reps),encoding="utf8")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(compute,(i,base,args.cache)) for i,base in [("moments",None),*enumerate(b for b,_ in reps)]]
        for job in as_completed(jobs):
            print(job.result(),flush=True)


if __name__=="__main__":
    main()
