"""Independent LP/convex-hull checks on predetermined held-out states."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from exact_labels import Lattice, TOTAL
from label_tasks import EDGES, EPS, FULL, P, configure
from refine import hull_stop


def verify(job):
    root, folder, row = job
    configure(root)
    from rl_query.core import InformationState
    lat = Lattice(folder, row["q"])
    full = InformationState(P,tuple(zip(EDGES,lat.fq)))
    lp = lat.oracle.engine.solver.solve(full).exact_value
    if lp != F(int(lat.full_score),TOTAL):
        raise ArithmeticError(("full value",row["task_id"]))
    rng=np.random.default_rng(60013+row["index"])
    perm=rng.permutation(10)
    count=0
    for k in ((1,2,3) if row["index"]%4==0 else (1,2)):
        mask=FULL^sum(1<<int(e) for e in perm[:k])
        state=InformationState(P,tuple((edge,lat.fq[e]) for e,edge in enumerate(EDGES) if mask & 1<<e))
        result=(lat.oracle.engine.assess(state,EPS).status=="PASS") if k==1 else hull_stop(lat.oracle,state)
        if result != (mask in row["passing"]):
            raise ArithmeticError(("public stopping state",row["task_id"],mask))
        count+=1
    return count


def worst_example(root, rows):
    configure(root)
    from rl_query.core import InformationState
    from rl_query.solver.certification import Certifier
    row=next(r for r in rows if r["family"]=="F2" and r["passing"]==[FULL])
    q=tuple(F(v,120) for v in row["q"])
    cert=Certifier()
    witnesses=[]
    for i,edge in enumerate(EDGES):
        partial=InformationState(P,tuple((e,v) for j,(e,v) in enumerate(zip(EDGES,q)) if j!=i))
        bounds=cert.moments.interval(partial,edge)
        value=cert.solver.solve(partial).exact_value
        upper,answer=max((cert.solver.solve(partial.reveal(edge,x)).exact_value,x)
                         for x in (bounds.lower,bounds.upper))
        if upper-value<=EPS:
            raise AssertionError("all ten edges should be necessary")
        witnesses.append(dict(omitted_pair=[e+1 for e in edge],public_value=str(value),
            replacement_q=str(answer),completion_value=str(upper),gap=str(upper-value)))
    return dict(task=row["task_id"],p=list(map(str,P)),q=list(map(str,q)),epsilon=str(EPS),
                edge_order=[[i+1,j+1] for i,j in EDGES],nine_query_witnesses=witnesses)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","facets","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--exrl-root",required=True)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    bank=json.loads(args.data.read_text())["tasks"]
    test=[r for r in bank if r["split"]=="test"]
    # The same public observations must give the same answer, across all splits/families.
    shared={}
    for r in bank:
        passing=set(r["passing"])
        for mask in range(FULL+1):
            key=(mask,tuple(q for e,q in enumerate(r["q"]) if mask & 1<<e))
            if shared.setdefault(key,mask in passing) != (mask in passing):
                raise ArithmeticError("public status differs across hidden tasks")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks=list(pool.map(verify,[(args.exrl_root,args.facets,r) for r in test]))
    result=dict(tasks=len(bank),masks_per_task=FULL+1,distinct_public_states=len(shared),
                exact_labels=len(bank)*(FULL+1),unresolved=sum(len(r["unresolved"]) for r in bank),
                independent_test_full_values=len(checks),independent_test_partial_stops=sum(checks))
    print(result)
    args.out.write_text(json.dumps(result,indent=2),encoding="utf8")
    example=worst_example(args.exrl_root,test)
    args.out.with_name("worst_case.json").write_text(json.dumps(example,indent=2),encoding="utf8")
