"""Pool the four generator holdouts with equal family weights and paired task intervals."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(folder):
    folds={}
    rows=[]
    for family in ("F1","F2","F3","F4"):
        res=json.loads((folder/"leave_family_out"/family/"results.json").read_text())
        folds[family]=dict(validation_selected=res["validation_selected"],means={
            k:v["mean"] for k,v in res["methods"].items()})
        for r in res["by_task"]:
            if r["family"]!=family:
                raise ValueError("incorrect held-out generator")
            costs=dict(r["costs"])
            costs["Validation-selected"]=costs[res["validation_selected"]]
            rows.append((r["id"],family,costs))
    if len(rows)!=64 or len({r[0] for r in rows})!=64:
        raise ValueError("tests must have disjoint instance IDs")
    groups=[np.flatnonzero([r[1]==f for r in rows]) for f in folds]
    rng=np.random.default_rng(51129)
    draws=np.column_stack([rng.choice(g,(10000,len(g))) for g in groups])
    costs={k:np.array([r[2][k] for r in rows]) for k in rows[0][2]}
    comparisons={}
    for learner in ("Double DQN","Neighbor","Validation-selected"):
        for baseline in ("Fixed (train)","Fixed (test oracle)","StrongThree","Triangle","VWQ"):
            diff=costs[baseline]-costs[learner]
            record={"saving":float(diff.mean())}
            if baseline!="Fixed (test oracle)":
                record["paired_ci95"]=np.quantile(diff[draws].mean(1),[.025,.975]).tolist()
            comparisons[f"{learner} vs {baseline}"]=record
    return dict(n_test=len(rows),train_per_fold=72,validation_per_fold=24,test_per_fold=16,
                methods={k:float(x.mean()) for k,x in costs.items()},differences=comparisons,by_family=folds)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    result=summarize(args.folder)
    (args.folder/"leave_family_out"/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))
