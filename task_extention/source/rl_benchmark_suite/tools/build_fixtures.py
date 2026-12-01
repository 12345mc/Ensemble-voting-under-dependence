"""Regenerate static banks in a NEW output directory; never overwrite existing fixtures."""
import argparse
from pathlib import Path
from random import Random
from pairbench.benchmarks import *
from pairbench.storage import save_bank

def build(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    for bid in ids():
        b=Benchmark(bid);name,n,e=parse(bid);r=Random(20261129)
        cfg={'shuffle':False}; tasks=[]
        if name in ('b3_hidden','b3_biased','b3_shift','b4_redundancy','b34_mixed'):
            bank=b.build_bank('fixture',seed=20261129,config={})
        elif name=='b8_mixed':
            cfg={'profile_count':1,'per_profile':4};bank=b.build_bank('pilot',seed=20261129,config=cfg);bank=make_bank('fixture',bank.tasks)
        else:
            if name=='b0_validity':vs=['a0','perfect','random','nested']
            elif name=='b3_near_miss':vs=['exact','near_miss']
            elif name=='b7_heterogeneous':vs=['strong','weak','redundant','competing']
            elif name=='b5_threshold':vs=list(LAM)
            elif name=='b5_general':vs=[F(0),F(1,31),F(35,100),F(1)]
            else:vs=[None]
            for v in vs:
                if name=='b3_near_miss':r=Random(42)
                tasks.append(generate_one(bid,r,variant=v if isinstance(v,str) else None,lam=v if isinstance(v,F) else None,shuffle=False))
            bank=make_bank('fixture',tasks)
        report=b.validate(bank)
        if not report.valid:raise ValueError((bid,report.errors))
        save_bank(bank,root/bid,benchmark_id=bid,seed=20261129,config={'fixture_recipe':'tools/build_fixtures.py'})
        print(bid,len(bank.tasks))
    # deliberately infeasible public histories, NEVER serialized as a TaskSpec
    cases=[]
    for n in (5,7):
        cases.append({'n':n,'p':['1/2']*n,'observed':[[[0,1],'3/20'],[[0,2],'3/20'],[[1,2],'3/20']],'expected':'INFEASIBLE','reason':'three variables each p=1/2 require sum q>=1/2; 9/20 violates'})
        cases.append({'n':n,'p':['3/4']*n,'observed':[[[0,1],'1/4']],'expected':'INVALID_FRECHET'})
    (root/'invalid_histories.json').write_text(dump(cases)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out');build(p.parse_args().out)
