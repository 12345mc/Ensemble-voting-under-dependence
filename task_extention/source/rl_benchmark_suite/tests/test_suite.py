import unittest,tempfile,json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from itertools import combinations
from fractions import Fraction as F
from pairbench import *
from pairbench.benchmarks import generate_one,parse,reference,P5,P7,LAM
from pairbench import laws
from pairbench.core import edges,make_task,make_bank,bits
from pairbench.storage import save_bank,load_bank,audit_splits
from pairbench.proofs import check,verify
from pairbench.evaluation import TracePoint,episode_metrics,aggregate

class TestSuite(unittest.TestCase):
    def test_all_static_dynamic(self):
        for bid in ids():
            with self.subTest(bid=bid):
                b=Benchmark(bid);a=b.build_bank('fixture',seed=1,config={'static':True});self.assertTrue(b.validate(a).valid)
                cfg={'profile_count':1,'per_profile':4} if bid.startswith('b8_') else {} if b.name in ('b3_hidden','b3_biased','b3_shift','b4_redundancy','b34_mixed') else {'count':2}
                d=b.build_bank('train',seed=91,config=cfg);self.assertEqual(d,b.build_bank('train',seed=91,config=cfg));self.assertTrue(b.validate(d).valid)
                for t in d.tasks:
                    oracle=QueryOracle(t);self.assertEqual(oracle.marginals(),t.public_marginals());self.assertEqual(tuple(oracle.query(e) for e in edges(t.n)),t.full_moments())
    def test_hidden_and_near_miss(self):
        for n in (5,7):
            for T in combinations(range(n),3):
                t=make_task(n,laws.hidden(n,T),'hidden');q=dict(zip(edges(n),t.full_moments()));self.assertEqual(t.public_marginals(),(F(3,4),)*n)
                self.assertTrue(all(v==(F(1,2) if set(e)<=set(T) else F(7,12)) for e,v in q.items()))
                for missing in combinations(T,2):
                    alt=make_task(n,laws.hidden(n,T,missing),'near');self.assertEqual(alt.public_marginals(),t.public_marginals());a=dict(zip(edges(n),alt.full_moments()));self.assertEqual(a[missing],F(3,4));self.assertTrue(all(a[e]==v for e,v in q.items() if e!=missing))
                    obs={e:v for e,v in q.items() if e!=missing};r=check(t.public_marginals(),obs,F(7,8),F(1,100),'hidden_proof');self.assertEqual(r.status,'CONTINUE');self.assertTrue(verify(r,t.public_marginals(),obs,F(7,8),F(1,100),'hidden_proof'))
                obs={e:q[e] for e in combinations(T,2)};self.assertEqual(check(t.public_marginals(),obs,F(1),F(1,100),'hidden_proof').status,'PASS')
            a,b=Benchmark(f'b3_near_miss_{n}').build_bank('fixture',seed=0,config={'static':True}).tasks;self.assertEqual(a.metadata['triple'],b.metadata['triple']);self.assertEqual(sum(x!=y for x,y in zip(a.full_moments(),b.full_moments())),1)
    def test_hidden_strategy_and_redundancy(self):
        for n in (5,7):
            b=Benchmark(f'b3_hidden_{n}').build_bank('fixture',seed=0,config={'static':True});counts=[]
            for task in b.tasks:
                oracle=QueryOracle(task);p=oracle.marginals();obs={};s=n//2
                # Report balanced-block policy, then conditional candidate checks; no private T used.
                for e in list(combinations(range(s),2))+list(combinations(range(s,n),2)):
                    obs[e]=oracle.query(e)
                    if obs[e]==F(1,2):a,c=e;break
                for v in range(n):
                    if v in (a,c):continue
                    es=[tuple(sorted((a,v))),tuple(sorted((c,v)))];
                    if any(obs.get(e,F(1,2))!=F(1,2) for e in es):continue
                    for e in es:
                        if e not in obs:obs[e]=oracle.query(e)
                        if obs[e]!=F(1,2):break
                    if all(obs.get(e)==F(1,2) for e in es):break
                self.assertEqual(check(p,obs,F(1),F(1,100),'hidden_proof').status,'PASS');counts.append(len(obs))
            self.assertEqual(max(counts),n*n//4+1)
            if n==5:self.assertEqual(F(sum(counts),len(counts)),F(51,10))
            p=(F(3,4),)*n;obs={}
            for i in range(n-2):
                self.assertEqual(check(p,obs,F(3,4),F(1,100),'redundancy_proof').status,'CONTINUE');obs[(i,i+1)]=F(3,4)
            self.assertEqual(check(p,obs,F(3,4),F(1,100),'redundancy_proof').status,'PASS')
    def test_star_exact_witness(self):
        a=make_task(5,laws.star(),'star');b=make_task(5,laws.star(True),'witness');self.assertEqual(a.public_marginals(),tuple(map(F,['55/76','13/19','18/19','65/76','16/19'])));self.assertEqual(a.full_moments(),b.full_moments())
        def h(z):
            a,b,c,d,e=z;return -3+2*a-2*b+3*c+2*d+2*e+a*b-a*c-a*d-a*e+b*d+b*e-c*d-c*e-d*e
        total=F(0)
        for i,m in enumerate(a.law):
            z=bits(5,i);self.assertLessEqual(h(z),int(sum(x*y for x,y in zip(z,(1,1,3,1,1)))>F(7,2)));total+=h(z)*m
        self.assertEqual(total,F(37,38));self.assertEqual(b.law[int('00100',2)],F(2,76));self.assertEqual(b.law[int('11011',2)],F(4,76))
    def test_b1_b5_reference(self):
        for n in (5,7):
            for lam in LAM:
                t=generate_one(f'b5_threshold_{n}',Random(2),lam=lam,shuffle=True);p=t.public_marginals();q=dict(zip(edges(n),t.full_moments()));es=[tuple(e) for e in t.metadata['target_edges']];d=sum(1-p[i]-p[j]+q[i,j] for i,j in es)
                self.assertEqual(F(t.metadata['triangle_value']),max(F(4,5),1-d))
    def test_mixed_split_and_tampering(self):
        b=Benchmark('b8_mixed_5');seen=set();banks=[]
        for split in ('pilot','train','validation','test-id','test-conditional','test-ood'):
            bank=b.build_bank(split,seed=12,config={'profile_count':2,'per_profile':4,'exclude_keys':list(seen)});seen.update(canonical_key(t) for t in bank.tasks);banks.append(bank)
        self.assertEqual(audit_splits(banks),[]);self.assertTrue(audit_splits([banks[1],banks[1]]))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bank';save_bank(banks[1],path,benchmark_id=b.bid,seed=12,config={});self.assertEqual(load_bank(path).dataset_id,banks[1].dataset_id)
            f=path/'tasks.jsonl';f.write_text(f.read_text()+'\n');self.assertRaises(ValueError,load_bank,path)
    def test_permutation_and_competing(self):
        t=generate_one('b7_heterogeneous_7',Random(1),variant='competing',shuffle=True);p=t.public_marginals();q=dict(zip(edges(7),t.full_moments()))
        for T in t.metadata['triples']:
            self.assertTrue(all(1-p[i]-p[j]+q[i,j]==0 for i,j in combinations(T,2)))
        a=make_task(7,laws.transform(laws.star(),[0,1,2,3,4,None,None]),'a');law,perm=laws.permute(a.law,Random(5));b=make_task(7,law,'b');self.assertEqual(canonical_key(a),canonical_key(b))
    def test_adapter_and_metrics(self):
        registry=BenchmarkRegistry();host=HostTypes(BenchmarkSpec,ReferenceSpec,TaskSpec,TaskBank);register_external(registry,host,benchmark_ids=['b3_hidden_5']);b=registry.get('b3_hidden_5');bank=b.build_bank('fixture',seed=1,config={'static':True});self.assertTrue(b.validate(bank).valid);self.assertEqual(b.spec().n,5)
        self.assertRaises(ValueError,register_external,registry,host,benchmark_ids=['b3_hidden_7'])
        t=bank.tasks[0];es=list(combinations(t.metadata['triple'],2));pts=[TracePoint(None,F(3,4),F(3,4),F(1),'CONTINUE')]+[TracePoint(e,F(3,4),None,F(1),'CONTINUE') for e in es[:-1]]+[TracePoint(es[-1],F(1),F(1),F(1),'PASS')]
        row=episode_metrics(t,pts,status='certified',protocol='certification',full_value=F(1));self.assertEqual(row['target_completion_time'],3);self.assertEqual(aggregate([row],[F(1)])['mean_certified_cost'],'3');row['certification_pass']=False;self.assertIsNone(aggregate([row],[F(1)])['mean_certified_cost'])

if __name__=='__main__':unittest.main()
