"""Independent validation for robust weighted majority voting (K=3,5).

This route enumerates all monotone self-dual Boolean truth tables first. It does
not import the production rule enumerator. Every accepted truth table receives
an integer weight witness checked without floating point. Numerical adversarial
LPs use an independently assembled moment matrix.
"""
from pathlib import Path
from itertools import product, combinations
from fractions import Fraction
from time import perf_counter
import argparse, csv, json, os, sys

import numpy as np
from scipy.optimize import linprog

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
OUT=BASE/'results'
OUT.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(BASE/'.matplotlib'))

def states(k):
    return np.array(list(product((0,1),repeat=k)),dtype=np.int64)

def enumerate_monotone_selfdual(k):
    """Complete exhaustive enumeration for K=3,5, with integer certificates.

    The first half of a truth table fixes the second by complementarity. The
    all-zero state must lose, leaving 2^(2^(K-1)-1) candidate truth tables.
    Monotonicity on every one-bit edge is necessary and sufficient globally.
    """
    if k not in (3,5): raise ValueError('Independent exhaustive route supports K=3,5')
    n=2**k;half=n//2
    masks=np.arange(2**(half-1),dtype=np.uint32)
    left=np.column_stack([np.zeros(len(masks),dtype=np.uint8),
                          ((masks[:,None]>>np.arange(half-1))&1).astype(np.uint8)])
    tables=np.column_stack([left,1-left[:,::-1]])
    keep=np.ones(len(tables),dtype=bool)
    for row in range(n):
        for bit in range(k):
            successor=row|(1<<bit)
            if row!=successor: keep &= tables[:,row]<=tables[:,successor]
    required={bytes(a) for a in tables[keep]}
    certified={};z=states(k)
    # Bounded search is not assumed exhaustive in weight space. Completeness
    # follows instead when witnesses cover every exhaustively found truth table.
    for integers in product(range(4),repeat=k):
        total=sum(integers)
        if not total: continue
        score=2*z@np.array(integers)-total
        if np.any(score==0): continue
        key=bytes((score>0).astype(np.uint8))
        assert key in required
        if key not in certified:
            certified[key]={'integer_weights':list(integers),
                            'weight_sum':total,
                            'normalized_weights':[f'{a}/{total}' for a in integers],
                            'integer_margin':int(abs(score).min()),
                            'payoff':list(key)}
    assert set(certified)==required, (k,len(required),len(certified))
    rules=[certified[key] for key in sorted(required)]
    summary={'K':k,'candidate_truth_tables':int(len(tables)),
             'monotone_selfdual_rules':len(rules),
             'all_have_exact_integer_weight_witnesses':True,
             'largest_witness_integer_weight':max(max(x['integer_weights']) for x in rules),
             'enumeration_order':'binary lexicographic; first coordinate is most significant bit',
             'rules':rules}
    (OUT/f'rules_k{k}.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    with (OUT/f'rules_k{k}.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f);writer.writerow(['rule_id','integer_weights','weight_sum','integer_margin','payoff'])
        for idx,r in enumerate(rules):
            writer.writerow([idx,';'.join(map(str,r['integer_weights'])),r['weight_sum'],r['integer_margin'],''.join(map(str,r['payoff']))])
    return summary

def moment_system(ps,pairs=None):
    z=states(len(ps));rows=[np.ones(len(z)),*z.T];rhs=[1,*ps]
    for (i,j),q in sorted((pairs or {}).items()):
        rows.append(z[:,i]*z[:,j]);rhs.append(q)
    return z,np.asarray(rows,float),np.asarray(rhs,float)

def direct_bounds(ps,payoff,pairs=None):
    _,a,b=moment_system(ps,pairs);c=np.asarray(payoff,float)
    output=[]
    for sign in (1,-1):
        r=linprog(sign*c,A_eq=a,b_eq=b,bounds=(0,None),method='highs',
                  options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if r.status==2:return None
        assert r.success,r.message
        d=r.eqlin.marginals
        diagnostics=[np.max(abs(a@r.x-b)),max(0,-r.x.min()),
                     max(0,np.max(a.T@d-sign*c)),abs(sign*c@r.x-b@d)]
        assert max(diagnostics)<1e-7,diagnostics
        output.append((float(c@r.x),r.x,diagnostics))
    return output

def mixture_moments(ps,lam):
    # Independently construct the full law, then obtain moments by summation.
    z=states(len(ps));p=np.asarray(ps)
    independent=np.prod(np.where(z,p,1-p),axis=1)
    common=np.zeros(len(z));cut=sorted({0.,1.,*ps})
    for left,right in zip(cut,cut[1:]):
        pattern=(p>(left+right)/2).astype(int)
        idx=int(pattern @ (2**np.arange(len(ps)-1,-1,-1)))
        common[idx]+=right-left
    law=(1-lam)*independent+lam*common
    pairs={(i,j):float(law@(z[:,i]*z[:,j])) for i,j in combinations(range(len(ps)),2)}
    return law,pairs

def rerun_prior():
    for part in range(1,5):sys.path.insert(0,str(ROOT/f'part{part}'))
    import independent_baseline, worst_case_dependence, correlation_bounds, run_experiments
    summaries={}
    for name,fn in [('part1',independent_baseline.verify),('part2',worst_case_dependence.verify),
                    ('part3',correlation_bounds.verify)]:
        start=perf_counter();current=fn();assert current['status']=='passed'
        original=json.loads((ROOT/name/'results/verification.json').read_text())
        assert current==original, name
        summaries[name]={'fresh_result':current,'identical_to_saved_result':True,'seconds':perf_counter()-start}
    start=perf_counter();current,*_=run_experiments.run_all(OUT/'part4_fresh_rerun')
    original=json.loads((ROOT/'part4/results/verification.json').read_text())
    assert current==original,'part4'
    summaries['part4']={'fresh_result':current,'identical_to_saved_result':True,'seconds':perf_counter()-start}
    (OUT/'prior_results_rerun.json').write_text(json.dumps(summaries,indent=2)+'\n',encoding='utf8')
    return summaries

def validate_cases(rule_sets):
    cases=[];rng=np.random.default_rng(20261025)
    maxerr=0.;solves=0
    for k in (3,5):
        z=states(k);rules=rule_sets[k]['rules'];equal=(z.sum(axis=1)>k/2).astype(int)
        ps_cases=[[.7]*k,list(np.linspace(.55,.85,k)),[0,1]+[.3]*(k-2),*[list(rng.integers(2,19,k)/20) for _ in range(8)]]
        for case_id,ps in enumerate(ps_cases):
            vals=[]
            for rule in rules:
                result=direct_bounds(ps,rule['payoff']);solves+=2;vals.append(result[0][0])
            err=abs(max(vals)-max(ps));maxerr=max(maxerr,err);assert err<1e-8
            # The same common-U law bounds every rule by max marginal accuracy.
            common,_=mixture_moments(ps,1)
            assert max(float(common@np.array(r['payoff'])) for r in rules)<=max(ps)+1e-12
            equal_min=direct_bounds(ps,equal)[0][0];solves+=2
            cases.append({'K':k,'case':f'marginal_{case_id}','p_vector':ps,'known_pairs':0,
                          'best_single':max(ps),'equal_weight_min':equal_min,
                          'robust_optimum':max(vals),'optimal_rule_ids':[i for i,v in enumerate(vals) if abs(v-max(vals))<1e-9]})
        for ps in ([.7]*k,list(np.linspace(.55,.85,k))):
            for lam in (0,.35,.7):
                law,pairs=mixture_moments(ps,lam)
                nested=[]
                for tag,chosen in [('chain',{key:q for key,q in pairs.items() if key[1]==key[0]+1}),('all',pairs)]:
                    vals=[]
                    for rule in rules:
                        result=direct_bounds(ps,rule['payoff'],chosen);solves+=2;vals.append(result[0][0])
                        actual=float(law@np.array(rule['payoff']))
                        assert result[0][0]-1e-9<=actual<=result[1][0]+1e-9
                    best=max(vals);eq=direct_bounds(ps,equal,chosen)[0][0];solves+=2
                    assert best>=max(max(ps),eq)-1e-9
                    if nested:assert best>=nested[-1]-1e-9
                    nested.append(best)
                    cases.append({'K':k,'case':f'lambda_{lam}_{tag}','p_vector':ps,'known_pairs':len(chosen),
                                  'best_single':max(ps),'equal_weight_min':eq,'robust_optimum':best,
                                  'optimal_rule_ids':[i for i,v in enumerate(vals) if abs(v-best)<1e-9]})
    result={'status':'passed','marginal_only_vectors':22,'pair_information_scenarios':24,
            'LP_objective_solves':solves,'max_marginal_only_optimality_error':maxerr,'cases':cases}
    (OUT/'independent_case_results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    with (OUT/'independent_case_results.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--skip-prior',action='store_true');parser.add_argument('--rules-only',action='store_true');args=parser.parse_args()
    rules={k:enumerate_monotone_selfdual(k) for k in (3,5)}
    summary={'rule_counts':{k:v['monotone_selfdual_rules'] for k,v in rules.items()}}
    if not args.rules_only:
        if not args.skip_prior:summary['prior_rerun']=rerun_prior()
        summary['validation']=validate_cases(rules)
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in summary.items() if k!='prior_rerun'},indent=2))

if __name__=='__main__':main()
