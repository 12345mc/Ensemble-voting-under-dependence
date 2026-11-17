"""Cross-check the production P5 module against independent complete rules/LPs."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations, product
import sys,json
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
sys.path.insert(0,str(BASE.parent/'part5'))
from independent_verification import states, direct_bounds, OUT
import robust_weighted as rw

def main():
    summaries={};rule_sets={};boundary_counts={}
    for k in (3,5):
        independent=json.loads((OUT/f'rules_k{k}.json').read_text())['rules']
        expected={tuple(r['payoff']) for r in independent}
        actual=rw.enumerate_rules(k);rule_sets[k]=actual
        assert {r.payoff for r in actual}==expected
        z=states(k)
        for r in actual:
            assert sum(r.weights)==1 and min(r.weights)>=0
            score=[sum(w*int(a) for w,a in zip(r.weights,row))-F(1,2) for row in z]
            assert min(map(abs,score))==r.margin>0
            assert tuple(int(v>0) for v in score)==r.payoff
        # Exhaustively verify integer-grid boundary rules have a dominating
        # tie-free rule, using only integer state scores.
        matrix=np.array(list(expected),dtype=np.int8);ties=0
        for w in product(range(4),repeat=k):
            total=sum(w)
            if total==0:continue
            score=2*z@np.array(w)-total
            if not np.any(score==0):continue
            payoff=(score>0).astype(np.int8);ties+=1
            assert np.any(np.all(matrix>=payoff,axis=1))
            assert rw.weighted_payoff(tuple(F(a,total) for a in w))==tuple(payoff)
        boundary_counts[k]=ties
        summaries[k]={'rule_count':len(actual),'same_payoff_set_as_independent_enumerator':True,
                      'production_weight_certificates':'exactly verified','boundary_grid_cases':ties}
    data=json.loads((OUT/'independent_case_results.json').read_text())
    checks=[];maxerr=0;certified=0
    for item in data['cases']:
        k=item['K'];ps=tuple(F(str(v)) for v in item['p_vector']);pairs={}
        if item['known_pairs']:
            _,lam,tag=item['case'].split('_');lam=F(lam)
            pairs={(i,j):(1-lam)*ps[i]*ps[j]+lam*min(ps[i],ps[j]) for i,j in combinations(range(k),2)
                   if tag=='all' or j==i+1}
        answer=rw.optimize_weights(ps,pairs,rules=rule_sets[k],certify=True)
        assert answer['feasible'] and answer['all_lower_bounds_exactly_certified']
        exact_values=[F(x['certificate']['primal_value']) for x in answer['scores']]
        assert answer['optimum_comparison']=='exact'
        assert F(answer['exact_guarantee'])==max(exact_values)
        assert set(answer['optimal_rule_ids'])=={x['rule'].rule_id for x in answer['scores']
               if F(x['certificate']['primal_value'])==max(exact_values)}
        assert len(answer['scores'])==len(rule_sets[k]);certified+=len(answer['scores'])
        err=abs(answer['guarantee']-item['robust_optimum']);maxerr=max(maxerr,err);assert err<1e-8
        # Check the actual chosen rule's full range independently as well.
        r=answer['best_rule'];other=direct_bounds(ps,r.payoff,pairs)
        actual=rw.fixed_rule_bounds(ps,r.payoff,pairs,certify=True)
        assert actual['lower']['certificate']['verified']
        assert actual['upper']['certificate']['verified']
        assert abs(actual['minimum']-other[0][0])<1e-9
        assert abs(actual['maximum']-other[1][0])<1e-9
        checks.append({'K':k,'case':item['case'],'p_vector':[str(x) for x in ps],
                       'guarantee':answer['guarantee'],'crosscheck_error':err,
                       'best_rule_id':r.rule_id,'weights':[str(x) for x in r.weights]})
    # A positive-semidefinite pair-correlation matrix can still be impossible.
    invalid=rw.optimize_weights([F(1,2)]*3,{ij:F(3,20) for ij in combinations(range(3),2)})
    assert not invalid['feasible']
    # Distinguish a true exact optimizer from a float-tolerance tie set.
    close_ps=(F(7,10)+F(1,10**10),F(7,10),F(3,5))
    close=rw.optimize_weights(close_ps,certify=True)
    # Its input denominator exceeds the reconstruction cap. Rejecting the exact
    # certificate is correct; rounded certificate values must not be compared as
    # if they had passed exact feasibility verification.
    assert close['optimum_comparison']=='floating_point'
    assert close['exact_guarantee'] is None
    assert not close['all_lower_bounds_exactly_certified']
    assert close['best_rule'].payoff==tuple(states(3)[:,0])
    assert abs(close['guarantee']-float(max(close_ps)))<1e-12
    result={'status':'passed','rule_checks':summaries,
            'crosschecked_scenarios':len(checks),'exactly_certified_lower_LPs':certified,
            'max_robust_value_difference':maxerr,'infeasible_pair_input_detected':True,
            'exact_outer_ranking_and_optimal_sets':'verified in all 46 certified scenarios',
            'floating_near_tie_gain_1e_minus_10':'best classifier retained',
            'overlarge_denominator_certification':'correctly reported unverified',
            'cases':checks}
    (OUT/'production_crosscheck.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))

if __name__=='__main__':main()
