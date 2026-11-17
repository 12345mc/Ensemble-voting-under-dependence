"""Reproduce Part 5 finite robust design and save exact certificates."""
from fractions import Fraction as F
from itertools import combinations, permutations
from pathlib import Path
import csv, json, os
import numpy as np
from robust_weighted import (enumerate_rules, enumeration_audit, weighted_payoff,
    fixed_rule_bounds, optimize_weights, shared_uniform_law, state_table,
    minimal_winning_coalitions)

BASE=Path(__file__).resolve().parent
SEED=20261025


def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def exact_moments(law,k):
    z=state_table(k)
    ps=tuple(sum(v*int(row[i]) for v,row in zip(law,z)) for i in range(k))
    qs={(i,j):sum(v*int(row[i]*row[j]) for v,row in zip(law,z)) for i,j in combinations(range(k),2)}
    return ps,qs


def mixture_moments(ps,lam):
    return {(i,j):(1-lam)*ps[i]*ps[j]+lam*min(ps[i],ps[j]) for i,j in combinations(range(len(ps)),2)}


def analytic_k5_classes():
    representatives={
        'single_classifier':(5,1,1,1,1),
        'no_winning_pair':(1,1,1,1,1),
        'one_winning_pair':(3,3,1,1,1),
        'two_edge_star':(5,3,3,1,1),
        'three_edge_star':(4,2,2,2,1),
        'four_edge_star':(3,1,1,1,1),
        'triangle':(3,3,3,1,1),
    }
    rows=[];classified={}
    for name,weights in representatives.items():
        payoffs={}
        for perm in set(permutations(weights)):
            payoff=weighted_payoff(tuple(F(x,sum(perm)) for x in perm))
            ruleid=sum(v<<i for i,v in enumerate(payoff))
            payoffs[ruleid]=perm
        rows.append({'type':name,'representative_unnormalized':';'.join(map(str,weights)),
                     'labeled_rules':len(payoffs)})
        for ruleid,perm in payoffs.items():
            assert ruleid not in classified
            classified[ruleid]={'type':name,'integer_weights':perm}
    assert set(classified)=={r.rule_id for r in enumerate_rules(5)}
    return rows,classified


def odd_subset_ids(k):
    z=state_table(k);ids=set()
    for size in range(1,k+1,2):
        for J in combinations(range(k),size):
            c=tuple(int(row[list(J)].sum()>size//2) for row in z)
            ids.add(sum(v<<i for i,v in enumerate(c)))
    return ids


def scenarios():
    out=[]
    for k in (3,5):
        for name,ps in [('equal70',(F(7,10),)*k),
                        ('heterogeneous',tuple(F(3,5)+F(i,20) for i in range(k)))]:
            out.append((f'{name}_K{k}_marginals',ps,{},None))
            for lam in (F(0),F(1,5)):
                q=mixture_moments(ps,lam)
                out.append((f'{name}_K{k}_pairs_lambda{lam}',ps,q,None))
    # Nested constraints on a single five-classifier scenario.
    ps=tuple(F(3,5)+F(i,20) for i in range(5));qs=mixture_moments(ps,F(0))
    chain={ij:q for ij,q in qs.items() if ij[1]==ij[0]+1}
    out.append(('heterogeneous_K5_chain',ps,chain,None))
    # Explicit illustrative example found by a documented, seeded finite search.
    metadata=json.loads((BASE/'search_example.json').read_text())
    counts=metadata['counts'];law=tuple(F(c,sum(counts)) for c in counts)
    ps,qs=exact_moments(law,5)
    out.append(('constructed_star_example',ps,qs,law))
    return out


def run_all(out=None):
    out=BASE/'results' if out is None else Path(out);out.mkdir(parents=True,exist_ok=True)
    classes,classified=analytic_k5_classes();save_csv(out/'k5_rule_classes.csv',classes)
    for k in (3,5):
        audit=enumeration_audit(k)
        (out/f'enumeration_k{k}.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
        (out/f'rules_k{k}.json').write_text(json.dumps([
            {'rule_id':r.rule_id,'weights':[str(w) for w in r.weights],
             'payoff':r.payoff,'margin':str(r.margin),
             'minimal_winning_coalitions':minimal_winning_coalitions(r)}
            for r in enumerate_rules(k)],indent=2),encoding='utf8')
    results=[];certificates={};optimal_distributions=[];scores_csv=[]
    moments_csv=[];exact_count=0
    for name,ps,qs,reference_law in scenarios():
        k=len(ps);r=optimize_weights(ps,qs,certify=True)
        assert r['feasible'] and r['all_lower_bounds_exactly_certified']
        best=F(r['exact_guarantee']);rule=r['best_rule']
        uniform=weighted_payoff((F(1,k),)*k)
        equal=fixed_rule_bounds(ps,uniform,qs,certify=True)
        assert equal['lower']['certificate']['verified'] and equal['upper']['certificate']['verified']
        eqval=F(equal['lower']['certificate']['primal_value'])
        subsets=odd_subset_ids(k)
        subsetbest=max(F(x['certificate']['primal_value']) for x in r['scores'] if x['rule'].rule_id in subsets)
        assert best>=max(ps) and best>=eqval and best>=subsetbest
        if not qs:
            assert best==max(ps)
            common=shared_uniform_law(ps)
            assert all(sum(a*b for a,b in zip(common,t.payoff))<=max(ps) for t in enumerate_rules(k))
        if k==3:assert best==max(max(ps),eqval)
        optimal=[x for x in r['scores'] if x['rule'].rule_id in r['optimal_rule_ids']]
        if reference_law is not None:
            actual=sum(a*b for a,b in zip(reference_law,rule.payoff))
            assert actual>=best
        else:actual=None
        row={'scenario':name,'K':k,'p_vector':';'.join(map(str,ps)),
             'known_pairs':len(qs),'best_single':float(max(ps)),
             'uniform_lower':float(eqval),'best_odd_subset_lower':float(subsetbest),
             'optimal_lower':float(best),'optimal_lower_exact':str(best),
             'weights':';'.join(map(str,rule.weights)),
             'rule_type':classified[rule.rule_id]['type'] if k==5 else ('majority3' if rule.payoff==uniform else 'single_classifier'),
             'optimal_rule_count':len(optimal),'all_rules_exactly_certified':True,
             'reference_accuracy':float(actual) if actual is not None else ''}
        results.append(row)
        certificates[name]={'p':[str(x) for x in ps],
            'pairs':{f'{i},{j}':str(q) for (i,j),q in qs.items()},
            'global_maximum':str(best),'all_rule_minima':[
                {'rule_id':x['rule'].rule_id,**x['certificate']} for x in r['scores']],
            'uniform_lower':equal['lower']['certificate'],
            'uniform_upper_negative_objective':equal['upper']['certificate']}
        exact_count+=len(r['scores'])+2
        for x in r['scores']:
            scores_csv.append({'scenario':name,'rule_id':x['rule'].rule_id,
                              'minimum_exact':x['certificate']['primal_value'],
                              'minimum':x['value'],'is_optimal':x in optimal})
        winner=next(x for x in r['scores'] if x['rule'].rule_id==rule.rule_id)
        if name=='constructed_star_example':
            # One adversarial law upper-bounds ALL rules: an exact saddle point.
            saddle_law=tuple(F(v) for v in winner['certificate']['distribution'])
            saddle_scores={str(t.rule_id):str(sum(a*b for a,b in zip(saddle_law,t.payoff)))
                           for t in enumerate_rules(k)}
            assert max(map(F,saddle_scores.values()))==best
            saddle={'value':str(best),'rule_id':rule.rule_id,
                    'weights':[str(w) for w in rule.weights],
                    'lower_bound_certificate':winner['certificate'],
                    'common_adversarial_distribution':[str(v) for v in saddle_law],
                    'all_rule_accuracies_under_common_law':saddle_scores,
                    'verified':True}
            (out/'star_saddle_certificate.json').write_text(json.dumps(saddle,indent=2),encoding='utf8')
        for z,mass in zip(state_table(k),winner['certificate']['distribution']):
            optimal_distributions.append({'scenario':name,'state':''.join(map(str,z)),
                                          'probability_exact':mass,'probability':float(F(mass))})
        for (i,j),q in qs.items():
            moments_csv.append({'scenario':name,'i':i+1,'j':j+1,'q_exact':str(q),'q':float(q)})
    save_csv(out/'design_comparison.csv',results)
    save_csv(out/'all_rule_minima.csv',scores_csv)
    save_csv(out/'optimal_worst_case_distributions.csv',optimal_distributions)
    save_csv(out/'pair_moments.csv',moments_csv)
    (out/'exact_certificates.json').write_text(json.dumps(certificates,indent=2),encoding='utf8')
    # Independent rule catalog produced by a separate all-Boolean-functions path.
    independent=[]
    for k in (3,5):
        f=BASE.parent/'part5_validation'/'results'/f'rules_k{k}.json'
        if f.exists():
            data=json.loads(f.read_text())
            entries=data['rules'] if isinstance(data,dict) else data
            assert {tuple(x['payoff']) for x in entries}=={r.payoff for r in enumerate_rules(k)}
            independent.append(k)
    # No timing or selection-based discovery claims are drawn from these cases.
    summary={'status':'passed','scenario_count':len(results),
             'rule_counts':{'K3':len(enumerate_rules(3)),'K5':len(enumerate_rules(5))},
             'analytic_k5_classification_matches_DFS':True,
             'independent_Boolean_catalog_matches':independent,
             'exact_inner_LP_certificates':exact_count,
             'all_scenario_global_optima_compared_as_Fractions':True,
             'scope':'Nonnegative normalized strict-majority voting, ties get zero guaranteed credit. All stated optimizers are tie-free.',
             'constructed_example_selection':json.loads((BASE/'search_example.json').read_text())}
    (out/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    make_figure(results,out)
    return summary,results


def make_figure(results,out):
    os.environ['MPLCONFIGDIR']=str(BASE/'.matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen=[x for x in results if x['scenario'] in
            ('equal70_K5_marginals','equal70_K5_pairs_lambda0',
             'heterogeneous_K5_pairs_lambda0','constructed_star_example')]
    labels=['Marginals only\nequal p = 0.70','Pairwise independent\nequal p = 0.70',
            'Pairwise independent\nunequal p','Constructed example\nunequal p and pairs']
    fig,ax=plt.subplots(figsize=(10.8,4.3),layout='constrained')
    x=np.arange(len(chosen));width=.19
    for j,(key,label,color) in enumerate([
        ('uniform_lower','Uniform majority','#a9b4be'),('best_single','Best single','#ef9d32'),
        ('best_odd_subset_lower','Best odd subset','#24a493'),('optimal_lower','Robust weighted optimum','#2264ad')]):
        bars=ax.bar(x+(j-1.5)*width,[r[key] for r in chosen],width,label=label,color=color)
        ax.bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
    ax.set_xticks(x,labels);ax.set_ylim(0,1.10);ax.set_ylabel('Guaranteed accuracy')
    ax.set_title('K = 5: guarantees under the same information constraints',pad=62)
    ax.legend(ncol=2,fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.01))
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.savefig(out/'robust_design_comparison.png',dpi=220)
    fig.savefig(out/'robust_design_comparison.svg');plt.close(fig)


if __name__=='__main__':
    summary,rows=run_all()
    print(json.dumps({k:v for k,v in summary.items() if k!='constructed_example_selection'},indent=2))
    for r in rows:print(r['scenario'],r['optimal_lower_exact'],r['weights'])
