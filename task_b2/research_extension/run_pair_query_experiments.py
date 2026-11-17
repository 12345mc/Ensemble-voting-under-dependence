"""Reproducible experiments for the separate pair-query research module."""
from pathlib import Path
from itertools import combinations
import csv, json, os, sys

BASE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE / '.matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pair_query import (AUDIT, moment_polytope, solve, accuracy_range,
                        worst_remaining_width, choose_query, rational_certificate)
sys.path.insert(0, str(BASE.parent / 'part4'))
from ensemble_lp import reference_mixture, majority_bounds

OUT = BASE / 'results'
OUT.mkdir(exist_ok=True)


def save_csv(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def close(x,y):
    assert abs(float(x)-float(y)) <= 1e-7,(x,y)


def validate_two_copy():
    counts = {"independent_range_comparisons":0, "attaining_response_checks":0,
              "sampled_response_upper_bound_checks":0, "bounded_noise_response_checks":0}
    rng=np.random.default_rng(20261025)
    for k in (3,5,7):
        for case in range(4):
            law=rng.dirichlet(np.ones(2**k))
            z=moment_polytope([.5]*k).states
            ps=z.T@law; pairs=list(combinations(range(k),2))
            known={e:float((z[:,e[0]]*z[:,e[1]])@law) for e in pairs[:min(case,len(pairs)-1)]}
            P=moment_polytope(ps,known)
            lo,hi=accuracy_range(P)
            other=majority_bounds(ps,known)
            close(lo,other.minimum);close(hi,other.maximum)
            counts['independent_range_comparisons']+=1
            empty=worst_remaining_width(P)
            close(empty['width'],hi-lo)
            query=next(e for e in pairs if e not in known)
            result=worst_remaining_width(P,[query])
            h=z[:,query[0]]*z[:,query[1]]
            close(h@result['plus'],h@result['minus'])
            observed={**known,query:result['response'][0]}
            a,b=accuracy_range(moment_polytope(ps,observed))
            close(b-a,result['width'])
            counts['attaining_response_checks']+=1
            # Every feasible sampled response must yield a width no larger than
            # the two-copy optimum. Mix witnesses and the known reference law.
            for t in np.linspace(0,1,5):
                w=t*result['plus']+(1-t)*law
                q=float(h@w)
                a,b=accuracy_range(moment_polytope(ps,{**known,query:q}))
                assert b-a<=result['width']+1e-7
                counts['sampled_response_upper_bound_checks']+=1
            noisy=worst_remaining_width(P,[query],.02)
            y=noisy['response'][0]
            band=(max(0,y-.02),min(1,y+.02))
            a,b=accuracy_range(moment_polytope(ps,{**known,query:band}))
            close(b-a,noisy['width'])
            assert noisy['width']>=result['width']-1e-7
            counts['bounded_noise_response_checks']+=1
    return counts


def synergy():
    ps=[.55,.65,.70,.80,.90]
    P=moment_polytope(ps)
    certificates={}
    e,f=(0,1),(1,2)
    for name,batch in [('empty',()),('e',(e,)),('f',(f,)),('ef',(e,f))]:
        certificates[name]=rational_certificate(worst_remaining_width(P,batch))
    pairs=list(combinations(range(5),2))
    for i,pair in enumerate(pairs):
        cert=rational_certificate(worst_remaining_width(P,[pair]))
        assert cert['exact_width']=='7/15'
        certificates[f'single_{i}']=cert
    assert certificates['empty']['exact_width']=='7/15'
    assert certificates['ef']['exact_width']=='5/12'
    rational_rhs=['1','11/20','13/20','7/10','4/5','9/10']*2
    for cert in certificates.values():
        assert cert['b'][:12] == rational_rhs
        assert all(value=='0' for value in cert['b'][12:])
    best,score,records=choose_query(P,budget=2)
    close(score,5/12)
    save_csv('batch_design_scores.csv',[{'pairs_1based':str(tuple((i+1,j+1) for i,j in batch)),
        'worst_remaining_width':value} for batch,value in records])
    (OUT/'exact_synergy_certificates.json').write_text(json.dumps(certificates,indent=2),encoding='utf8')
    result={'marginals':ps,'initial_width':'7/15','every_single_query_width':'7/15',
            'query_e_1based':[1,2],'query_f_1based':[2,3],'two_query_width':'5/12',
            'guaranteed_width_reduction':'1/20','diminishing_returns':'violated',
            'batch_budget_2_candidates':len(records),'exact_certificates':len(certificates)}
    (OUT/'synergy_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


def run_policy(ps,oracle,actual,policy,steps,scenario,run=0):
    known={}; pairs=list(combinations(range(len(ps)),2))
    rng=np.random.default_rng(20261025+run)
    random_order=[pairs[i] for i in rng.permutation(len(pairs))]
    rows=[];scores=[];selected=[]
    previous=None;certified=None
    for step in range(steps+1):
        P=moment_polytope(ps,known);lo,hi=accuracy_range(P)
        assert lo<=actual+1e-7<=hi+2e-7
        if previous is not None:assert hi-lo<=previous+1e-7
        if certified is not None:assert hi-lo<=certified+1e-7
        previous=hi-lo
        rows.append({'scenario':scenario,'K':len(ps),'policy':policy,'run':run,'queries':step,
                     'minimum':lo,'maximum':hi,'width':hi-lo,'actual_accuracy':actual,
                     'selected_pairs_1based':str([(i+1,j+1) for i,j in selected])})
        if step==steps:break
        candidates=[e for e in pairs if e not in known]
        if policy=='vote_width':
            batch,certified,records=choose_query(P)
            pair=batch[0]
            for batch,score in records:
                e=batch[0]
                scores.append({'scenario':scenario,'step_before_query':step,
                    'candidate_i':e[0]+1,'candidate_j':e[1]+1,'worst_remaining_width':score,
                    'selected':e==pair})
        elif policy=='widest_pair':
            vals=[]
            for e in candidates:
                h=P.states[:,e[0]]*P.states[:,e[1]]
                a=solve(h,P.B,P.b,P.G,P.d);b=solve(-h,P.B,P.b,P.G,P.d)
                vals.append((e,-b.fun-a.fun))
            maximum=max(v for _,v in vals)
            pair=next(e for e,v in vals if v>=maximum-1e-9);certified=None
        elif policy=='lexicographic':pair=candidates[0];certified=None
        elif policy=='random':pair=next(e for e in random_order if e not in known);certified=None
        else:raise ValueError(policy)
        # Oracle access occurs only AFTER selecting the query from current P.
        known[pair]=oracle[pair]
        selected.append(pair)
    return rows,scores


def experiments():
    rows=[];score_rows=[];scenario_info=[]
    for ps in ([.55,.65,.70,.80,.90],[.55,.60,.65,.70,.75,.80,.85]):
        for lam in (0.,.35,.7):
            scenario=f'K{len(ps)}_lambda{lam:g}'
            law,oracle,actual=reference_mixture(ps,lam)
            full=accuracy_range(moment_polytope(ps,oracle))
            scenario_info.append({'scenario':scenario,'K':len(ps),'lambda':lam,
                'p':ps,'actual':actual,'full_pair_width':full[1]-full[0]})
            for policy in ['vote_width','widest_pair','lexicographic']:
                result,scores=run_policy(ps,oracle,actual,policy,6,scenario)
                rows.extend(result);score_rows.extend(scores)
            for run in range(24):
                result,_=run_policy(ps,oracle,actual,'random',6,scenario,run)
                rows.extend(result)
    save_csv('adaptive_query_paths.csv',rows)
    save_csv('candidate_scores.csv',score_rows)
    summary=[]
    for case in scenario_info:
        name=case['scenario']
        last=[r for r in rows if r['scenario']==name and r['queries']==6]
        item={**case,'p':str(case['p'])}
        for policy in ['vote_width','widest_pair','lexicographic']:
            item[policy+'_width']=next(r['width'] for r in last if r['policy']==policy)
        rnd=[r['width'] for r in last if r['policy']=='random']
        item.update(random_mean=float(np.mean(rnd)),random_min=min(rnd),random_max=max(rnd))
        summary.append(item)
    save_csv('query_summary.csv',summary)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(12,6.6),sharex=True,sharey=True,layout='constrained')
    colors={'vote_width':'#245a9c','widest_pair':'#cc8e31','lexicographic':'#7b7b7b'}
    for ax,case in zip(axes.ravel(),scenario_info):
        name=case['scenario']
        for policy in colors:
            part=[r for r in rows if r['scenario']==name and r['policy']==policy]
            ax.plot([r['queries'] for r in part],[r['width'] for r in part],label=policy.replace('_',' '),color=colors[policy],lw=1.8)
        random=np.array([[r['width'] for r in rows if r['scenario']==name and r['policy']=='random' and r['run']==i] for i in range(24)])
        x=np.arange(7)
        ax.plot(x,random.mean(0),color='#2b9a83',ls='--',label='random mean (24 orders)')
        ax.fill_between(x,np.quantile(random,.1,axis=0),np.quantile(random,.9,axis=0),color='#2b9a83',alpha=.12,label='random 10%-90% range')
        ax.axhline(case['full_pair_width'],color='#ae5190',ls=':',label='all pairs known')
        ax.set_title(f"K={case['K']}, lambda={case['lambda']}")
        ax.set_xlabel('Number of queried pair moments');ax.grid(alpha=.15)
    axes[0,0].set_ylabel('Majority accuracy interval width');axes[1,0].set_ylabel('Majority accuracy interval width')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(OUT/'pair_query_paths.png',dpi=200);fig.savefig(OUT/'pair_query_paths.svg');plt.close(fig)
    return summary


def noise_sensitivity():
    P=moment_polytope([.55,.65,.70,.80,.90]);batch=[(0,1),(1,2)]
    rows=[];previous=-1
    for eps in [0.,.0025,.005,.01,.02,.04,.08]:
        answer=worst_remaining_width(P,batch,eps)
        assert answer['width']>=previous-1e-7;previous=answer['width']
        # The midpoint response is feasible for both maximizing witnesses.
        known={e:(max(0,y-eps),min(1,y+eps)) for e,y in zip(batch,answer['response'])}
        lo,hi=accuracy_range(moment_polytope([.55,.65,.70,.80,.90],known))
        close(hi-lo,answer['width'])
        rows.append({'epsilon_per_pair':eps,'worst_remaining_width':answer['width']})
    save_csv('bounded_noise_sensitivity.csv',rows)
    return rows


def main():
    AUDIT.update(LP_calls=0,maximum_numerical_residual=0.)
    checks=validate_two_copy();synergy_result=synergy();summary=experiments();noise=noise_sensitivity()
    verification={'status':'passed',**checks,**AUDIT,'exact_synergy_certificates':synergy_result['exact_certificates'],
       'experiment_scenarios':len(summary),'random_orders_per_scenario':24,'query_budget':6,
       'noise_sensitivity_points':len(noise),'seed':20261025,
       'selection_audit':'choose_query sees only current polytope; oracle read occurs afterward',
       'scope':'exact population pair oracle or deterministic bounded errors; no statistical coverage claim'}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf8')
    print(json.dumps(verification,indent=2))
    print(json.dumps(summary,indent=2))
    return verification,summary


if __name__=='__main__':main()
