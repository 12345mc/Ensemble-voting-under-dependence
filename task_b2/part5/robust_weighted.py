"""Small-K robust weighted majority design, with explicit tie semantics.

Nonnegative weights sum to one. A state wins iff w @ z > 1/2. Ties receive
zero guaranteed credit. Returned optimizers are tie-free on every binary state.
All tie-free rules for K=3 or 5 are enumerated, not sampled from a weight grid.
The enumeration's positive witnesses and pruning duals are checked in exact
rational arithmetic. Inner-LP rational certificates are optional and refer to
the exact input values, never a silently rounded replacement moment vector.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isfinite
from numbers import Real, Integral
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog

_part4_path = str(Path(__file__).resolve().parents[1] / 'part4')
sys.path.insert(0, _part4_path)
try:
    from ensemble_lp import state_table, _marginals, _pair_keys, _real
finally:
    # Do not shadow this module's own run_experiments when used in a notebook.
    sys.path.remove(_part4_path)

TOL = 1e-8
OPTIONS = {'primal_feasibility_tolerance':1e-9,
           'dual_feasibility_tolerance':1e-9, 'time_limit':120}


def rational(x):
    if isinstance(x,bool):
        raise ValueError('boolean is not a probability or weight')
    if isinstance(x, Fraction):
        return x
    if isinstance(x, Integral):
        return Fraction(int(x))
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError('expected finite real input')
    return Fraction(str(x))


def reconstruct(x):
    return Fraction(float(x)).limit_denominator(1_000_000)


@dataclass(frozen=True)
class VotingRule:
    rule_id: int
    weights: tuple
    payoff: tuple
    margin: Fraction  # min_z abs(w@z - 1/2), strictly positive


def _margin_solution(rows):
    """Maximize delta subject to signed(2z-1)w >= delta, w in simplex."""
    k = len(rows[0])
    a = np.array([[-int(x) for x in row]+[1] for row in rows], dtype=float)
    result = linprog([0]*k+[-1], A_ub=a, b_ub=np.zeros(len(rows)),
                     A_eq=[[1]*k+[0]], b_eq=[1],
                     bounds=[(0,None)]*k+[(None,None)], method='highs', options=OPTIONS)
    if not result.success:
        raise RuntimeError('margin LP failed: '+result.message)
    if result.x[-1] > TOL:
        w = tuple(reconstruct(x) for x in result.x[:k])
        delta = min(sum(Fraction(int(a))*b for a,b in zip(row,w)) for row in rows)
        if sum(w)!=1 or min(w)<0 or delta<=0:
            raise ArithmeticError('positive margin witness failed exact verification')
        return w, delta, None
    # For min(-delta), u<=0, sum(u)=-1 and -R.T u+y<=0 imply
    # -delta >= y. If y>=0, no strictly positive margin is possible.
    u = tuple(reconstruct(x) for x in result.ineqlin.marginals)
    y = reconstruct(result.eqlin.marginals[0])
    if (max(u)>0 or sum(u)!=-1 or y<0 or any(
        -sum(Fraction(int(rows[j][i]))*u[j] for j in range(len(rows)))+y > 0
        for i in range(k))):
        raise ArithmeticError('pruned branch lacks an exact rational dual certificate')
    return None, None, {'u':[str(x) for x in u], 'y':str(y)}


@lru_cache(maxsize=2)
def _enumeration(k):
    if isinstance(k,bool) or k not in (3,5):
        raise ValueError('complete rule enumeration is supported only for K=3 or K=5')
    states = state_table(k).astype(int)
    representatives = states[:2**(k-1)]  # first bit 0; complements are the other half
    vectors = 2*representatives-1
    rules=[]
    audit={'K':k,'visited_margin_LPs':0,'exact_positive_witnesses':0,
           'exact_pruned_duals':0,'pruning_certificates':[]}

    def visit(depth,rows,signs):
        if depth == len(vectors):
            w,_,_ = _margin_solution(rows)
            audit['visited_margin_LPs']+=1
            audit['exact_positive_witnesses']+=1
            signed=[sum(Fraction(int(a))*b for a,b in zip(2*z-1,w)) for z in states]
            assert all(x!=0 for x in signed)
            payoff=tuple(int(x>0) for x in signed)
            rule_id=sum(v<<i for i,v in enumerate(payoff))
            rules.append(VotingRule(rule_id,w,payoff,min(abs(x) for x in signed)/2))
            return
        # The empty coalition is always losing.
        for sign in ((-1,) if depth==0 else (-1,1)):
            newrows=rows+[sign*vectors[depth]]
            w,_,cert=_margin_solution(newrows)
            audit['visited_margin_LPs']+=1
            if w is None:
                audit['exact_pruned_duals']+=1
                audit['pruning_certificates'].append({'signs':signs+[sign],**cert})
            else:
                audit['exact_positive_witnesses']+=1
                visit(depth+1,newrows,signs+[sign])
    visit(0,[],[])
    rules.sort(key=lambda r:r.rule_id)
    assert len({r.rule_id for r in rules})==len(rules)
    audit['rule_count']=len(rules)
    return tuple(rules),audit


def enumerate_rules(k):
    return _enumeration(k)[0]


def enumeration_audit(k):
    return _enumeration(k)[1]


def weighted_payoff(weights):
    weights=tuple(rational(x) for x in weights)
    if min(weights)<0 or sum(weights)!=1:
        raise ValueError('nonnegative weights must sum exactly to one; use Fraction for exact ratios')
    return tuple(int(sum(w*int(z) for w,z in zip(weights,row))>Fraction(1,2))
                 for row in state_table(len(weights)))


def _moment_problem(ps,pair_moments):
    original=tuple(ps)
    ps=_marginals(original)
    moments={} if pair_moments is None else dict(pair_moments)
    _pair_keys(len(ps),moments)
    states=state_table(len(ps)).astype(int)
    rows=[np.ones(len(states),dtype=int),*states.T]
    rhs=[Fraction(1),*(rational(x) for x in original)]
    for (i,j),q in sorted(moments.items()):
        _real(q)
        rows.append(states[:,i]*states[:,j]);rhs.append(rational(q))
    return np.array(rows,dtype=int),tuple(rhs)


def _exact_certificate(a,b,c,result):
    x=tuple(reconstruct(v) for v in result.x)
    y=tuple(reconstruct(v) for v in result.eqlin.marginals)
    primal=min(x)>=0 and all(sum(int(ai)*xi for ai,xi in zip(row,x))==bi for row,bi in zip(a,b))
    dual=all(sum(int(a[i,j])*y[i] for i in range(len(b)))<=c[j] for j in range(len(c)))
    pv=sum(ci*xi for ci,xi in zip(c,x));dv=sum(bi*yi for bi,yi in zip(b,y))
    exact=primal and dual and pv==dv
    return {'verified':exact,'primal_feasible':primal,'dual_feasible':dual,
            'primal_value':str(pv),'dual_value':str(dv),
            'distribution':[str(v) for v in x], 'dual':[str(v) for v in y]}


def _minimize(a,b,c,certify):
    bf=np.array([float(x) for x in b]);cf=np.array(c,dtype=float)
    r=linprog(cf,A_eq=a,b_eq=bf,bounds=(0,None),method='highs',options=OPTIONS)
    if r.status==2:return None
    if not r.success:raise RuntimeError(r.message)
    d={'equality_residual':float(np.max(np.abs(a@r.x-bf))),
       'negative_mass':max(0.,float(-r.x.min())),
       'dual_violation':max(0.,float(np.max(a.T@r.eqlin.marginals-cf))),
       'primal_dual_gap':abs(float(cf@r.x-bf@r.eqlin.marginals))}
    if max(d.values())>1e-7:raise ArithmeticError(d)
    cert=_exact_certificate(a,b,tuple(rational(x) for x in c),r) if certify else None
    return {'value':float(cf@r.x),'distribution':r.x,'diagnostics':d,'certificate':cert}


def fixed_rule_bounds(ps,payoff,pair_moments=None,certify=False):
    a,b=_moment_problem(ps,pair_moments)
    c=tuple(rational(x) for x in payoff)
    if len(c)!=a.shape[1] or any(not 0<=x<=1 for x in c):
        raise ValueError('payoff must have one [0,1] entry per state')
    lo=_minimize(a,b,c,certify)
    if lo is None:return {'feasible':False}
    hi=_minimize(a,b,[-x for x in c],certify)
    return {'feasible':True,'minimum':lo['value'],'maximum':-hi['value'],
            'lower':lo,'upper':hi}


def optimize_weights(ps,pair_moments=None,rules=None,certify=False):
    ps=tuple(ps)
    rules=enumerate_rules(len(ps)) if rules is None else tuple(rules)
    a,b=_moment_problem(ps,pair_moments)
    scores=[]
    for rule in rules:
        if len(rule.weights)!=len(ps) or len(rule.payoff)!=a.shape[1]:
            raise ValueError('rule size does not match marginals')
        lo=_minimize(a,b,rule.payoff,certify)
        if lo is None:return {'feasible':False,'scores':[]}
        row={'rule':rule,**lo};scores.append(row)
    if not scores:raise ValueError('at least one rule is required')
    all_exact=bool(certify and all(x['certificate']['verified'] for x in scores))
    # A verified rational optimum must also be compared exactly at the outer
    # level. A floating-point tie tolerance could otherwise discard a tiny gain.
    key=(lambda x:Fraction(x['certificate']['primal_value'])) if all_exact else (lambda x:x['value'])
    best=max(scores,key=key)
    optimal=[x['rule'].rule_id for x in scores if
             (key(x)==key(best) if all_exact else abs(x['value']-best['value'])<1e-8)]
    return {'feasible':True,'guarantee':best['value'],'best_rule':best['rule'],
            'worst_law':best['distribution'],'scores':scores,
            'optimal_rule_ids':optimal,'optimum_comparison':'exact' if all_exact else 'floating_point',
            'exact_guarantee':str(key(best)) if all_exact else None,
            'all_lower_bounds_exactly_certified':all_exact}


def shared_uniform_law(ps):
    """Exact common-U witness for the marginal-only impossibility theorem."""
    ps=tuple(rational(x) for x in ps)
    _marginals(ps)
    law=[Fraction(0)]*(2**len(ps))
    cuts=sorted({Fraction(0),Fraction(1),*ps})
    for lo,hi in zip(cuts,cuts[1:]):
        u=(lo+hi)/2
        code=sum(int(u<p)<<(len(ps)-1-i) for i,p in enumerate(ps))
        law[code]+=hi-lo
    return tuple(law)


def minimal_winning_coalitions(rule):
    z=state_table(len(rule.weights));c=rule.payoff;k=len(rule.weights)
    return [tuple(i+1 for i in range(k) if row[i]) for j,row in enumerate(z)
            if c[j] and all(not c[j-(1<<(k-1-i))] for i in range(k) if row[i])]


if __name__=='__main__':
    for k in (3,5):
        rules=enumerate_rules(k)
        audit=enumeration_audit(k)
        print(k,len(rules),'rules;',audit['visited_margin_LPs'],'margin LPs;',
              audit['exact_pruned_duals'],'exact pruning certificates')
