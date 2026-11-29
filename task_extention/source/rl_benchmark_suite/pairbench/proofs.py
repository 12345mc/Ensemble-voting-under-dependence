"""Public-history-only analytic certificates. No private task or prior argument."""
from dataclasses import dataclass
from .core import F,edges,frac
from itertools import combinations

@dataclass(frozen=True)
class StructuralResult:
    status:str
    method:str
    u_lower:F|None
    u_upper:F|None
    threshold:F
    evidence:dict

def check(p,observed,lower,epsilon,profile):
    p=tuple(map(frac,p));n=len(p);observed=dict(observed);
    if profile not in ('hidden_proof','redundancy_proof','structural_proof'):raise ValueError('unknown structural profile')
    lower=frac(lower);epsilon=frac(epsilon);h=lower+epsilon
    def ret(status,method,lo,hi,**proof):return StructuralResult(status,method,lo,hi,h,proof)
    if not 0<=lower<=1 or epsilon<0:raise ValueError('invalid threshold')
    if n not in (5,7) or p!=(F(3,4),)*n:return ret('UNRESOLVED','outside_domain',None,None)
    if any(e not in edges(n) for e in observed):raise ValueError('invalid edge')
    d={e:frac(v)-F(1,2) for e,v in observed.items()}
    if any(x<0 or x>F(1,4) for x in d.values()):raise ValueError('invalid q')
    # Any observed zero triangle is sufficient, if the returned rule has verified lower.
    for T in combinations(range(n),3):
        es=tuple(combinations(T,2))
        if all(d.get(e)==0 for e in es):
            return ret('PASS' if h>=1 else 'CONTINUE','zero_triangle',F(1),F(1),triangle=T,required_weights=[str(F(1,3) if i in T else 0) for i in range(n)])
    if profile in ('hidden_proof','structural_proof') and epsilon<F(1,8):
        for T in combinations(range(n),3):
            es=set(combinations(T,2))
            if all(v==(0 if e in es else F(1,12)) for e,v in d.items()):
                missing=next(e for e in sorted(es) if e not in d)
                if lower>F(7,8):raise ValueError('verified lower contradicts hidden witness')
                return ret('CONTINUE','hidden_alternative',F(1),F(1),compatible_triple=T,missing_edge=missing,robust_upper='7/8')
    if profile in ('redundancy_proof','structural_proof') and all(v==F(1,4) for v in d.values()):
        parent=list(range(n))
        def root(i):
            while parent[i]!=i:i=parent[i]
            return i
        for i,j in d:parent[root(i)]=root(j)
        comps=tuple(tuple(i for i in range(n) if root(i)==r) for r in sorted({root(i) for i in range(n)}))
        U=F(1) if len(comps)>=3 else F(3,4)
        if lower>F(3,4):raise ValueError('verified lower contradicts nested law')
        return ret('PASS' if h>=U else 'CONTINUE','equal_components',U,U,components=comps,robust_value='3/4')
    return ret('UNRESOLVED','outside_domain',None,None)

def verify(result,p,observed,lower,epsilon,profile):
    return result==check(p,observed,lower,epsilon,profile) and result.status!='UNRESOLVED'
