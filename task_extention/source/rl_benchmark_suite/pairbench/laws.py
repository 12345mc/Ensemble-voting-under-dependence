"""Construct exact feasible laws before deriving any pair moments."""
from .core import F,bits,index,product,make_task
from random import Random
from collections import Counter

def independent(p):
    return tuple(prod(p[i] if b else 1-p[i] for i,b in enumerate(bits(len(p),z))) for z in range(2**len(p)))
def prod(a):
    r=F(1)
    for x in a:r*=x
    return r

def nested(p):
    n=len(p); law=[F(0)]*(2**n); cuts=sorted(set([F(0),F(1),*p]))
    for a,b in zip(cuts,cuts[1:]):law[index(tuple(int(a<x) for x in p))]+=b-a
    return tuple(law)

def mix(a,b,lam): return tuple((1-lam)*x+lam*y for x,y in zip(a,b))
def transform(law, mapping):
    """new position -> old position; None = deterministic incorrect."""
    n=(len(law)-1).bit_length(); out=[F(0)]*(2**len(mapping))
    for z,m in enumerate(law):
        b=bits(n,z); out[index([b[i] if i is not None else 0 for i in mapping])]+=m
    return tuple(out)

def permute(law,rng):
    perm=list(range((len(law)-1).bit_length()));rng.shuffle(perm)
    return transform(law,perm),perm

def hidden(n,T,missing=None):
    """Report 2 Appendix A/B. missing is the altered internal pair for near miss."""
    T=tuple(sorted(T)); outside=[i for i in range(n) if i not in T]; out=[F(0)]*(2**n)
    branches=[(F(0),F(1,4)),(F(1,3),F(3,4))] if missing is None else [(F(1,2),F(1,4)),(F(1,6),F(3,4))]
    for u,prob in branches:
        if missing is None: internal=[((),1-3*u)]+[((i,),u) for i in T]
        else:
            a=next(i for i in T if i not in missing);internal=[((),1-2*u),((a,),u),(tuple(missing),u)]
        for errs,pr in internal:
            for b in product((0,1),repeat=len(outside)):
                e=set(errs)|{i for i,v in zip(outside,b) if v}; mass=prob*pr*prod(u if v else 1-u for v in b)
                out[index([int(i not in e) for i in range(n)])]+=mass
    return tuple(out)

STAR={'00101':6,'00110':6,'00111':7,'01110':2,'10100':4,'10101':1,'11011':4,'11111':46}
STAR_WITNESS={'00100':2,'00101':4,'00110':6,'00111':7,'01111':2,'10100':2,'10101':3,'11011':4,'11110':2,'11111':44}
def star(witness=False):
    a=STAR_WITNESS if witness else STAR
    return tuple(F(a.get(format(i,'05b'),0),76) for i in range(32))

def atoms(p,rng,family,*,k=None,group=None):
    n=len(p); M=120; counts=[M*(1-v) for v in p]
    if any(c.denominator!=1 or c<0 or c>M for c in counts): raise ValueError('p off 120 grid')
    c=list(map(int,counts)); a=list(range(M)); order=rng.sample(a,M); cols=[]; meta={}
    if family in ('F1','nested'): cols=[set(order[:r]) for r in c]
    elif family=='F2': cols=[set(rng.sample(a,r)) for r in c]
    elif family=='F3':
        T=sorted(group if group is not None else rng.sample(range(n),3)); start=0; cols=[set(rng.sample(a,r)) for r in c]
        if sum(c[i] for i in T)>M: raise ValueError('cannot disjoint errors')
        for i in T:cols[i]=set(order[start:start+c[i]]);start+=c[i]
        meta['triple']=T
    elif family=='F4':
        T=set(group if group is not None else rng.sample(range(n),rng.randrange(1,n))); other=rng.sample(a,M)
        cols=[set((order if i in T else other)[:r]) for i,r in enumerate(c)];meta['group']=sorted(T)
    else:raise ValueError(family)
    k=(rng.choice([0,3,12,30]) if family!='F2' else 0) if k is None else k
    if not isinstance(k,int) or k<0:raise ValueError('invalid k')
    for col in cols:
        for _ in range(k):
            if col and len(col)<M:
                x=rng.choice(sorted(col));y=rng.choice(sorted(set(a)-col));col.remove(x);col.add(y)
    counts=Counter(index([int(j not in col) for col in cols]) for j in a)
    meta['swaps_per_column']=k
    return tuple(F(counts[z],M) for z in range(2**n)),meta


def competing_atoms(p,rng,*,k=0):
    """Two potential triples, sharing at most one member; exact fixed marginals."""
    n=len(p); M=120; counts=[M*(1-v) for v in p]
    if any(c.denominator!=1 or c<0 or c>M for c in counts):raise ValueError("p off 120 grid")
    if not isinstance(k,int) or k<0:raise ValueError("invalid k")
    c=list(map(int,counts)); a=list(range(M))
    rank=sorted(range(n),key=lambda i:(-p[i],i)); groups=[tuple(rank[:3]),tuple(rank[-3:])]
    cols=[None]*n
    for T in groups:
        used=set().union(*(cols[i] for i in T if cols[i] is not None))
        for i in T:
            if cols[i] is None:cols[i]=set(rng.sample(sorted(set(a)-used),c[i]));used|=cols[i]
    for i in range(n):
        if cols[i] is None:cols[i]=set(rng.sample(a,c[i]))
    for col in cols:
        for _ in range(k):
            if col and len(col)<M:
                x=rng.choice(sorted(col));y=rng.choice(sorted(set(a)-col));col.remove(x);col.add(y)
    counts=Counter(index([int(j not in col) for col in cols]) for j in a)
    return tuple(F(counts[z],M) for z in range(2**n)),{'triples':[list(t) for t in groups],'swaps_per_column':k}
