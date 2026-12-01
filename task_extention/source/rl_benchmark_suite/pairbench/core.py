"""Private exact task data, not a policy API. Python 3.10+, stdlib only."""
from dataclasses import dataclass, field
from fractions import Fraction as F
from itertools import combinations, permutations, product
from functools import cached_property
import hashlib, json
from pathlib import Path

VERSION = '1.0.0'

def edges(n): return tuple(combinations(range(n),2))
def bits(n,z): return tuple((z >> (n-1-i)) & 1 for i in range(n))
def index(z): return int(''.join(map(str,z)),2)
def frac(v):
    if isinstance(v,(float,bool)): raise TypeError('exact probability must be Fraction, integer or string')
    return F(v)
def dump(obj): return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),default=lambda x: str(x) if isinstance(x,F) else (_ for _ in ()).throw(TypeError(type(x))))
def digest(obj): return hashlib.sha256(dump(obj).encode()).hexdigest()

@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    n: int
    law: tuple
    family: str
    profile_id: str
    metadata: dict = field(default_factory=dict)
    def __post_init__(self):
        if self.n not in (5,7): raise ValueError('n must be 5 or 7')
        if len(self.law)!=2**self.n or any(not isinstance(x,F) or x<0 for x in self.law) or sum(self.law)!=1: raise ValueError('invalid exact law')
        if self.profile_id!=profile(self.public_marginals()): raise ValueError('profile mismatch')
    @cached_property
    def _moments(self):
        p=[F(0)]*self.n; e=edges(self.n); q=[F(0)]*len(e)
        for z,m in enumerate(self.law):
            if not m: continue
            b=bits(self.n,z)
            for i in range(self.n):
                if b[i]: p[i]+=m
            for k,(i,j) in enumerate(e):
                if b[i] and b[j]: q[k]+=m
        return tuple(p),tuple(q)
    def public_marginals(self): return self._moments[0]
    def full_moments(self): return self._moments[1]
    def record(self):
        return dict(task_id=self.task_id,n=self.n,law=list(map(str,self.law)),family=self.family,profile_id=self.profile_id,metadata=self.metadata,p=list(map(str,self.public_marginals())),q=list(map(str,self.full_moments())))
    @classmethod
    def from_record(cls,r):
        t=cls(r['task_id'],r['n'],tuple(frac(x) for x in r['law']),r['family'],r['profile_id'],r['metadata'])
        for k,v in [('p',t.public_marginals()),('q',t.full_moments())]:
            if k in r and tuple(map(frac,r[k]))!=v: raise ValueError('derived '+k+' mismatch')
        if t.task_id != task_key(t.n,t.law,t.family,t.metadata): raise ValueError('task id mismatch')
        return t

def profile(p): return digest([str(x) for x in sorted(p)])
def task_key(n,law,family,metadata): return digest([VERSION,n,law,family,metadata])
def make_task(n,law,family,metadata=None):
    law=tuple(law); metadata=metadata or {}
    p=tuple(sum((m for z,m in enumerate(law) if bits(n,z)[i]),F(0)) for i in range(n))
    return TaskSpec(task_key(n,law,family,metadata),n,law,family,profile(p),metadata)

def canonical_key(t):
    """Same p and full q up to simultaneous permutation; not law identity."""
    p=t.public_marginals(); q=dict(zip(edges(t.n),t.full_moments()))
    groups=[tuple(i for i,v in enumerate(p) if v==a) for a in sorted(set(p))]
    best=None
    for parts in product(*(permutations(g) for g in groups)):
        perm=sum(parts,()); v=tuple(q[tuple(sorted((perm[i],perm[j])))] for i,j in edges(t.n))
        if best is None or v<best: best=v
    return digest([sorted(p),best])

@dataclass(frozen=True)
class TaskBank:
    dataset_id: str
    split: str
    tasks: tuple
    probabilities: tuple
    def __post_init__(self):
        if not self.tasks or len(self.tasks)!=len(self.probabilities) or any(not isinstance(x,F) or x<=0 for x in self.probabilities) or sum(self.probabilities)!=1: raise ValueError('invalid prior')
        if len({t.task_id for t in self.tasks})!=len(self.tasks): raise ValueError('duplicate task ids')

def make_bank(split,tasks,weights=None):
    tasks=tuple(tasks); weights=tuple(weights) if weights is not None else (F(1),)*len(tasks)
    probs=tuple(w/sum(weights) for w in weights)
    return TaskBank(digest([VERSION,split,[t.record() for t in tasks],probs]),split,tasks,probs)

class QueryOracle:
    """Only trusted runner/env receives this object; not a security sandbox."""
    def __init__(self,task): self._task=task
    def marginals(self): return self._task.public_marginals()
    def query(self,edge):
        if edge not in edges(self._task.n): raise ValueError('invalid edge')
        return self._task.full_moments()[edges(self._task.n).index(edge)]

@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    errors: tuple
    task_count: int
    family_counts: dict
    distinct_moment_classes: int | None = None
