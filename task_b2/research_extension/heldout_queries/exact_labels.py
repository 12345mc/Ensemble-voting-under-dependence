"""Label the whole five-model query lattice using exact moment and robust-value facets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction as F
from functools import lru_cache
from math import gcd, lcm
from pathlib import Path

from label_tasks import EDGES, EPS, FULL, P, PublicOracle, configure, quick_pass, sample
import numpy as np

COUNTS = np.array([int(120*x) for x in P],dtype=np.int64)
LOW = np.array([max(0,COUNTS[i]+COUNTS[j]-120) for i,j in EDGES])
HIGH = np.array([min(COUNTS[i],COUNTS[j]) for i,j in EDGES])
SCALE = 60
TOTAL = 120*SCALE


def build_arrays(folder):
    reps = json.loads((folder/"orbits.json").read_text())
    pieces = {}
    for idx,(_,perms) in enumerate(reps):
        facets = json.loads((folder/f"facets-{idx}.json").read_text())
        for perm in perms:
            id_map=[EDGES.index(tuple(sorted((perm[i],perm[j])))) for i,j in EDGES]
            inv=np.argsort(id_map)
            f=np.asarray(facets,dtype=np.int64)
            if np.any(SCALE % f[:,-1]):
                raise ArithmeticError("unexpected facet denominator")
            factors=-(SCALE//f[:,-1])
            intercepts=(120*f[:,0]+f[:,1:6]@COUNTS[perm])*factors
            slopes=f[:,6:16][:,inv]*factors[:,None]
            for a,b in zip(slopes,intercepts):
                key=tuple(map(int,a))
                pieces[key]=max(pieces.get(key,int(b)),int(b))
    coeff=np.asarray(list(pieces),dtype=np.int64)
    bias=np.array(list(pieces.values()),dtype=np.int64)
    optimistic=bias+np.maximum(coeff*LOW,coeff*HIGH).sum(1)
    keep=optimistic>max(COUNTS)*SCALE
    moment=np.array(json.loads((folder/"facets-moments.json").read_text()),dtype=np.int64)
    np.savez_compressed(folder/"arrays.npz",a=coeff[keep],b=bias[keep],h=moment[:,6:],
                        c=120*moment[:,0]+moment[:,1:6]@COUNTS)
    print("retained",int(keep.sum()),"affine pieces, plus the best singleton",flush=True)


@lru_cache(maxsize=1)
def arrays(folder):
    obj=np.load(folder/"arrays.npz")
    return tuple(obj[k] for k in ("a","b","h","c"))


def vertices(inequalities, lo, hi):
    """Substitute observed counts, discard box-implied rows, enumerate the remaining rational polytope."""
    import cdd.gmp as cdd
    const,mat=inequalities
    strict=const+np.minimum(mat*lo,mat*hi).sum(1)<0
    bounds={}
    def add(row,rhs):
        g=gcd(*map(int,row))
        if not g:
            if rhs<0:
                raise ArithmeticError("empty projection")
            return
        key=tuple(int(v)//g for v in row)
        b=F(int(rhs),g)
        if key not in bounds or b < bounds[key]:
            bounds[key]=b
    for row,b in zip(mat[strict],const[strict]):
        add(row,b)
    eye=np.eye(len(lo),dtype=int)
    for i in range(len(lo)):
        add(eye[i],-lo[i])
        add(-eye[i],hi[i])
    rep=cdd.matrix_from_array([[v,*k] for k,v in bounds.items()],rep_type=cdd.RepType.INEQUALITY)
    gen=cdd.copy_generators(cdd.polyhedron_from_matrix(rep))
    if gen.lin_set or not gen.array or any(row[0]!=1 for row in gen.array):
        raise ArithmeticError("expected vertices of a bounded nonempty projection")
    return [tuple(row[1:]) for row in gen.array]


class Lattice:
    def __init__(self,folder,q):
        self.a,self.b,self.h,self.c=arrays(folder)
        self.q=np.array(q,dtype=np.int64)
        self.full_score=max(int(max(self.b+self.a@self.q)),int(COUNTS.max())*SCALE)
        self.oracle=PublicOracle()
        self.fq=tuple(F(int(v),120) for v in self.q)

    def check(self,mask):
        from rl_query.core import InformationState
        if quick_pass(self.fq,mask):
            return True
        known=np.array([i for i in range(10) if mask & 1<<i],dtype=int)
        missing=np.array([i for i in range(10) if not mask & 1<<i],dtype=int)
        h=self.h[:,missing]
        c=self.c+self.h[:,known]@self.q[known]
        lo,hi=LOW[missing].copy(),HIGH[missing].copy()
        # All projected vertices have rational coordinates. Tighten the starting box with
        # integer floor/ceiling *outward*, never assuming the 120-atom generator grid.
        for _ in range(6):
            old=(lo.copy(),hi.copy())
            max_terms=np.maximum(h*lo,h*hi)
            for i in range(len(missing)):
                rhs=c+max_terms.sum(1)-max_terms[:,i]
                pos=h[:,i]>0
                neg=h[:,i]<0
                if np.any(pos):
                    lo[i]=max(lo[i],int(np.max((-rhs[pos])//h[pos,i])))
                if np.any(neg):
                    hi[i]=min(hi[i],int(np.min(-((-rhs[neg])//(-h[neg,i])))))
            if np.array_equal(old[0],lo) and np.array_equal(old[1],hi):
                break
        true=self.q[missing]
        if np.any(true<lo) or np.any(true>hi):
            raise ArithmeticError("observed full input outside derived box")
        width=hi-lo
        # Substitute only once per mask, using the lower corner to bound all affine pieces.
        lower_corner=self.q.copy()
        lower_corner[missing]=lo
        intercept=self.b+self.a@lower_corner
        max_piece=intercept+np.maximum(self.a[:,missing],0)@width
        min_piece=intercept+np.minimum(self.a[:,missing],0)@width
        # Each affine piece has one voting rule valid for all completions; taking its
        # minimum over a box gives a lower guarantee for that particular fixed rule.
        lower=max(int(COUNTS.max())*SCALE,int(min_piece.max()))
        if lower>self.full_score:
            raise ArithmeticError("inconsistent robust bounds")
        def detail():
            s=InformationState(P,tuple((EDGES[int(i)],self.fq[i]) for i in known))
            v=self.oracle.value(s)*TOTAL
            if not lower<=v<=self.full_score:
                raise ArithmeticError("public robust score disagrees with facets")
            return v
        gap=EPS*TOTAL
        if gap.denominator==1:
            gap=int(gap)
        threshold=lower+gap
        if max_piece.max()<=threshold:
            return True
        possible=np.flatnonzero(max_piece>threshold)
        if not len(possible):
            return True
        const=intercept[possible]-self.a[possible][:,missing]@lo
        slopes=self.a[possible][:,missing]
        # Rank optimistic pieces and, when its best box corner is feasible, obtain a
        # strict continuation witness without enumerating the projected polytope.
        ranking=possible[np.argsort(-max_piece[possible])[:12]]
        for i in ranking:
            corner=np.where(self.a[i,missing]>=0,hi,lo)
            if np.all(c+h@corner>=0):
                val=int(max_piece[i])
                if val>self.full_score+gap:
                    return False
                if val>threshold:
                    threshold=detail()+gap
                    if val>threshold:
                        return False
                    break
        if len(missing)==1:
            col=h[:,0]
            vmin=max([F(int(lo[0]))]+[F(-int(z),int(k)) for z,k in zip(c,col) if k>0])
            vmax=min([F(int(hi[0]))]+[F(int(z),-int(k)) for z,k in zip(c,col) if k<0])
            points=[(vmin,),(vmax,)]
        else:
            points=vertices((c,h),lo,hi)
        upper=lower
        for point in points:
            den=lcm(*(v.denominator for v in point))
            coord=[int(v*den) for v in point]
            if den>10**10:
                raise OverflowError("grid bound for exact int64 products")
            val=F(int(max(const*den+slopes@coord)),den)
            upper=max(upper,val)
            if upper>self.full_score+gap:
                return False
        if upper<=threshold:
            return True
        return upper<=detail()+gap


def exact_task(params):
    root,folder,cache,r=params
    configure(root)
    out=cache/f"{r['split']}-{r['index']:03d}.json"
    if out.exists():
        return json.loads(out.read_text())
    lab=Lattice(folder,r["q"])
    stop={FULL:True}
    for m in range(FULL-1,-1,-1):
        stop[m]=all(stop[m|1<<i] for i in range(10) if not m & 1<<i) and lab.check(m)
    passed=sorted(m for m,b in stop.items() if b)
    if any(not stop[m|1<<i] for m in passed for i in range(10)):
        raise ArithmeticError("nonmonotone certificate")
    row=dict(r,passing=passed,unresolved=[])
    out.write_text(json.dumps(row),encoding="utf8")
    return row


def main():
    from label_tasks import BRANCH
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exrl-root",required=True)
    p.add_argument("--facets",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    if not (args.facets/"arrays.npz").exists():
        build_arrays(args.facets)
    args.cache.mkdir(parents=True,exist_ok=True)
    bank=sample(args.exrl_root)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(exact_task,(args.exrl_root,args.facets,args.cache,r)) for r in bank]
        rows=[]
        for job in as_completed(jobs):
            rows.append(job.result())
            if len(rows)%8==0:
                print(f"{len(rows)}/{len(bank)} complete",flush=True)
    rows.sort(key=lambda r:(("train","validation","test").index(r["split"]),r["index"]))
    obj=dict(branch=BRANCH,p=list(map(str,P)),epsilon=str(EPS),edges=EDGES,denominator=120,tasks=rows)
    args.out.write_text(json.dumps(obj,separators=(",",":")),encoding="utf8")


if __name__=="__main__":
    main()
