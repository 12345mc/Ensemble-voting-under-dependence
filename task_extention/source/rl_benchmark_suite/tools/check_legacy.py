"""Read-only regression against original project source. Run in a separate process.
Usage: PYTHONPATH=. python tools/check_legacy.py /path/to/repo_or_zip
"""
import sys,tempfile,zipfile,contextlib
from pathlib import Path
from fractions import Fraction as F
from random import Random
from pairbench.benchmarks import generate_one
from pairbench.core import edges
from pairbench import laws

def run(root):
    for part in ('part4','part5','research_extension'):
        sys.path.insert(0,str(root/'task_b2'/part))
    from robust_weighted import optimize_weights,enumerate_rules
    from pair_query import moment_polytope,worst_remaining_width
    from ensemble_lp import majority_bounds
    assert len(enumerate_rules(5))==81
    def known(t,es):return {e:q for e,q in zip(edges(t.n),t.full_moments()) if e in es}
    def opt(t,es,want):
        res=optimize_weights(t.public_marginals(),known(t,es),certify=True)
        assert res['all_lower_bounds_exactly_certified'] and F(res['exact_guarantee'])==F(want),res
        print(t.family,len(es),'exact=',res['exact_guarantee'])
    t=generate_one('b1_synergy_5',Random(0),shuffle=False)
    tri=tuple(map(tuple,t.metadata['target_edges']));opt(t,tri,'163/200');opt(t,tri[:2],'4/5')
    star=generate_one('b6_nonuniform_5',Random(0),shuffle=False);opt(star,edges(5),'37/38')
    threshold=generate_one('b5_threshold_5',Random(0),shuffle=False,lam=F(1,31));opt(threshold,tri,'4/5')
    p=t.public_marginals();poly=moment_polytope(p);a=worst_remaining_width(poly,((0,1),(0,2),(0,3)))['width'];b=worst_remaining_width(poly,tri)['width'];assert abs(a-7/15)<1e-9 and abs(b-.5)<1e-9;print('worst width:',a,b)
    t=generate_one('b2_width7_7',Random(0),shuffle=False)
    for es,want in zip(((),tuple(map(tuple,t.metadata['adjacent_edges'])),edges(7)),(.525,.5023333333333333,.3810416666666667)):
        r=majority_bounds(t.public_marginals(),known(t,es));w=r.maximum-r.minimum;assert abs(w-want)<1e-9;print('7-model fixed-majority width',len(es),w)
if __name__=='__main__':
    path=Path(sys.argv[1]).resolve()
    if path.is_file():
        with tempfile.TemporaryDirectory() as d:
            with zipfile.ZipFile(path) as z:
                for member in z.namelist():
                    if member.startswith(('task_b2/part4/','task_b2/part5/','task_b2/research_extension/')) and member.endswith('.py'):
                        dst=Path(d)/member;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(z.read(member))
            run(Path(d))
    else:run(path)
