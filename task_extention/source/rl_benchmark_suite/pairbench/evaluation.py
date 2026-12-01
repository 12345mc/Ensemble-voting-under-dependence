"""Offline metrics for runner-produced traces. No oracle or solver access by policy."""
from dataclasses import dataclass
from .core import F,frac,edges
from itertools import combinations

@dataclass(frozen=True)
class TracePoint:
    edge:tuple|None  # None at reset
    lower:F         # verified returned-weight lower
    exact_value:F|None = None
    u_upper:F|None = None
    cert_status:str='UNRESOLVED'

def episode_metrics(task,points,*,status,protocol,epsilon=F(1,100),full_value=None,full_odd_value=None,budget=None):
    """Host evaluator invokes only after episode; no metrics returned to policy.
    Width and exact DP regret are separate (see DESIGN)."""
    if protocol not in ('certification','budget','regression'):raise ValueError('invalid protocol')
    if not points or points[0].edge is not None:raise ValueError('missing reset point')
    qs=[p.edge for p in points[1:]]
    if len(qs)!=len(set(qs)) or any(e not in edges(task.n) for e in qs):raise ValueError('illegal trace actions')
    if any(p.cert_status=='PASS' for p in points[:-1]) and protocol=='certification':raise ValueError('continued past PASS')
    if status=='certified' and (protocol!='certification' or points[-1].cert_status!='PASS'):raise ValueError('invalid success status')
    if protocol=='budget' and (budget is None or len(qs)>budget):raise ValueError('budget mismatch')
    pmax=max(task.public_marginals());vs=[p.exact_value for p in points];v=vs[-1];l=points[-1].lower
    if any(x is not None and not 0<=x<=1 for x in vs) or not 0<=l<=1:raise ValueError('invalid bounds')
    if all(x is not None for x in vs) and any(a>b for a,b in zip(vs,vs[1:])):raise ValueError('exact V decreased')
    first_gain=next((i for i,x in enumerate(vs) if x is not None and x>pmax),None) if all(x is not None for x in vs) else None
    targets={tuple(e) for e in task.metadata.get('target_edges',[])}
    T=task.metadata.get('triple'); target=targets or (set(combinations(sorted(T),2)) if T else set())
    first_hit=next((i for i,e in enumerate(qs,1) if e in target),None) if target else None
    complete=next((i for i in range(len(qs)+1) if target<=set(qs[:i])),None) if target else None
    # actual-instance diagnostics are not global certificate gaps
    return {'task_id':task.task_id,'protocol':protocol,'status':status,'query_count':len(qs),'total_cost':len(qs),'final_lower':str(l),'exact_value':str(v) if v is not None else None,'robust_gain':str(v-pmax) if v is not None else None,'first_gain_time':first_gain,'target_first_hit':first_hit,'target_completion_time':complete,'actual_gap':str(full_value-l) if full_value is not None else None,'recovery':str((v-pmax)/(full_value-pmax)) if v is not None and full_value is not None and full_value>pmax else None,'nonuniform_advantage':str(v-full_odd_value) if v is not None and full_odd_value is not None else None,'certification_pass':status=='certified','unresolved_count':sum(p.cert_status=='UNRESOLVED' for p in points),'cert_gap_upper':str(points[-1].u_upper-l) if points[-1].u_upper is not None else None}

def aggregate(rows,probabilities,*,reference=None):
    if len(rows)!=len(probabilities) or sum(probabilities)!=1:raise ValueError('prior mismatch')
    if len({r['protocol'] for r in rows})!=1:raise ValueError('mixed protocols')
    if not rows:raise ValueError('empty rows')
    cert=rows[0]['protocol']=='certification';success=sum(w for r,w in zip(rows,probabilities) if r['certification_pass']) if cert else None
    costs=sum(w*r['total_cost'] for r,w in zip(rows,probabilities));valid=cert and success==1
    return {'protocol':rows[0]['protocol'],'task_count':len(rows),'mean_observed_cost':str(costs),'cert_success_probability':str(success) if cert else None,'mean_certified_cost':str(costs) if valid else None,'worst_certified_cost':max(r['total_cost'] for r in rows) if valid else None,'regret':str(costs-reference) if valid and reference is not None else None}
