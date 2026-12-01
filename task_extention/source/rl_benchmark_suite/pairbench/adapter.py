"""Composition-root integration. Host dataclasses are injected explicitly.
The host owns Solver, Certifier, env, runner and evaluator. No monkey-patching.
"""
from dataclasses import dataclass
from .benchmarks import Benchmark,ids

@dataclass(frozen=True)
class HostTypes:
    BenchmarkSpec:type
    ReferenceSpec:type
    TaskSpec:type
    TaskBank:type
    # Architecture does not freeze ValidationReport fields. Caller may convert explicitly.
    validation_factory:object=None

class AdaptedBenchmark:
    def __init__(self,bid,host):self.inner=Benchmark(bid);self.host=host
    def spec(self):
        s=self.inner.spec();r=s.reference;h=self.host
        return h.BenchmarkSpec(benchmark_id=s.benchmark_id,version=s.version,n=s.n,epsilon=s.epsilon,query_cost=s.query_cost,certificate_profile=s.certificate_profile,reference=None if r is None else h.ReferenceSpec(kind=r.kind,scope=r.scope,values=dict(r.values),source=r.source))
    def build_bank(self,split,*,seed,config):
        b=self.inner.build_bank(split,seed=seed,config=config);h=self.host
        report=self.inner.validate(b)
        if not report.valid:raise ValueError(report.errors)
        tasks=tuple(h.TaskSpec(task_id=t.task_id,n=t.n,law=t.law,family=t.family,profile_id=t.profile_id,metadata=dict(t.metadata)) for t in b.tasks)
        return h.TaskBank(dataset_id=b.dataset_id,split=b.split,tasks=tasks,probabilities=b.probabilities)
    def validate(self,bank):
        from .core import TaskBank,TaskSpec
        b=TaskBank(bank.dataset_id,bank.split,tuple(TaskSpec(t.task_id,t.n,t.law,t.family,t.profile_id,dict(t.metadata)) for t in bank.tasks),bank.probabilities)
        r=self.inner.validate(b)
        return self.host.validation_factory(r) if self.host.validation_factory else r

def register_external(registry,host,*,supported_n=(5,),benchmark_ids=None):
    """Host explicitly opts into n=7 and newly supported cert profiles; do not bypass guards."""
    selected=tuple(benchmark_ids) if benchmark_ids is not None else tuple(b for b in ids() if int(b.rsplit('_',1)[1]) in supported_n)
    if any(b not in ids() or int(b.rsplit('_',1)[1]) not in supported_n for b in selected):raise ValueError('unsupported benchmark or n')
    for bid in selected:registry.register(bid,lambda bid=bid:AdaptedBenchmark(bid,host))
    return selected

class StructuralCertifierBridge:
    """Optional host wrapper. Host supplies certificate type and replayable proof store.
    `persist` must save public evidence, return a proof_ref; `stats_factory` constructs host SolverStats.
    Non-applicable or ambiguous histories use the host general certifier.
    """
    def __init__(self,profile,fallback,result_type,persist,stats_factory):
        self.profile=profile;self.fallback=fallback;self.result_type=result_type;self.persist=persist;self.stats_factory=stats_factory
    def check(self,state,robust,epsilon):
        from .proofs import check
        result=check(state.p,state.observed,robust.lower,epsilon,self.profile)
        if result.status=='UNRESOLVED':return self.fallback.check(state,robust,epsilon)
        proof_ref=self.persist(state,robust,epsilon,self.profile,result)
        return self.result_type(status=result.status,method=result.method,u_lower=result.u_lower,u_upper=result.u_upper,threshold=result.threshold,proof_refs=(proof_ref,),stats=self.stats_factory())
