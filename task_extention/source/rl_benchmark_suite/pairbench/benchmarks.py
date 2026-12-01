"""Explicit catalogue implementing ARCHITECTURE §11's structural Benchmark protocol."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement
from random import Random
from collections import Counter
from pathlib import Path
from .core import *
from . import laws

P5=tuple(map(F,['.60','.65','.70','.75','.80']))
P7=tuple(F(55+5*i,100) for i in range(7))
GRID=tuple(F(28+i,40) for i in range(7))
LAM=tuple(map(F,['0','.01','.02','.03','1/31','.05','.35','1']))
FAMILIES=('F1','F2','F3','F4')
@dataclass(frozen=True)
class ReferenceSpec:
    kind:str; scope:str; values:dict; source:str
@dataclass(frozen=True)
class BenchmarkSpec:
    benchmark_id:str; version:str; n:int; epsilon:F; query_cost:F; certificate_profile:str; reference:ReferenceSpec|None
@dataclass(frozen=True)
class Entry:
    group:str; variant:str; protocol:str; detection:str; cert:str='general'; solver:str='full'

ENTRIES={
 'b0_validity':Entry('B0','validity','regression','A0、单边、可行性、置换及终止'),
 'b1_synergy':Entry('B1','controlled','budget','三角信息协同；首次增益'),
 'b1_general':Entry('B1','general','budget','非退化 product 组合搜索'),
 'b2_decision':Entry('B2','controlled','budget','区间宽度与鲁棒保证的目标排序'),
 'b2_width7':Entry('B2','width7','budget','报告七模型宽度回归及待计算决策对照'),
 'b3_hidden':Entry('B3','uniform','certification','隐藏三元组；精确策略成本','hidden_proof'),
 'b3_biased':Entry('B3','biased','certification','非均匀位置先验','hidden_proof'),
 'b3_shift':Entry('B3','shift','certification','位置先验偏移','hidden_proof'),
 'b3_near_miss':Entry('B3','near_miss','certification','未实测第三边不能认证'),
 'b4_redundancy':Entry('B4','equal','certification','排除潜在增益、连通分量','redundancy_proof'),
 'b4_heterogeneous':Entry('B4','heterogeneous','certification','异质嵌套、最强星形证书'),
 'b5_threshold':Entry('B5','controlled','budget','指定三角形增益临界值'),
 'b5_general':Entry('B5','general','budget','全非退化七模型临界值待求'),
 'b5_local':Entry('B5','local','certification','局部扰动打破单参数捷径'),
 'b6_nonuniform':Entry('B6','controlled','certification','非均匀加权优势'),
 'b6_duplicate':Entry('B6','duplicate','certification','复制模型的逻辑冗余'),
 'b6_perturbed':Entry('B6','perturbed','certification','扰动下非均匀优势需预检'),
 'b7_heterogeneous':Entry('B7','heterogeneous','certification','同边际下强/弱互补、冗余、竞争'),
 'b8_mixed':Entry('B8','mixed','certification','F1–F4、跨 profile 与结构泛化'),
 'b34_mixed':Entry('B3+B4','mixed','certification','相同 p 下发现与排除；共用公开认证器','structural_proof'),
}

def ids():
    return tuple(f'{name}_{n}' for name in ENTRIES for n in (5,7) if not (name in ('b2_width7','b6_duplicate') and n==5))

def parse(bid):
    if bid not in ids():raise KeyError(bid)
    name,n=bid.rsplit('_',1);return name,int(n),ENTRIES[name]

def reference(bid):
    name,n,e=parse(bid)
    if name=='b3_hidden':
        return ReferenceSpec('exact_dp','uniform all labelled triple positions; 0<=epsilon<1/8; unit cost; exact R',{'optimal_mean_cost':F(51,10) if n==5 else F(8),'optimal_fixed_mean_cost':F(38,5) if n==5 else F(73,5),'optimal_worst_cost':F(n*n//4+1),'fixed_worst_cost':F(n*(n-1)//2)},'报告(2) §4.3–4.4；tools/hidden_triple_benchmark_dp.cpp')
    if name=='b4_redundancy':return ReferenceSpec('proven','all p=3/4, identical correctness; 0<=epsilon<1/4; unit cost',{'optimal_mean_cost':F(n-2),'optimal_worst_cost':F(n-2)},'DESIGN §B4 proof')
    return None

def strongest(p):return tuple(sorted(sorted(range(len(p)),key=lambda i:(-p[i],i))[:3]))
def tri(T):return tuple(combinations(sorted(T),2))
def task(n,law,bid,**meta):return make_task(n,law,bid,meta)
def mapped_task(n,law,bid,rng,shuffle,meta):
    if shuffle:law,perm=laws.permute(law,rng)
    else:perm=list(range(n))
    meta=dict(meta)
    # Transform all labelled reference edges / weights alongside law.
    inv={old:new for new,old in enumerate(perm)}
    for key in ('triple','group'):
        if key in meta:meta[key]=sorted(inv[i] for i in meta[key])
    for key in ('target_edges','width_edges','adjacent_edges','missing'):
        if key in meta:
            if key=='missing':meta[key]=sorted(inv[i] for i in meta[key])
            else:meta[key]=sorted([sorted((inv[i],inv[j])) for i,j in meta[key]])
    if 'triples' in meta:meta['triples']=[sorted(inv[i] for i in t) for t in meta['triples']]
    if 'weights' in meta:meta['weights']=[meta['weights'][i] for i in perm]
    meta['permutation']=perm
    return task(n,law,bid,**meta)

def generate_one(bid,rng,*,variant=None,shuffle=True,lam=None,p=None,k=None):
    name,n,e=parse(bid); meta={'variant':variant or e.variant}; p=tuple(p) if p is not None else None
    if p is not None and (len(p)!=n or any(not 0<=x<=1 for x in p)):raise ValueError('invalid p')
    if name=='b0_validity':
        v=variant or rng.choice(['a0','perfect','random','nested']); p=p or tuple(rng.choices(GRID,k=n))
        if v not in ('a0','perfect','random','nested'):raise ValueError(v)
        if v=='perfect':p=(F(1),)+p[1:]
        law=laws.nested(p) if v=='nested' else laws.independent(p);meta['variant']=v
    elif name in ('b1_synergy','b1_general','b2_decision','b2_width7','b5_threshold','b5_general'):
        controlled=name in ('b1_synergy','b2_decision','b5_threshold'); base=P5 if controlled or n==5 else P7
        lam=(F(35,100) if lam is None else F(lam)) if name=='b2_width7' else (rng.choice(LAM) if name.startswith('b5') and lam is None else F(0) if lam is None else F(lam))
        if not 0<=lam<=1:raise ValueError('lambda outside [0,1]')
        if name in ('b1_synergy','b1_general','b2_decision') and lam!=0:raise ValueError('product benchmark requires lambda=0')
        law=laws.mix(laws.independent(base),laws.nested(base),lam); T=strongest(base)
        meta.update(lambda_value=str(lam),target_edges=tri(T))
        if controlled and n==7:law=laws.transform(law,[0,1,2,3,4,None,None])
        if controlled and lam==0:
            meta.update(triangle_value='163/200',first_gain_min=3,unique_budget3=True)
        if name=='b2_decision':
            meta['width_edges']=((0,1),(0,2),(0,3));meta['width_reference_scope']='fixed majority on original five active classifiers';meta['width_triangle']='1/2';meta['width_opt']='7/15'
        if name=='b2_width7':
            meta['adjacent_edges']=[[i,i+1] for i in range(6)]
            if lam==F(35,100):meta['actual_width_reference']=['.525','.502333','.381042']
        if name=='b5_threshold':meta['triangle_value']=str(max(F(4,5),(163-93*lam)/200))
    elif name.startswith('b3_'):
        T=tuple(sorted(rng.sample(range(n),3)));missing=None
        if name=='b3_near_miss' and variant not in (None,'near_miss','exact'):raise ValueError(variant)
        if name=='b3_near_miss' and (variant=='near_miss' or (variant is None and rng.randrange(2))):missing=rng.choice(tri(T))
        law=laws.hidden(n,T,missing);meta.update(triple=T,variant='near_miss' if missing else 'exact')
        if missing:meta['missing']=missing
        else:meta['full_value']='1'
    elif name.startswith('b4_'):
        p=(F(3,4),)*n if name=='b4_redundancy' else (p or tuple(rng.choices(GRID,k=n)))
        law=laws.nested(p);meta['full_value']=str(max(p))
    elif name.startswith('b6_'):
        law=laws.star();weights=['1/7','1/7','3/7','1/7','1/7'];meta['full_value']='37/38';meta['weights']=weights
        if name=='b6_perturbed':
            # convex mixing retains the original heterogeneous marginals; no exact optimum claim
            p5=make_task(5,law,'tmp').public_marginals();lam=F(rng.choice([1,2,5,10]),100);law=laws.mix(law,laws.independent(p5),lam);meta.pop('full_value');meta['lambda_value']=str(lam);meta['needs_solver_precheck']=True
        if n==7:
            mapping=[0,1,2,3,4,0,1] if name=='b6_duplicate' else [0,1,2,3,4,None,None]
            law=laws.transform(law,mapping);meta['weights']=weights+['0','0']
        if name!='b6_duplicate' and name!='b6_perturbed':meta['best_odd_subset']='18/19'
    elif name in ('b5_local','b7_heterogeneous','b8_mixed'):
        if name=='b5_local':
            p=p or (P5 if n==5 else P7);fam='F3';k=rng.choice([3,12,30]) if k is None else k;group=strongest(p)
        elif name=='b7_heterogeneous':
            p=p or tuple(map(F,['.85','.85','.80','.75','.75']+(['.70','.725'] if n==7 else [])));v=variant or rng.choice(['strong','weak','redundant','competing']);meta['variant']=v
            if v not in ('strong','weak','redundant','competing'):raise ValueError(v)
            fam={'strong':'F3','weak':'F3','redundant':'F1','competing':'F4'}[v];group=strongest(p) if v=='strong' else tuple(sorted(sorted(range(n),key=lambda i:(p[i],i))[:3])) if v=='weak' else None;k=0 if k is None and v in ('strong','weak') else k
        else:p=p or tuple(rng.choices(GRID,k=n));fam=variant or rng.choice(FAMILIES);group=None
        if name=='b7_heterogeneous' and meta['variant']=='competing':
            law,m=laws.competing_atoms(p,rng,k=0 if k is None else k)
        else:law,m=laws.atoms(p,rng,fam,k=k,group=group)
        if name=='b5_local':
            lv=rng.choice(LAM) if lam is None else F(lam);delta=F(rng.choice([1,3,5]),100)
            if not 0<=lv<=1:raise ValueError('lambda outside [0,1]')
            law=laws.mix(laws.mix(laws.independent(p),laws.nested(p),lv),law,delta)
            m.update(lambda_value=str(lv),local_mix=str(delta))
        meta.update(m,atom_family=fam,needs_solver_precheck=True)
    elif name=='b34_mixed':
        if variant=='redundancy' or (variant is None and rng.randrange(2)):law=laws.nested((F(3,4),)*n);meta.update(variant='redundancy',full_value='3/4')
        else:
            T=tuple(sorted(rng.sample(range(n),3)));law=laws.hidden(n,T);meta.update(variant='exact',triple=T,full_value='1')
    else:raise KeyError(bid)
    return mapped_task(n,law,bid,rng,shuffle,meta)

FIXTURES=Path(__file__).parent/'fixtures'
if not FIXTURES.exists(): FIXTURES=Path(__file__).parent.parent/'fixtures'

class Benchmark:
    def __init__(self,bid):self.bid=bid;self.name,self.n,self.entry=parse(bid)
    def spec(self):return BenchmarkSpec(self.bid,VERSION,self.n,F(1,100),F(1),self.entry.cert,reference(self.bid))
    def build_bank(self,split,*,seed,config):
        if set(config)-{'static','count','shuffle','variant','p','k','lambda','profile_count','per_profile','exclude_keys','base_seed'}:raise ValueError('unknown config fields')
        if config.get('static',False):
            if split not in ('fixture','static'):raise ValueError('static fixtures are diagnostic, use split=fixture')
            from .storage import load_bank
            return load_bank(FIXTURES/self.bid)
        rng=Random(int(digest([seed,split,self.bid])[:16],16));n=self.n;name=self.name
        if name in ('b3_hidden','b3_biased','b3_shift'):
            if config:raise ValueError('exact prior bank enumerates all positions; no dynamic config accepted')
            ts=[];weights=[]
            for T in combinations(range(n),3):
                ts.append(task(n,laws.hidden(n,T),self.bid,variant='exact',triple=T,full_value='1'))
                weights.append(F(1) if name=='b3_hidden' else F(1+4*len(set(T)&({0,1} if name=='b3_biased' or split in ('train','validation') else {n-2,n-1}))))
            return make_bank(split,ts,weights)
        if name=='b4_redundancy':
            if config:raise ValueError('equal redundancy has a one-law support; no dynamic config accepted')
            return make_bank(split,[generate_one(self.bid,rng,shuffle=False)])
        if name=='b34_mixed':
            if config:raise ValueError('mixed structural reference enumerates full support; no config accepted')
            ts=[task(n,laws.nested((F(3,4),)*n),self.bid,variant='redundancy',full_value='3/4')]+[task(n,laws.hidden(n,T),self.bid,variant='exact',triple=T,full_value='1') for T in combinations(range(n),3)]
            return make_bank(split,ts,[F(len(ts)-1)]+[F(1)]*(len(ts)-1))
        if name=='b8_mixed':
            if set(config)-{'profile_count','per_profile','exclude_keys','base_seed','shuffle'}:raise ValueError('unsupported B8 config fields')
            return self._mixed_bank(split,seed,config,rng)
        knobs={'count','shuffle'}
        if name in ('b0_validity','b3_near_miss','b7_heterogeneous'):knobs.add('variant')
        if name in ('b0_validity','b4_heterogeneous','b5_local','b7_heterogeneous'):knobs.add('p')
        if name in ('b5_local','b7_heterogeneous'):knobs.add('k')
        if name in ('b2_width7','b5_threshold','b5_general','b5_local'):knobs.add('lambda')
        if set(config)-knobs:raise ValueError('unsupported config fields for '+name)
        count=config.get('count',8)
        if type(count)!=int or count<1:raise ValueError('positive count required')
        opts={'shuffle':config.get('shuffle',True),'variant':config.get('variant'),'p':tuple(map(frac,config['p'])) if 'p' in config else None,'k':config.get('k'),'lam':frac(config['lambda']) if 'lambda' in config else None}
        ts=[];seen=set()
        for _ in range(count*200):
            t=generate_one(self.bid,rng,**opts)
            if t.task_id not in seen:ts.append(t);seen.add(t.task_id)
            if len(ts)==count:return make_bank(split,ts)
        raise ValueError('finite support exhausted; request fewer tasks or use static bank')
    def _mixed_bank(self,split,seed,config,rng):
        # deterministic disjoint profile pools; same base_seed across splits required
        allp=list(combinations_with_replacement(GRID,self.n));pr=Random(config.get('base_seed',20261129));pr.shuffle(allp)
        pools={'train':allp[:48],'validation':allp[48:60],'test-id':allp[60:72],'test-conditional':allp[:12],'pilot':allp[72:104],'test-ood':allp[104:136]}
        if split not in pools:raise ValueError('B8 split must be pilot/train/validation/test-id/test-conditional/test-ood')
        pool=pools[split];pc=config.get('profile_count',min(2,len(pool)));pp=config.get('per_profile',8)
        if type(pc)!=int or not 1<=pc<=len(pool) or type(pp)!=int or pp<4 or pp%4:raise ValueError('profile_count in pool; per_profile multiple of 4')
        if 'count' in config:raise ValueError('B8 uses profile_count and per_profile')
        seen=set(config.get('exclude_keys',[]));ts=[]
        for p in pool[:pc]:
            for family in FAMILIES:
                for _ in range(pp//4):
                    for attempt in range(200):
                        t=generate_one(self.bid,rng,variant=family,p=p,k=30 if split=='test-ood' else None,shuffle=config.get('shuffle',True));key=canonical_key(t)
                        if key not in seen:seen.add(key);ts.append(t);break
                    else:raise ValueError('unique moment generation exhausted')
        return make_bank(split,ts)
    def validate(self,bank):
        errors=[]
        for t in bank.tasks:
            if t.n!=self.n or t.family!=self.bid:errors.append('task outside benchmark scope: '+t.task_id)
            try:TaskSpec.from_record(t.record())
            except (ValueError,TypeError) as ex:errors.append(str(ex))
        if self.name.startswith('b3_') and self.name!='b3_near_miss':
            for t in bank.tasks:
                T=t.metadata.get('triple',[])
                if len(T)!=3 or t.law!=laws.hidden(t.n,T):errors.append('not report Hidden Triple')
        if self.name=='b3_hidden':
            if len(bank.tasks)!=len(tuple(combinations(range(self.n),3))) or len({tuple(t.metadata['triple']) for t in bank.tasks})!=len(bank.tasks) or len(set(bank.probabilities))!=1:errors.append('uniform reference scope violated')
        if self.name=='b3_near_miss':
            for t in bank.tasks:
                T=t.metadata.get('triple',[]);missing=t.metadata.get('missing');
                if len(T)!=3 or (missing is not None and tuple(missing) not in tri(T)) or t.law!=laws.hidden(t.n,T,missing):errors.append('near miss law mismatch')
        if self.name=='b34_mixed':
            for t in bank.tasks:
                if t.metadata.get('variant')=='redundancy':ok=t.law==laws.nested((F(3,4),)*self.n)
                else:
                    T=t.metadata.get('triple',[]);ok=len(T)==3 and t.law==laws.hidden(t.n,T)
                if not ok:errors.append('mixed structural law mismatch')
        if self.name=='b4_redundancy' and any(t.law!=laws.nested((F(3,4),)*self.n) for t in bank.tasks):errors.append('redundancy law mismatch')
        classes=len({canonical_key(t) for t in bank.tasks})
        if self.name=='b8_mixed' and classes!=len(bank.tasks):errors.append('duplicate moment class')
        return ValidationReport(not errors,tuple(errors),len(bank.tasks),dict(Counter(t.metadata.get('atom_family',t.metadata.get('variant','unknown')) for t in bank.tasks)),classes)

class BenchmarkRegistry:
    def __init__(self):self.factories={}
    def register(self,benchmark_id,factory):
        if benchmark_id in self.factories:raise ValueError('duplicate benchmark id')
        self.factories[benchmark_id]=factory
    def get(self,benchmark_id):return self.factories[benchmark_id]()

def register_all(registry):
    for bid in ids():registry.register(bid,lambda bid=bid:Benchmark(bid))
    return registry
