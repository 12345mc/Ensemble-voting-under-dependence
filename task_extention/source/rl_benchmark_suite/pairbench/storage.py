"""Immutable private bank manifests; content hashes, explicit prior and exact fractions."""
from .core import *
from collections import Counter

def save_bank(bank,path,*,benchmark_id,seed,config):
    path=Path(path);path.mkdir(parents=True,exist_ok=False)
    text=''.join(dump(dict(t.record(),probability=str(w)))+'\n' for t,w in zip(bank.tasks,bank.probabilities))
    (path/'tasks.jsonl').write_bytes(text.encode('utf-8'))
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}
    manifest=dict(schema_version=1,generator_version=VERSION,dataset_id=bank.dataset_id,split=bank.split,benchmark_id=benchmark_id,seed=seed,config=config,source_hashes=source_hashes,task_count=len(bank.tasks),task_sha256=hashlib.sha256(text.encode()).hexdigest(),profiles=sorted({t.profile_id for t in bank.tasks}),family_counts=dict(Counter(t.metadata.get('atom_family',t.metadata.get('variant','unknown')) for t in bank.tasks)),probabilities=list(map(str,bank.probabilities)))
    manifest['manifest_sha256']=digest(manifest)
    (path/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
    return manifest

def load_bank(path):
    path=Path(path);m=json.loads((path/'manifest.json').read_text(encoding='utf8'));h=m.pop('manifest_sha256')
    if digest(m)!=h or m['schema_version']!=1 or m['generator_version']!=VERSION:raise ValueError('manifest version or hash mismatch')
    data=(path/'tasks.jsonl').read_bytes()
    if hashlib.sha256(data).hexdigest()!=m['task_sha256']:raise ValueError('task file hash mismatch')
    rows=[json.loads(s) for s in data.decode().splitlines()];ts=tuple(TaskSpec.from_record(r) for r in rows);probs=tuple(frac(r['probability']) for r in rows)
    b=TaskBank(m['dataset_id'],m['split'],ts,probs)
    if make_bank(b.split,b.tasks,b.probabilities).dataset_id!=b.dataset_id or len(ts)!=m['task_count'] or list(map(str,probs))!=m['probabilities'] or sorted({t.profile_id for t in ts})!=m['profiles'] or any(t.family!=m['benchmark_id'] for t in ts):raise ValueError('manifest/bank mismatch')
    return b

def audit_splits(banks):
    """B8 only, not intended for finite labelled-position benchmarks."""
    seen={};errors=[];profiles={}
    for b in banks:
        if b.split in profiles:errors.append('duplicate split '+b.split)
        profiles[b.split]={t.profile_id for t in b.tasks}
        for t in b.tasks:
            k=canonical_key(t)
            if k in seen:errors.append(f'moment collision: {seen[k]} vs {b.split}')
            seen[k]=b.split
    for a,b in combinations(profiles,2):
        if {a,b}=={'train','test-conditional'}:continue
        if profiles[a]&profiles[b]:errors.append(f'profile collision: {a} vs {b}')
    if 'test-conditional' in profiles and ('train' not in profiles or not profiles['test-conditional']<=profiles['train']):errors.append('conditional profiles must belong to train')
    return errors
