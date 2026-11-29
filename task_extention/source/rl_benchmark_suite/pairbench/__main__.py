import argparse,json
from pathlib import Path
from .benchmarks import Benchmark,ids,parse
from .core import canonical_key
from .storage import save_bank,load_bank,audit_splits

def main():
    p=argparse.ArgumentParser(description='External RL pair-query benchmark data utilities (no training loop)')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('list')
    g=sub.add_parser('generate');g.add_argument('benchmark',choices=ids());g.add_argument('--split',default='pilot');g.add_argument('--seed',type=int,default=20261129);g.add_argument('--config',default='{}',help='JSON object');g.add_argument('--out',required=True)
    v=sub.add_parser('validate');v.add_argument('path');
    a=sub.add_parser('audit');a.add_argument('paths',nargs='+')
    s=sub.add_parser('mixed-suite');s.add_argument('--n',type=int,choices=[5,7],required=True);s.add_argument('--seed',type=int,default=20261129);s.add_argument('--out',required=True);s.add_argument('--full',action='store_true')
    args=p.parse_args()
    if args.command=='list':
        for bid in ids():
            _,n,e=parse(bid);print(f'{bid:26} {e.protocol:14} {e.cert:18} {e.detection}')
    elif args.command=='generate':
        b=Benchmark(args.benchmark);cfg=json.loads(args.config);bank=b.build_bank(args.split,seed=args.seed,config=cfg);r=b.validate(bank)
        if not r.valid:raise ValueError(r.errors)
        m=save_bank(bank,args.out,benchmark_id=args.benchmark,seed=args.seed,config=cfg);print(json.dumps(m,ensure_ascii=False,indent=2))
    elif args.command=='validate':
        bank=load_bank(args.path);bid=bank.tasks[0].family;r=Benchmark(bid).validate(bank);print(r)
        if not r.valid:raise SystemExit(1)
    elif args.command=='audit':
        errs=audit_splits([load_bank(x) for x in args.paths]);print(json.dumps(errs,ensure_ascii=False));raise SystemExit(bool(errs))
    else:
        root=Path(args.out);root.mkdir(parents=True,exist_ok=False);bid=f'b8_mixed_{args.n}';b=Benchmark(bid);seen=set();banks=[]
        for split,pc,pp in [('pilot',8,32),('train',48,32),('validation',12,32),('test-id',12,32),('test-conditional',12,32),('test-ood',8,32)]:
            cfg=dict(base_seed=args.seed,profile_count=pc if args.full else 2,per_profile=pp if args.full else 8,exclude_keys=sorted(seen));bank=b.build_bank(split,seed=args.seed,config=cfg)
            seen.update(canonical_key(t) for t in bank.tasks);banks.append(bank);save_bank(bank,root/split,benchmark_id=bid,seed=args.seed,config=cfg);print(split,len(bank.tasks))
        errs=audit_splits(banks)
        if errs:raise ValueError(errs)
if __name__=='__main__':main()
