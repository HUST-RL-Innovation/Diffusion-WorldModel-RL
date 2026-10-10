"""Independent Stage5 world/diffusion seeds; shared SAC/BC source checkpoints.

This launcher is sequential. Use separate Slurm jobs for parallel experiments.
It estimates variation conditional on the shared upstream SAC/BC checkpoints,
not end-to-end uncertainty over independently pretrained baseline critics.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from utils import load_config


def seed_config(cfg, seed):
    conf=deepcopy(cfg)
    conf['seed']=seed
    conf['world_model']['checkpoint']=f'checkpoints/stage5/seeds/{seed}/world_ensemble.pt'
    conf['diffusion']['checkpoint']=f'checkpoints/stage5/seeds/{seed}/diffusion_rl.pt'
    conf['output_dir']=f'runs/stage5/seeds/{seed}'
    return conf


def aggregate(rows):
    by_policy={}
    for r in rows:
        by_policy.setdefault(r['policy'],[]).append(float(r['mean_return']))
    summary=[]
    for policy,values in sorted(by_policy.items()):
        n=len(values)
        mean=sum(values)/n
        std=math.sqrt(sum((v-mean)**2 for v in values)/(n-1)) if n>1 else 0.
        summary.append({'policy':policy,'n_training_seeds':n,'mean_return':mean,
                        'std_across_training_seeds':std})
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/stage5_pendulum.yaml')
    p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--device',default='cpu')
    p.add_argument('--world-steps',type=int)
    p.add_argument('--diffusion-steps',type=int)
    p.add_argument('--eval-episodes',type=int)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    seeds=[int(t) for t in args.seeds.split(',')]
    if not seeds or len(set(seeds))!=len(seeds):raise ValueError('Seeds must be nonempty, unique integers')
    import yaml
    cfg=load_config(args.config)
    config_root=ROOT/'runs/stage5/seeds/configs'
    if not args.dry_run:config_root.mkdir(parents=True,exist_ok=True)
    records=[]
    for seed in seeds:
        subcfg=seed_config(cfg,seed)
        path=config_root/f'stage5_s{seed}.yaml'
        if not args.dry_run:path.write_text(yaml.safe_dump(subcfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
        cmd=[sys.executable,str(ROOT/'scripts/stage5_run.py'), '--config', str(path),'--device',args.device]
        for param,value in [('world-steps',args.world_steps),('diffusion-steps',args.diffusion_steps),
                            ('eval-episodes',args.eval_episodes)]:
            if value is not None:cmd += [f'--{param}',str(value)]
        print(f'[multiseed] seed={seed} command: {" ".join(cmd)}',flush=True)
        if args.dry_run:continue
        subprocess.run(cmd,check=True,cwd=ROOT)
        result=json.loads((ROOT/subcfg['output_dir']/'evaluation_summary.json').read_text(encoding='utf-8'))
        for policy,stats in result['summary'].items():
            records.append({'seed':seed,'policy':policy,'mean_return':stats['mean'],
                            'std_episodes':stats['std'],'n_eval_episodes':stats['n_episodes']})
    if args.dry_run:return
    result_dir=ROOT/'runs/stage5/seeds';result_dir.mkdir(parents=True,exist_ok=True)
    with (result_dir/'per_seed_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    aggregates=aggregate(records)
    with (result_dir/'aggregate_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(aggregates[0]));writer.writeheader();writer.writerows(aggregates)
    print('[multiseed] complete; SAC/BC pretraining seeds remain SHARED, not independent.',flush=True)

if __name__=='__main__':main()
