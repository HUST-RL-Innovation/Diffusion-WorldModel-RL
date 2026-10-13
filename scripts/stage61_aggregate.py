"""Stage6.1 train-seed-level aggregation; final evaluation must exist for all seeds."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def aggregate(root=ROOT, variants=('frozen','diffusion_only','world_diffusion','conservative_full'),
              seeds=(43,44,45)):
    root=Path(root);out=root/'runs/stage61/analysis'
    if out.exists():raise FileExistsError(f'Refusing to overwrite {out}')
    per=[]
    for variant in variants:
        for s in seeds:
            p=root/f'runs/stage61/{variant}/s{s}/evaluation/evaluation_summary.json'
            data=json.loads(p.read_text(encoding='utf-8'))
            if data['new_environment_interactions']!=2000:
                raise ValueError(f'{p}: unexpected online interaction count')
            for pair,metrics in data['paired'].items():
                per.append({'variant':variant,'seed':s,'comparison':pair,
                            'paired_delta':metrics['mean'],'episodes':data['eval_episodes'],
                            'online_steps':data['new_environment_interactions']})
    keys=sorted({(r['variant'],r['comparison']) for r in per})
    summary=[]
    for v,c in keys:
        values=np.asarray([r['paired_delta'] for r in per if r['variant']==v and r['comparison']==c])
        summary.append({'variant':v,'comparison':c,'seeds':len(values),
                        'mean_seed_delta':float(values.mean()),
                        'std_seed_delta':float(values.std(ddof=1)) if len(values)>1 else 0.})
    out.mkdir(parents=True)
    for name,data in [('per_seed.csv',per),('aggregate.csv',summary)]:
        with (out/name).open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variants',nargs='+',default=list(('frozen','diffusion_only','world_diffusion','conservative_full')))
    p.add_argument('--seeds',nargs='+',type=int,default=[43,44,45]);a=p.parse_args()
    print(aggregate(variants=a.variants,seeds=a.seeds))
