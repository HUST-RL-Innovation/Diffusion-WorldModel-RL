"""Aggregate completed Stage6.2 diagnostic runs (train seeds kept separate)."""
from __future__ import annotations
import argparse,csv,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def aggregate(root=ROOT,seeds=(43,44,45), name='analysis'):
    root=Path(root);out=root/'runs/stage62'/name
    if out.exists():raise FileExistsError(f'Refusing to overwrite: {out}')
    rows=[]
    for seed in seeds:
        path=root/f'runs/stage62/diagnostic_s{seed}/summary.json'
        if not path.is_file():raise FileNotFoundError(path)
        data=json.loads(path.read_text(encoding='utf-8'))
        if int(data['seed'])!=int(seed):raise ValueError(f'Seed mismatch in {path}')
        rows.append(data)
    keys=[k for k in rows[0] if isinstance(rows[0][k],(int,float,type(None))) and k!='seed']
    output=[]
    for key in keys:
        data=np.asarray([r[key] if r[key] is not None else np.nan for r in rows],dtype=float)
        data=data[np.isfinite(data)]
        output.append({'metric':key,'available_seeds':len(data),
                       'mean_across_seeds':float(data.mean()) if len(data) else '',
                       'std_across_seeds':float(data.std(ddof=1)) if len(data)>1 else '',
                       'interpretation':'diagnostic only; no policy return improvements claimed'})
    out.mkdir(parents=True,exist_ok=False)
    with (out/'per_seed.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'aggregate.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    print(out)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[43,44,45]);a=p.parse_args()
    aggregate(seeds=a.seeds)
