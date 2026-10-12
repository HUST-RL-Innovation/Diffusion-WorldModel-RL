"""Summarize paired offline-to-online returns across seeds 43/44/45.

Train seed is the independent sampling unit for uncertainty, not individual episodes.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS=(43,44,45)
PAIRS=(('sac_online','sac_offline'),('diffusion_online','diffusion_offline'),
       ('planner_online','planner_offline'))


def aggregate(root: Path = ROOT, seeds=SEEDS):
    root=Path(root)
    out = root / 'runs/stage6/analysis'
    if out.exists():raise FileExistsError(f'Refusing to overwrite {out}')
    per_seed=[]
    paired=[]
    reference_eval_seeds=None
    for seed in seeds:
        run=root/f'runs/stage6/s{seed}'
        summary=json.loads((run/'summary.json').read_text(encoding='utf-8'))
        if summary['new_environment_interactions'] <= 0:
            raise ValueError(f'seed {seed} did not collect online data')
        with (run/'evaluation/evaluation_episodes.csv').open(encoding='utf-8',newline='') as f:
            rows=list(csv.DictReader(f))
        grouped={}
        for r in rows:
            name=r['policy'];reset_seed=int(r['reset_seed'])
            if reset_seed in grouped.setdefault(name,{}):raise ValueError('duplicate episode seed')
            grouped[name][reset_seed]=float(r['return'])
        if len(grouped)!=6:
            raise ValueError(f'seed {seed}: expected exactly 6 evaluation policies')
        keys=set(next(iter(grouped.values())))
        if not keys or any(set(d)!=keys for d in grouped.values()):
            raise ValueError(f'seed {seed}: evaluation reset seeds mismatch')
        if reference_eval_seeds is None:reference_eval_seeds=keys
        elif reference_eval_seeds!=keys:raise ValueError('Cross-training-seed evaluation reset seeds mismatch')
        for policy,episodes in grouped.items():
            vals=np.asarray([episodes[k] for k in sorted(keys)])
            per_seed.append({'seed':seed, 'policy':policy, 'mean_return':float(vals.mean()),
                             'std_return':float(vals.std(ddof=1)) if len(vals)>1 else 0.,
                             'episodes':len(vals), 'new_interactions':summary['new_environment_interactions']})
        for online,offline in PAIRS:
            delta=np.asarray([grouped[online][k]-grouped[offline][k] for k in sorted(keys)])
            paired.append({'seed':seed, 'comparison':f'{online}-minus-{offline}',
                           'mean_paired_delta':float(delta.mean()),
                           'n_episodes':len(delta)})
    grouped={}
    for row in paired:grouped.setdefault(row['comparison'],[]).append(row['mean_paired_delta'])
    aggregate_rows=[]
    for key,means in grouped.items():
        array=np.asarray(means)
        aggregate_rows.append({'comparison':key,'training_seeds':len(array),
            'mean_seed_delta':float(array.mean()),
            'std_seed_delta':float(array.std(ddof=1)) if len(array)>1 else 0.,
            'note':'Training seeds share fixed offline dataset and starting SAC/BC weights.'})
    out.mkdir(parents=True)
    for filename,items in [('per_seed.csv',per_seed),('paired_per_seed.csv',paired),('aggregate.csv',aggregate_rows)]:
        with (out/filename).open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    args=parser.parse_args()
    print('Aggregate:',aggregate(seeds=args.seeds))

if __name__=='__main__':main()
