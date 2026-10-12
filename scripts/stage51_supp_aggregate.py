"""Cross-seed trajectory and holdout statistics (read-only originals, x-only output)."""
from __future__ import annotations
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.stage51_supp_config import EVAL_EPISODES,EVAL_SEED,VARIANTS,SEEDS,SNAPSHOTS

POLICIES=('diffusion_rl_ddpm','wm_diffusion_rl')
T95_DF2=4.302652729911275


def read_csv(path:Path):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def analyze(root:Path, *, with_eval: bool):
    gradient=[]
    for v in VARIANTS:
        for seed in SEEDS:
            rows=read_csv(root/'gradient_probes'/v/f's{seed}'/'gradient_trajectory.csv')
            if [int(r['step']) for r in rows] != list(SNAPSHOTS):
                raise ValueError(f'{v}/s{seed}: missing or unordered snapshot steps')
            for r in rows:
                gradient.append({'variant':v,'seed':seed,**r})
    means=[]
    for v in VARIANTS:
        for step in SNAPSHOTS:
            vals=[r for r in gradient if r['variant']==v and int(r['step'])==step]
            out={'variant':v,'step':step,'n_seeds':len(vals)}
            keys=('grad_norm_weighted_bc','grad_norm_weighted_q',
                  'grad_norm_weighted_imagine','grad_norm_weighted_anchor',
                  'grad_cos_q_imagine','grad_cos_q_model_only',
                  'grad_norm_total_weighted','imagine_over_bc','q_over_bc','clip_fraction')
            for key in keys:
                x=[float(r[key]) for r in vals if r[key] not in ('',None)]
                out[key+'_mean']=statistics.mean(x) if x else None
                out[key+'_sd']=statistics.stdev(x) if len(x)>1 else None
            means.append(out)
    episodes=[]; summary=[]; paired=[]
    if with_eval:
        raw={}
        expected=set(range(EVAL_SEED,EVAL_SEED+EVAL_EPISODES))
        for v in VARIANTS:
            for seed in SEEDS:
                folder=root/v/f's{seed}'/'holdout_eval'
                prov=json.loads((folder/'evaluation_provenance.json').read_text(encoding='utf-8'))
                if (prov['variant'],int(prov['seed']),int(prov['environment_seed_start']),int(prov['episodes']))!=(v,seed,EVAL_SEED,EVAL_EPISODES):
                    raise ValueError(f'Mismatched holdout provenance: {folder}')
                by={key:{} for key in POLICIES}
                for row in read_csv(folder/'evaluation_episodes.csv'):
                    policy=row['policy'];reset=int(row['reset_seed'])
                    if policy not in by: continue
                    if reset in by[policy]:raise ValueError('Duplicate episode')
                    by[policy][reset]=float(row['return'])
                if any(set(by[policy])!=expected for policy in POLICIES):
                    raise ValueError(f'Missing holdout episodes: {folder}')
                raw[v,seed]=by
                for policy in POLICIES:
                    arr=list(by[policy].values())
                    episodes.append({'variant':v,'seed':seed,'policy':policy,
                                     'mean_return':statistics.mean(arr),'episodes':len(arr),
                                     'return_lt_minus_500':sum(x<-500 for x in arr)})
        for v in VARIANTS:
            for policy in POLICIES:
                vals=[next(r['mean_return'] for r in episodes if r['variant']==v and r['seed']==s and r['policy']==policy) for s in SEEDS]
                summary.append({'variant':v,'policy':policy,'n_seeds':len(vals),
                               'mean_return':statistics.mean(vals), 'sd_across_seeds':statistics.stdev(vals)})
        for v in VARIANTS[1:]:
            for policy in POLICIES:
                effects=[]
                for seed in SEEDS:
                    x=statistics.mean(raw[v,seed][policy][i]-raw['full_retrain',seed][policy][i] for i in sorted(expected))
                    effects.append(x)
                    paired.append({'variant':v,'seed':seed,'policy':policy,'paired_vs_full':x})
                mu=statistics.mean(effects);sd=statistics.stdev(effects)
                summary.append({'variant':v+'_minus_full_retrain','policy':policy,'n_seeds':3,
                                'mean_return':mu,'sd_across_seeds':sd,
                                'ci95_low':mu-T95_DF2*sd/math.sqrt(3),
                                'ci95_high':mu+T95_DF2*sd/math.sqrt(3)})
    return gradient,means,episodes,summary,paired


def write_new(path:Path,rows):
    if not rows:return
    with path.open('x',newline='',encoding='utf-8') as f:
        fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gradients-only',action='store_true',
                   help='Analyze gradients before optional final holdout evaluation')
    args=p.parse_args(argv)
    base=ROOT/'runs/stage51_supplement'
    data=analyze(base,with_eval=not args.gradients_only)
    output=base/'analysis_gradients_only' if args.gradients_only else base/'analysis_complete'
    if output.exists(): raise FileExistsError(f'Refusing to overwrite: {output}')
    output.mkdir(parents=True,exist_ok=False)
    for fn,rows in zip(('gradient_per_seed_step.csv','gradient_by_variant_step.csv',
                        'return_per_seed.csv','return_by_variant.csv','paired_vs_full.csv'),data):
        write_new(output/fn,rows)
    print('Wrote:',output)

if __name__=='__main__':main()
