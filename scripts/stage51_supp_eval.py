"""Guarded final holdout evaluation; don't tune hyperparameters with its results."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.stage51_supp_config import EVAL_EPISODES,EVAL_SEED,name,tasks,validate
from scripts.stage51_supp_train import sha256
from scripts.stage5_evaluate import evaluate
from utils import load_config


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-index',type=int,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=p.parse_args(argv)
    jobs=tasks()
    if not 0<=args.task_index<len(jobs):p.error('bad task index')
    v,s=jobs[args.task_index]
    cfg=load_config(name(v,s));validate(cfg)
    if cfg['evaluation']['seed']!=EVAL_SEED or cfg['evaluation']['episodes']!=EVAL_EPISODES:
        raise ValueError('Unexpected evaluation seed budget')
    original=ROOT/cfg['diffusion']['checkpoint']
    if not original.is_file():raise FileNotFoundError(original)
    output=ROOT/cfg['output_dir']
    # Stage5 evaluate always writes into cfg output_dir; isolate into eval/ subdir.
    evaluation_dir=output/'holdout_eval'
    if evaluation_dir.exists():
        raise FileExistsError(f'Holdout already exists: {evaluation_dir}')
    cfg=dict(cfg);cfg['output_dir']=str(evaluation_dir.relative_to(ROOT))
    print(f'[holdout] {v}/s{s}, reset seeds {EVAL_SEED}..{EVAL_SEED+EVAL_EPISODES-1}',flush=True)
    stats=evaluate(cfg,device=args.device)
    provenance={'variant':v,'seed':s,'environment_seed_start':EVAL_SEED,
                'episodes':EVAL_EPISODES,'checkpoint_sha256':sha256(original),
                'source_config':str(name(v,s).relative_to(ROOT)),'summary':stats}
    with (evaluation_dir/'evaluation_provenance.json').open('x',encoding='utf-8') as f:
        json.dump(provenance,f,indent=2)

if __name__=='__main__':main()
