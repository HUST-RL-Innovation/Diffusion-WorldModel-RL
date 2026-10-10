"""Plot Stage5 learning metrics and evaluation summaries without modifying source CSV."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from utils import load_config

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/stage5_pendulum.yaml')
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg=load_config(args.config)
    out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
    for file,xkey,fields in [('world_model_training.csv','step',['val_next_obs_mse','val_reward_mse']),
                              ('diffusion_training.csv','step',['bc','q_mean','model_disagreement'])]:
        path=out/file
        if not path.exists():continue
        with path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
        if not rows:continue
        fig,axes=plt.subplots(len(fields),1,figsize=(8,2.7*len(fields)),sharex=True)
        for ax,field in zip(axes,fields):
            ax.plot([int(r[xkey]) for r in rows],[float(r[field]) for r in rows],marker='.',markersize=2)
            ax.set_ylabel(field);ax.grid(alpha=.25)
        axes[-1].set_xlabel('Gradient update step')
        fig.tight_layout(); fig.savefig(out/f'{path.stem}.png',dpi=140);plt.close(fig)
    ev=out/'evaluation_summary.json'
    if ev.exists():
        data=json.loads(ev.read_text(encoding='utf-8'))['summary']
        labels=list(data); vals=[data[n]['mean'] for n in labels]
        fig,ax=plt.subplots(figsize=(max(9,len(labels)*1.4),4.5))
        ax.bar(range(len(labels)),vals)
        ax.set_xticks(range(len(labels)),labels,rotation=28,ha='right')
        ax.set_ylabel('Mean episode return (higher is better)')
        ax.grid(alpha=.25,axis='y');fig.tight_layout()
        fig.savefig(out/'evaluation_comparison.png',dpi=140);plt.close(fig)
    print(f'[plot] Saved available figures under {out}')

if __name__=='__main__':main()
