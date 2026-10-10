"""Held-out world-model open-loop diagnostics using *recorded* action sequences."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from models.stage5 import ResidualWorldModelEnsemble
from utils import load_config, load_transition_batch


def episode_windows(data, horizon: int):
    """Return starts for contiguous, same-episode trajectories of given length."""
    if data.episode_ids is None:
        raise ValueError('Open-loop diagnostics require episode_ids; recollect Stage3 dataset')
    starts=[]
    for i in range(len(data)-horizon+1):
        if data.episode_ids[i] != data.episode_ids[i+horizon-1]:continue
        if np.any(data.dones[i:i+horizon-1] > 0):continue
        # Validate stored one-step next_obs consistency within episodes.
        if not np.allclose(data.next_obs[i:i+horizon-1],data.obs[i+1:i+horizon],atol=1e-4,rtol=1e-4):
            continue
        starts.append(i)
    return np.array(starts,dtype=np.int64)


@torch.no_grad()
def diagnose(model, data, horizons, max_starts=100, seed=42, device='cpu'):
    obs=torch.as_tensor(data.obs,device=device)
    act=torch.as_tensor(data.actions,device=device)
    next_obs=torch.as_tensor(data.next_obs,device=device)
    rng=np.random.default_rng(seed)
    records=[]
    for horizon in horizons:
        starts=episode_windows(data,horizon)
        if len(starts)==0:
            raise ValueError(f'No valid {horizon}-step contiguous windows in dataset')
        if len(starts)>max_starts:starts=rng.choice(starts,max_starts,replace=False)
        start=torch.as_tensor(starts,device=device)
        state=obs[start]
        for t in range(horizon):
            state,_,_ = model.predict(state,act[start+t])
        truth=next_obs[start+horizon-1]
        error=(state-truth).pow(2).mean(dim=-1)
        records.append({'horizon':horizon,'n_windows':len(starts),
                        'open_loop_mse':float(error.mean()),
                        'open_loop_mae':float((state-truth).abs().mean())})
    return records


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/stage5_pendulum.yaml')
    p.add_argument('--horizons',default=None)
    p.add_argument('--max-windows',type=int,default=100)
    p.add_argument('--device',default='cpu')
    args=p.parse_args(argv)
    cfg=load_config(args.config)
    torch.set_num_threads(int(cfg.get('torch_threads',1)))
    model=ResidualWorldModelEnsemble.from_checkpoint(ROOT/cfg['world_model']['checkpoint'],device=args.device)
    data=load_transition_batch(ROOT/cfg['data']['test'])
    horizon_values=args.horizons if args.horizons is not None else cfg['world_model'].get('diagnostic_horizons',[1,2,5,10,20])
    horizons=[int(x) for x in horizon_values.split(',')] if isinstance(horizon_values,str) else [int(x) for x in horizon_values]
    if min(horizons)<1 or args.max_windows<1: raise ValueError('Horizon/max-windows must be positive')
    results=diagnose(model,data,horizons,args.max_windows,int(cfg['seed']),args.device)
    out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
    with (out/'world_model_open_loop.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    (out/'world_model_open_loop.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    for row in results:print('[diagnostics]',row,flush=True)

if __name__=='__main__':main()
