"""Read-only temporal gradient diagnostics at archived training snapshots.

Identical validation indices and torch-noise seeds across variants AT EACH STEP.
Snapshots are trained normally with no probe perturbation. No optimizer steps.
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.stage5 import ResidualWorldModelEnsemble
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from scripts.stage5_train_diffusion import build_policy
from scripts.stage51_gradient_probe import diagnostic_batch
from scripts.stage51_supp_config import SNAPSHOTS, name, tasks, validate
from scripts.stage51_supp_train import sha256, output_paths
from utils import load_config, load_transition_batch
from utils.checkpoint import load_torch_checkpoint

FIELDS = ('grad_norm_weighted_bc','grad_norm_weighted_q',
          'grad_norm_weighted_imagine','grad_norm_weighted_anchor',
          'grad_norm_total_weighted', 'grad_norm_model_only', 'grad_norm_full_imagine',
          'grad_norm_imagine','grad_cos_q_imagine','grad_cos_q_full_imagine',
          'grad_cos_q_model_only','grad_cos_imagine_model_only',
          'terminal_q_abs_share_proxy','clip_fraction','q_imagine_value_corr',
          'model_disagreement', 'q_mean', 'imagined_return_mean',
          'model_only_return_mean', 'imagine_loss', 'full_imagine_loss', 'bc_loss',
          'q_loss','anchor_loss')


def run(config_path: Path, *, device='cpu', batches=4, batch_size=128, probe_seed=24680,
        smoke=False):
    cfg = load_config(config_path)
    variant, seed = validate(cfg)
    if config_path.resolve() != name(variant,seed).resolve():
        raise ValueError('Only registered config path allowed')
    if batches<1 or batch_size<2:
        raise ValueError('Need positive batch count and batch size >=2')
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run on L40 via Slurm')
    out_dir, ckpt_path = output_paths(cfg, 2 if smoke else None)
    # Validation-probe output lives *apart* from training outputs and source files.
    dest=ROOT / ('runs/stage51_supplement_smoke' if smoke else 'runs/stage51_supplement') / 'gradient_probes' / variant / f's{seed}'
    if dest.exists():
        raise FileExistsError(f'Gradient results already exist: {dest}')
    snap_dir=ckpt_path.parent / 'snapshots'
    snaps=(0,1,2) if smoke else SNAPSHOTS
    files = [(step, snap_dir / f'step{step:05d}.pt') for step in snaps]
    for _,p in files:
        if not p.is_file(): raise FileNotFoundError(p)
    input_paths={'world':ROOT/cfg['world_model']['checkpoint'],
                 'teacher':ROOT/cfg['sac']['checkpoint'],
                 'val':ROOT/cfg['data']['val']}
    for p in input_paths.values():
        if not p.is_file(): raise FileNotFoundError(p)
    torch.set_num_threads(int(cfg.get('torch_threads',1)))
    dev=torch.device(device)
    teacher,_ = build_sac_agent_from_checkpoint(input_paths['teacher'], device=dev)
    teacher.eval()
    for p in teacher.parameters():p.requires_grad_(False)
    world=ResidualWorldModelEnsemble.from_checkpoint(input_paths['world'],device=dev)
    lo=teacher.actor.action_low.detach().cpu().numpy()
    hi=teacher.actor.action_high.detach().cpu().numpy()
    policy=build_policy(cfg,(teacher.obs_dim,teacher.action_dim,lo,hi),dev)
    policy.eval()
    data=load_transition_batch(input_paths['val'])
    obs=torch.as_tensor(data.obs,dtype=torch.float32,device=dev)
    act=torch.as_tensor(data.actions,dtype=torch.float32,device=dev)
    if obs.shape[1]!=teacher.obs_dim or act.shape[1]!=teacher.action_dim:
        raise ValueError('Validation dataset has incorrect dimensions')
    # Predraw validation indices once: all snapshots and all ablations share them.
    indices=np.random.default_rng(probe_seed+seed).integers(0,len(data),size=(batches,batch_size))
    rows=[]
    for step,p in files:
        saved=load_torch_checkpoint(p,map_location=dev)
        if (saved.get('condition_type')!='obs' or int(saved['step'])!=step or
                saved['action_dim']!=teacher.action_dim):
            raise ValueError(f'Bad snapshot provenance: {p}')
        policy.load_state_dict(saved['policy_state_dict'],strict=True)
        for b in range(batches):
            # Same noise for the same seed+batch at every training step and variant.
            random.seed(probe_seed+seed+b)
            np.random.seed(probe_seed+seed+b)
            torch.manual_seed(probe_seed+seed+b)
            if device=='cuda':torch.cuda.manual_seed_all(probe_seed+seed+b)
            with torch.enable_grad():
                row=diagnostic_batch(policy,obs[indices[b]],act[indices[b]],
                                     world,teacher,cfg['diffusion']['training'],
                                     float(cfg['sac'].get('gamma',.99)))
            rows.append({'step':step,'batch':b,**row})
        print(f'[probe] {variant}/s{seed}: step {step} / {snaps[-1]}',flush=True)
    # Probe comparison across steps is descriptive; batches are not independent training seeds.
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'gradient_trajectory_batches.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for step in snaps:
        per=[r for r in rows if r['step']==step]
        record={'variant':variant,'training_seed':seed,'step':step,'batches':batches}
        for k in FIELDS:
            vals=[float(r[k]) for r in per if r.get(k) is not None]
            record[k]=float(np.mean(vals)) if vals else None
        bc=record['grad_norm_weighted_bc']
        record['imagine_over_bc']=record['grad_norm_weighted_imagine']/bc if bc>1e-12 else None
        record['q_over_bc']=record['grad_norm_weighted_q']/bc if bc>1e-12 else None
        summary.append(record)
    with (dest/'gradient_trajectory.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    provenance={'variant':variant,'seed':seed,'steps':list(snaps),'batches':batches,
                'batch_size':batch_size,'probe_seed':probe_seed,'split':'val',
                'training_bootstrap_weight':cfg['diffusion']['training']['bootstrap_weight'],
                'source_hashes_sha256':{k:sha256(v) for k,v in input_paths.items()},
                'snapshot_sha256':{str(step):sha256(p) for step,p in files},
                'note':'Gradient metrics at saved snapshots, not causal return attribution. '
                       'Identical minibatches/random noise per seed and snapshot.'}
    with (dest/'probe_provenance.json').open('x',encoding='utf-8') as f:
        json.dump(provenance,f,indent=2,ensure_ascii=False)
    return dest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-index',type=int,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--batches',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args(argv)
    jobs=tasks()
    if not 0<=args.task_index<len(jobs):p.error('Bad task index')
    v,s=jobs[args.task_index]
    print(run(name(v,s),device=args.device,batches=args.batches,
              batch_size=args.batch_size,smoke=args.smoke))


if __name__=='__main__':
    main()
