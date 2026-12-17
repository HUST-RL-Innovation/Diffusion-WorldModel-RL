"""Fit a bootstrapped residual ensemble on Stage3 train.npz; validate on val.npz."""
from __future__ import annotations
import argparse
import csv
import random
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from models.stage5 import ResidualWorldModelEnsemble
from utils import load_config, load_transition_batch


def tensors(path: Path, device: torch.device):
    data = load_transition_batch(path)
    terminals = getattr(data, "terminals", np.zeros_like(data.rewards))
    return [torch.as_tensor(x, dtype=torch.float32, device=device) for x in
            [data.obs, data.actions, data.next_obs, data.rewards, terminals]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/stage5_pendulum.yaml')
    p.add_argument('--steps', type=int)
    p.add_argument('--device', default='cpu')
    p.add_argument('--predict-done', action=argparse.BooleanOptionalAction, default=None,
                   help="Enable/disable the terminal-transition head (default: config)")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    torch.set_num_threads(int(cfg.get('torch_threads', 1)))
    seed = int(cfg.get('seed', 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device)
    train = tensors(ROOT / cfg['data']['train'], device)
    val = tensors(ROOT / cfg['data']['val'], device)
    obs, act, no, reward, done = train
    if obs.shape[0] < 10 or val[0].shape[0] < 2:
        raise ValueError('Stage5 needs >=10 train and >=2 held-out val transitions')
    mc = cfg['world_model']
    predict_done = bool(mc.get('predict_done', False)) if args.predict_done is None else bool(args.predict_done)
    ensemble = ResidualWorldModelEnsemble(obs.shape[-1], act.shape[-1],
        members=int(mc['members']), hidden_dim=int(mc['hidden_dim']),
        pendulum_projection=bool(mc.get('pendulum_projection', False)),
        predict_done=predict_done,
        done_pos_weight=float(mc.get('done_pos_weight', 10.0))).to(device)
    ensemble.fit_statistics(obs, act, no, reward)
    opt = torch.optim.Adam(ensemble.parameters(), lr=float(mc['lr']))
    steps = int(args.steps if args.steps is not None else mc['steps'])
    if steps < 1: raise ValueError('steps must be >=1')
    eval_every, batch_size = int(mc['eval_every']), int(mc['batch_size'])
    best = float('inf')
    checkpoint = ROOT / mc['checkpoint']
    log_file = ROOT / cfg['output_dir'] / 'world_model_training.csv'
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['step','train_loss','val_next_obs_mse','val_reward_mse',
                                               'val_disagreement','val_done_bce','val_done_rate'])
        writer.writeheader()
        for step in range(1, steps+1):
            # Each member has an independent transition-resampled batch.
            ids = torch.randint(0, obs.shape[0], (ensemble.members, batch_size), device=device)
            loss = ensemble.bootstrap_loss(obs, act, no, reward, terminals=done, indices=ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ensemble.parameters(), 10.0)
            opt.step()
            if step == 1 or step % eval_every == 0 or step == steps:
                m = ensemble.validation_metrics(*val)
                score = m['next_obs_mse'] / max(float(mc.get('obs_mse_scale', 1.0)), 1e-8) + \
                    m['reward_mse'] / max(float(mc.get('reward_mse_scale', 1.0)), 1e-8)
                writer.writerow({'step':step, 'train_loss':round(loss.item(), 7),
                                 'val_next_obs_mse':m['next_obs_mse'], 'val_reward_mse':m['reward_mse'],
                                 'val_disagreement':m['disagreement'],
                                 'val_done_bce':m.get('done_bce'), 'val_done_rate':m.get('done_rate')})
                f.flush()
                if score < best:
                    best = score
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(ensemble.payload(step, m), checkpoint)
                print(f'[world] step={step} train={loss.item():.5f} val_next={m["next_obs_mse"]:.6f} '
                      f'val_reward={m["reward_mse"]:.6f} best_score={best:.5f}', flush=True)
    print(f'[world] best checkpoint={checkpoint}')

if __name__ == '__main__':
    main()
