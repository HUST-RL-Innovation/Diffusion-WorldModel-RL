"""Fixed offline-test-observation diagnostics for Stage5.1 diffusion actors.

These are descriptive action/Q/model statistics, not true closed-loop returns.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from models.stage5 import ResidualWorldModelEnsemble
from scripts.stage5_train_diffusion import load_trained_policy
from scripts.stage51_make_configs import config_path
from scripts.stage51_run import select_task
from utils import load_config, load_transition_batch


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-index', type=int, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--sample-size', type=int, default=1024)
    args = p.parse_args(argv)
    variant, seed = select_task('eval', args.task_index)
    cfg = load_config(config_path(variant, seed))
    out = ROOT / cfg['output_dir'] / 'action_diagnostics.json'
    if out.exists():
        raise FileExistsError(f'Will not overwrite: {out}')
    if args.sample_size < 1:
        p.error('sample-size must be positive')
    torch.set_num_threads(int(cfg.get('torch_threads', 1)))
    data = load_transition_batch(ROOT / cfg['data']['test'])
    idx = np.random.default_rng(20981010).choice(len(data), min(len(data), args.sample_size), replace=False)
    obs = torch.as_tensor(data.obs[idx], dtype=torch.float32, device=args.device)
    sac, _ = build_sac_agent_from_checkpoint(ROOT / cfg['sac']['checkpoint'], device=args.device)
    sac.eval()
    model = load_trained_policy(ROOT / cfg['diffusion']['checkpoint'], cfg, sac, args.device)
    world = ResidualWorldModelEnsemble.from_checkpoint(ROOT / cfg['world_model']['checkpoint'], device=args.device)
    torch.manual_seed(20981010)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(20981010)
    with torch.no_grad():
        sampled = model.sample(obs)
        sac_action, _ = sac.actor.sample(obs, deterministic=True, with_logprob=False)
        q_min = torch.minimum(sac.q1(obs, sampled), sac.q2(obs, sampled))
        _, rewards, disagreement = world.predict(obs, sampled)
        low = sac.actor.action_low.reshape(1, -1)
        high = sac.actor.action_high.reshape(1, -1)
        half_span = (high-low)/2
        # Fraction of individual action dimensions >=99% of normalized bound.
        normalized = ((sampled - (low + high)/2) / half_span).abs()
        stats = {
            'variant': variant, 'training_seed': seed,
            'obs_split': 'test', 'n_observations': int(obs.shape[0]),
            'mean_abs_action': float(sampled.abs().mean()),
            'action_mean': float(sampled.mean()),
            'action_std': float(sampled.std(unbiased=False)),
            'saturation_fraction_99pct': float((normalized >= 0.99).float().mean()),
            'sac_anchor_normalized_mse': float((((sampled-sac_action)/half_span)**2).mean()),
            'teacher_q_mean': float(q_min.mean()),
            'predicted_first_reward_mean': float(rewards.mean()),
            'world_disagreement_mean': float(disagreement.mean()),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(f'[diagnostics] {variant}/s{seed}: {json.dumps(stats)}', flush=True)


if __name__ == '__main__':
    main()
