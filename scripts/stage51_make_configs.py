"""Create immutable Stage5.1 ablation configs from *run-proven* Stage5 replicas.

Run from the repository root. Default behavior is create-if-absent, never overwrite.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)
VARIANTS = ('full', 'no_q', 'no_imagine', 'neither')
WEIGHTS = {'full': (0.25, 0.10), 'no_q': (0.0, 0.10),
           'no_imagine': (0.25, 0.0), 'neither': (0.0, 0.0)}
EVAL_SEED, EVAL_EPISODES = 60000, 100  # Pre-register: do not tune on these results.
EVAL_POLICIES = ['sac', 'diffusion_bc_ddpm', 'diffusion_rl_ddpm', 'wm_diffusion_rl']


def config_path(variant: str, seed: int) -> Path:
    if variant not in VARIANTS or seed not in SEEDS:
        raise ValueError(f'Invalid variant/seed: {variant}/{seed}')
    return ROOT / 'configs' / f'stage51_{variant}_s{seed}.yaml'


def build_config(variant: str, seed: int, eval_seed: int = EVAL_SEED,
                 eval_episodes: int = EVAL_EPISODES) -> dict:
    source = ROOT / 'configs' / f'stage5_replica_s{seed}.yaml'
    if not source.is_file():
        raise FileNotFoundError(f'Requires the verified Stage5 source configuration: {source}')
    cfg = copy.deepcopy(yaml.safe_load(source.read_text(encoding='utf-8')))
    t = cfg['diffusion']['training']
    q, imagine = WEIGHTS[variant]
    # Fail closed if someone accidentally changed the archived baseline recipe.
    assert int(cfg['seed']) == seed
    assert float(t['q_weight']) == 0.25 and float(t['imagined_weight']) == 0.10
    assert float(t['bc_weight']) == 1.0 and float(t['anchor_weight']) == 0.5
    assert int(t['steps']) == 4000 and int(cfg['diffusion']['steps']) == 16
    assert int(t['imagination_horizon']) == 2
    assert cfg['diffusion']['initial_checkpoint'] == 'checkpoints/diffusion_pendulum.pt'
    assert cfg['world_model']['checkpoint'] == f'checkpoints/stage5/replicas/{seed}/world_ensemble.pt'
    assert cfg['diffusion']['checkpoint'] == f'checkpoints/stage5/replicas/{seed}/diffusion_rl.pt'
    pc = cfg['planner']
    assert (int(pc['candidates']), int(pc['horizon']), pc['score_mode'],
            float(pc['trust_radius'])) == (4, 2, 'world_full', 1.0)
    t['q_weight'], t['imagined_weight'] = q, imagine
    if variant != 'full':
        cfg['diffusion']['checkpoint'] = f'checkpoints/stage51/{variant}/s{seed}/diffusion_rl.pt'
    # full = read-only original checkpoint; evaluation results live under stage51.
    cfg['output_dir'] = f'runs/stage51/{variant}/s{seed}'
    cfg['evaluation']['seed'] = int(eval_seed)
    cfg['evaluation']['episodes'] = int(eval_episodes)
    cfg['evaluation']['policies'] = list(EVAL_POLICIES)
    cfg['stage51'] = {
        'variant': variant, 'training_seed': seed,
        'source_config': f'configs/stage5_replica_s{seed}.yaml',
        'reused_full_checkpoint': variant == 'full',
        'shared_sac_and_bc_pretraining': True,
        'world_model_reused_from_stage5': True,
        'evaluation_seeds_pre_registered': True,
    }
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='Check that generated files match; do not write')
    args = p.parse_args(argv)
    for variant in VARIANTS:
        for seed in SEEDS:
            path = config_path(variant, seed)
            cfg = build_config(variant, seed)
            expected = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            if path.exists():
                existing = yaml.safe_load(path.read_text(encoding='utf-8'))
                if existing != cfg:
                    raise FileExistsError(f'Existing configuration differs; investigate manually: {path}')
                print(f'[verified] {path.relative_to(ROOT)}')
            elif args.check:
                raise FileNotFoundError(f'Missing config: {path}')
            else:
                with path.open('x', encoding='utf-8') as f:
                    f.write(expected)
                print(f'[created] {path.relative_to(ROOT)}')
    if not args.check:
        print(json.dumps({'variants': VARIANTS, 'training_seeds': SEEDS,
                          'eval_reset_seed_start': EVAL_SEED,
                          'episodes_per_policy': EVAL_EPISODES}, indent=2))


if __name__ == '__main__':
    main()
