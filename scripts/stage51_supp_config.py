"""Generate strictly isolated Stage5.1 follow-up configurations (never overwrite)."""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (43, 44, 45)
VARIANTS = ('full_retrain', 'no_terminal_q', 'no_imagine_control')
PARAMS = {'full_retrain': (0.10, 1.0), 'no_terminal_q': (0.10, 0.0),
          'no_imagine_control': (0.0, 1.0)}
# Fresh reserve: never use the 60000--60099 Stage5.1 selection results for tuning.
EVAL_SEED, EVAL_EPISODES = 70000, 100
SNAPSHOTS = (0, 50, 100, 250, 500, 1000, 2000, 3000, 4000)


def name(variant: str, seed: int) -> Path:
    if variant not in VARIANTS or seed not in SEEDS:
        raise ValueError('Unknown variant/seed')
    return ROOT / 'configs' / f'stage51_supp_{variant}_s{seed}.yaml'


def build(variant: str, seed: int) -> dict:
    base = ROOT / 'configs' / f'stage51_full_s{seed}.yaml'
    if not base.is_file():
        raise FileNotFoundError(f'Need Stage5.1 full base config: {base}')
    cfg = copy.deepcopy(yaml.safe_load(base.read_text(encoding='utf-8')))
    t = cfg['diffusion']['training']
    if (int(cfg['seed']) != seed or
        float(t['q_weight']) != .25 or float(t['imagined_weight']) != .10 or
        float(t['bc_weight']) != 1.0 or float(t['anchor_weight']) != .5 or
        int(t['steps']) != 4000 or int(cfg['diffusion']['steps']) != 16 or
        int(t['imagination_horizon']) != 2):
        raise ValueError('Base Stage5.1 config changed; investigate before generating')
    if (cfg['diffusion']['initial_checkpoint'] != 'checkpoints/diffusion_pendulum.pt' or
        cfg['world_model']['checkpoint'] != f'checkpoints/stage5/replicas/{seed}/world_ensemble.pt'):
        raise ValueError('Unexpected model origins')
    if not (int(cfg['planner']['candidates']) == 4 and
            int(cfg['planner']['horizon']) == 2 and
            float(cfg['planner']['trust_radius']) == 1.0 and
            cfg['planner']['score_mode'] == 'world_full'):
        raise ValueError('Planner changed from frozen Stage5.1')
    t['imagined_weight'], t['bootstrap_weight'] = PARAMS[variant]
    cfg['diffusion']['checkpoint'] = f'checkpoints/stage51_supplement/{variant}/s{seed}/diffusion_rl.pt'
    cfg['output_dir'] = f'runs/stage51_supplement/{variant}/s{seed}'
    cfg['evaluation'] = {'seed': EVAL_SEED, 'episodes': EVAL_EPISODES,
                          'policies': ['sac','diffusion_bc_ddpm',
                                       'diffusion_rl_ddpm','wm_diffusion_rl']}
    cfg['stage51_supplement'] = {
        'variant': variant, 'training_seed': seed, 'parent_config': f'configs/stage51_full_s{seed}.yaml',
        'snapshots': list(SNAPSHOTS), 'probe_split': 'val',
        'evaluation_seed_start': EVAL_SEED, 'evaluation_seeds_are_final_holdout': True,
        'control_retrains_from_shared_bc': True,
        'world_model_reused': True, 'teacher_reused': True,
    }
    return cfg


def validate(cfg: dict) -> tuple[str, int]:
    meta = cfg.get('stage51_supplement')
    if not isinstance(meta, dict):
        raise ValueError('Not a Stage5.1 follow-up config')
    variant, seed = meta.get('variant'), int(meta.get('training_seed', -1))
    expected = build(variant, seed)
    if cfg != expected:
        raise ValueError('Follow-up config deviates from registered design')
    return variant, seed


def tasks():
    return [(v, s) for v in VARIANTS for s in SEEDS]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    args = p.parse_args(argv)
    for v, s in tasks():
        path = name(v, s)
        wanted = build(v, s)
        if path.exists():
            existing = yaml.safe_load(path.read_text(encoding='utf-8'))
            if existing != wanted:
                raise FileExistsError(f'Different existing file: {path}')
            print('Verified:', path.relative_to(ROOT))
        elif args.check:
            raise FileNotFoundError(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8') as f:
                yaml.safe_dump(wanted, f, sort_keys=False, allow_unicode=True)
            print('Created:', path.relative_to(ROOT))


if __name__ == '__main__':
    main()
