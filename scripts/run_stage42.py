"""Stage4.2 reproducible early-collapse diagnostics + controlled interventions.

From the repo root:
 python scripts/run_stage42.py --variants baseline,q_norm,critic_delay,actor_anchor,combined --seeds 42,43,44

All variants reuse the same selected offline checkpoint; only online RNG seeds
vary. No claim of independent offline-pretraining statistical significance.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]

# One-factor controls are essential: 'combined' is only a follow-up candidate.
VARIANTS = {
    "baseline": {"online": {}, "stage42": {}},
    "q_norm": {"online": {"normalized_actor_q": True}, "stage42": {}},
    "critic_delay": {"online": {}, "stage42": {"critic_only_steps": 500}},
    "actor_anchor": {"online": {}, "stage42": {
        "actor_anchor_weight": 5.0, "actor_anchor_decay_steps": 2000}},
    "combined": {"online": {"normalized_actor_q": True}, "stage42": {
        "critic_only_steps": 500,
        "actor_anchor_weight": 5.0, "actor_anchor_decay_steps": 2000}},
}


def atomic_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/stage42_pendulum.yaml')
    p.add_argument('--offline-checkpoint', default='checkpoints/hybrid/offline_stable_offline.pt')
    p.add_argument('--variants', default='baseline,q_norm,critic_delay,actor_anchor,combined')
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--online-steps', type=int, default=None)
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--output-root', default='runs/stage42')
    p.add_argument('--checkpoint-root', default='checkpoints/stage42')
    p.add_argument('--device', default='cpu')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    variants = [x.strip() for x in args.variants.split(',') if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(',')]
    if not variants or len(set(variants)) != len(variants) or any(x not in VARIANTS for x in variants):
        p.error(f'Variants must be unique and chosen from {list(VARIANTS)}')
    if not seeds or len(set(seeds)) != len(seeds):
        p.error('--seeds must be unique')
    if args.online_steps is not None and args.online_steps < 1:
        p.error('--online-steps must be positive')
    if args.eval_episodes < 1 or args.eval_every < 1:
        p.error('Evaluation cadence and episode count must be positive')

    cfg_path = (ROOT / args.config).resolve()
    source = (ROOT / args.offline_checkpoint).resolve()
    if not args.dry_run and not source.is_file():
        p.error(f'Offline checkpoint missing: {source}')
    base = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    if not base.get('stage42', {}).get('enabled'):
        p.error('Stage4.2 YAML must set stage42.enabled: true')
    steps = args.online_steps if args.online_steps is not None else int(base['online']['environment_steps'])
    out = (ROOT / args.output_root).resolve()
    ckpt_root = (ROOT / args.checkpoint_root).resolve()
    manifest_path = out / 'manifest.json'
    params = dict(source=str(source), base_config=str(cfg_path), seeds=seeds,
                  variants=variants, online_steps=steps,
                  eval_every=args.eval_every,
                  eval_episodes=args.eval_episodes,
                  checkpoint_root=str(ckpt_root))
    if manifest_path.exists() and not args.force:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('parameters') != params:
            p.error('Existing manifest parameters differ. Use a NEW output/checkpoint root.')
    else:
        manifest = {
            'schema_version': 2, 'description': 'Stage4.2 online SAC early-collapse diagnostics',
            'offline_pretraining_seed_shared': True,
            'offline_checkpoint': str(source), 'base_config': str(cfg_path),
            'parameters': params, 'experiments': [],
        }
        for variant in variants:
            for seed in seeds:
                tag = f'{variant}_s{seed}'
                manifest['experiments'].append({
                    'variant': variant, 'training_seed': seed, 'run_id': tag,
                    'config': str(out / 'configs' / f'{tag}.yaml'),
                    'summary': str(out / tag / 'model_summary.json'),
                    'checkpoint_directory': str(ckpt_root / tag), 'status': 'pending',
                })
    for record in manifest['experiments']:
        cfg = deepcopy(base)
        variant = record['variant']
        cfg['seed'] = int(record['training_seed'])
        cfg['online'].update(VARIANTS[variant]['online'])
        cfg['stage42'].update(VARIANTS[variant]['stage42'])
        cfg['online'].update({'environment_steps': steps, 'eval_every': args.eval_every,
                              'save_eval_checkpoints': True})
        cfg['evaluation']['episodes'] = args.eval_episodes
        cfg['outputs'].update({'directory': str(Path(record['summary']).parent),
                               'checkpoint_directory': record['checkpoint_directory']})
        cfg_path_variant = Path(record['config'])
        cfg_path_variant.parent.mkdir(parents=True, exist_ok=True)
        cfg_path_variant.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
        dest_summary = Path(record['summary'])
        if dest_summary.exists() and not args.force:
            record['status'] = 'complete'
            print(f'[SKIP existing] {record["run_id"]}', flush=True)
            atomic_json(manifest_path, manifest)
            continue
        command = [sys.executable, str(ROOT / 'scripts/train_hybrid.py'),
                   '--mode', 'hybrid', '--config', str(cfg_path_variant),
                   '--offline-checkpoint', str(source), '--seed', str(record['training_seed']),
                   '--run-name', 'model', '--device', args.device]
        print(f'[{"DRY RUN" if args.dry_run else "RUN"}] {record["run_id"]}', flush=True)
        if args.dry_run:
            print(' '.join(command), flush=True)
        else:
            record['status'] = 'running'
            atomic_json(manifest_path, manifest)
            try:
                env = os.environ.copy()
                if args.device == 'cpu':
                    env.setdefault('OMP_NUM_THREADS', '1')
                    env.setdefault('MKL_NUM_THREADS', '1')
                subprocess.run(command, cwd=ROOT, check=True, env=env)
                record['status'] = 'complete'
            except subprocess.CalledProcessError:
                record['status'] = 'failed'
                atomic_json(manifest_path, manifest)
                raise
        atomic_json(manifest_path, manifest)
    atomic_json(manifest_path, manifest)
    print('Results:', manifest_path)
    print('Evaluate: python scripts/evaluate_stage41.py --manifest', manifest_path,
          '--episodes 50 --steps 0,250,500,1000,2000,4000,6000,8000,10000')


if __name__ == '__main__':
    main()
