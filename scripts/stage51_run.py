"""Safely run one Stage5.1 loss-ablation train or evaluation task.

Full uses frozen original Stage5 weights; train is deliberately forbidden for it.
Separate array jobs run train first, then evaluate on pre-registered held-out seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.stage51_make_configs import (SEEDS, VARIANTS, WEIGHTS, config_path)
from utils import load_config
from utils.checkpoint import load_torch_checkpoint


def select_task(mode: str, index: int) -> tuple[str, int]:
    variants = VARIANTS if mode == 'eval' else tuple(v for v in VARIANTS if v != 'full')
    jobs = [(variant, seed) for variant in variants for seed in SEEDS]
    if index < 0 or index >= len(jobs):
        raise ValueError(f'Invalid {mode} task index {index}; expected 0..{len(jobs)-1}')
    return jobs[index]


def require_inputs(cfg: dict, variant: str, seed: int, mode: str):
    required = [cfg['sac']['checkpoint'], cfg['diffusion']['initial_checkpoint'],
                cfg['world_model']['checkpoint'], cfg['data']['train']]
    if mode == 'eval':
        required.append(cfg['diffusion']['checkpoint'])
    for entry in required:
        if not (ROOT / entry).is_file():
            raise FileNotFoundError(f'{variant}/s{seed}: required file missing: {entry}')
    q, imagined = WEIGHTS[variant]
    t = cfg['diffusion']['training']
    assert (float(t['q_weight']), float(t['imagined_weight'])) == (q, imagined)
    if variant != 'full':
        assert cfg['diffusion']['checkpoint'] == f'checkpoints/stage51/{variant}/s{seed}/diffusion_rl.pt'
    assert cfg['diffusion']['initial_checkpoint'] != cfg['diffusion']['checkpoint']
    assert cfg['stage51']['training_seed'] == seed
    assert cfg['stage51']['variant'] == variant
    assert int(cfg['evaluation']['seed']) == 60000 and int(cfg['evaluation']['episodes']) == 100
    assert (cfg['planner']['candidates'], cfg['planner']['horizon'],
            cfg['planner']['score_mode'], cfg['planner']['trust_radius']) == (4, 2, 'world_full', 1.0)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_provenance(cfg: dict, variant: str, seed: int, mode: str):
    out_dir = ROOT / cfg['output_dir']
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ('train_provenance.json' if mode == 'train' else 'eval_provenance.json')
    if path.exists():
        raise FileExistsError(f'Would overwrite provenance: {path}')
    paths = {'teacher': cfg['sac']['checkpoint'],
             'bc_init': cfg['diffusion']['initial_checkpoint'],
             'world': cfg['world_model']['checkpoint']}
    if mode == 'eval':
        paths['policy'] = cfg['diffusion']['checkpoint']
    provenance = {'variant': variant, 'seed': seed, 'mode': mode,
                  'loss_weights': {'q': WEIGHTS[variant][0], 'imagined': WEIGHTS[variant][1]},
                  'config': f'configs/stage51_{variant}_s{seed}.yaml',
                  'eval_seed': cfg['evaluation']['seed'],
                  'eval_episodes': cfg['evaluation']['episodes'],
                  'source_checkpoint_sha256': {name: file_sha256(ROOT / file)
                                               for name, file in paths.items()}}
    # Exclusive write prevents clobber if the same Slurm task is resubmitted.
    with path.open('x', encoding='utf-8') as f:
        json.dump(provenance, f, indent=2)
    print('[stage51] provenance saved', path, flush=True)


def run(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('train', 'eval'), required=True)
    p.add_argument('--task-index', type=int, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args(argv)
    variant, seed = select_task(args.mode, args.task_index)
    cfg_path = config_path(variant, seed)
    if not cfg_path.is_file():
        p.error(f'Missing generated config {cfg_path}; run stage51_make_configs.py first')
    cfg = load_config(cfg_path)
    require_inputs(cfg, variant, seed, args.mode)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; submit through Slurm on an L40 node')
    output_dir = ROOT / cfg['output_dir']
    checkpoint = ROOT / cfg['diffusion']['checkpoint']
    mode = args.mode
    if mode == 'train':
        if variant == 'full':
            raise ValueError('Full Stage5 checkpoint is reused; never retrain or overwrite it')
        if checkpoint.exists() or (output_dir / 'diffusion_training.csv').exists():
            raise FileExistsError(f'Output already exists; inspect, do not overwrite: {checkpoint}')
        script = 'stage5_train_diffusion.py'
        extras = ['--fail-if-exists']
    else:
        targets = ['evaluation_summary.json', 'evaluation_episodes.csv',
                   'paired_deltas.csv']
        if any((output_dir / file).exists() for file in targets):
            raise FileExistsError(f'Evaluation output already exists in {output_dir}')
        script = 'stage5_evaluate.py'
        extras = ['--episodes', '100', '--policies', ','.join(cfg['evaluation']['policies'])]
    write_provenance(cfg, variant, seed, mode)
    cmd = [sys.executable, '-u', str(ROOT / 'scripts' / script),
           '--config', str(cfg_path), '--device', args.device, *extras]
    print('[stage51] Starting:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f'[stage51] {mode} completed: {variant}/s{seed}', flush=True)


if __name__ == '__main__':
    run()
