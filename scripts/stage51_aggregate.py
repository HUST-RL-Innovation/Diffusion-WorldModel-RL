"""Aggregate Stage5.1 pre-registered holdout returns across 3 training seeds.

No pseudoreplication: 100 episodes quantify within-seed effects, but the
independent Stage5.1 training replicate count is three (teacher/data shared).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.stage51_make_configs import SEEDS, VARIANTS, EVAL_POLICIES, EVAL_SEED, EVAL_EPISODES


def read_episodes(variant: str, seed: int) -> dict[str, dict[int, float]]:
    base = ROOT / 'runs/stage51' / variant / f's{seed}'
    path = base / 'evaluation_episodes.csv'
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}; has the evaluation array finished?')
    by_policy = {name: {} for name in EVAL_POLICIES}
    with path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            policy, reset = row['policy'], int(row['reset_seed'])
            if policy not in by_policy or reset in by_policy[policy]:
                raise ValueError(f'Unexpected/duplicate policy/reset seed in {path}: {row}')
            by_policy[policy][reset] = float(row['return'])
    expected = set(range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES))
    for name, values in by_policy.items():
        if set(values) != expected:
            raise ValueError(f'{path}: {name} has wrong/missing evaluation seeds')
    summary = json.loads((base/'evaluation_summary.json').read_text(encoding='utf-8'))
    if (int(summary['evaluation_reset_seed']) != EVAL_SEED or
            int(summary['episodes_per_policy']) != EVAL_EPISODES):
        raise ValueError(f'{base}: wrong evaluation budget')
    provenance = json.loads((base/'eval_provenance.json').read_text(encoding='utf-8'))
    if provenance['variant'] != variant or int(provenance['seed']) != seed:
        raise ValueError(f'{base}: mismatched provenance')
    return by_policy


def write_csv(path: Path, rows: list[dict]):
    if path.exists():
        raise FileExistsError(f'Won\'t overwrite existing analysis: {path}')
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', default='runs/stage51/analysis')
    args = p.parse_args(argv)
    data = {(variant, seed): read_episodes(variant, seed)
            for variant in VARIANTS for seed in SEEDS}
    by_seed, contrasts, summary = [], [], []
    for variant in VARIANTS:
        for policy in EVAL_POLICIES:
            means = []
            for seed in SEEDS:
                vals = np.array([data[variant, seed][policy][i]
                                 for i in range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES)])
                avg = float(vals.mean())
                means.append(avg)
                by_seed.append({'variant': variant, 'seed': seed, 'policy': policy,
                                'n_episodes': len(vals), 'mean_return': avg,
                                'std_episode_return': float(vals.std(ddof=1)),
                                'return_lt_minus_500': int((vals < -500).sum())})
            summary.append({'variant': variant, 'policy': policy,
                            'n_training_seeds': len(SEEDS),
                            'mean_of_seed_means': float(np.mean(means)),
                            'sd_across_training_seeds': float(np.std(means, ddof=1)),
                            'ci95_low': '', 'ci95_high': ''})
    # Pair with Full at the *same training seed and env reset seed*, only for
    # RL direct policy and trust-region planner. Confidence intervals are
    # computed on 3 training seed means (t_0.975,df=2), not on 300 episodes.
    T_975_DF2 = 4.302652729911275
    for variant in VARIANTS[1:]:
        for policy in ('diffusion_rl_ddpm', 'wm_diffusion_rl'):
            effects = []
            for seed in SEEDS:
                paired = [data[variant, seed][policy][i] - data['full', seed][policy][i]
                          for i in range(EVAL_SEED, EVAL_SEED + EVAL_EPISODES)]
                effect = float(np.mean(paired))
                effects.append(effect)
                contrasts.append({'variant': variant, 'seed': seed, 'policy': policy,
                                  'reference': 'full', 'paired_mean_delta': effect,
                                  'paired_episode_sd': float(np.std(paired, ddof=1))})
            mean = float(np.mean(effects))
            sd = float(np.std(effects, ddof=1))
            summary.append({'variant': variant, 'policy': policy+' - full paired delta',
                            'n_training_seeds': len(SEEDS),
                            'mean_of_seed_means': mean,
                            'sd_across_training_seeds': sd,
                            'ci95_low': mean - T_975_DF2 * sd / math.sqrt(len(SEEDS)),
                            'ci95_high': mean + T_975_DF2 * sd / math.sqrt(len(SEEDS))})
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'per_seed.csv', by_seed)
    write_csv(out/'paired_vs_full.csv', contrasts)
    write_csv(out/'aggregate.csv', summary)
    summary_notes = ('3 Stage5 training seeds, shared offline dataset/SAC/BC; '
                     'identical 100 held-out environment reset seeds across all comparisons; '
                     'the 300 episodes are not 300 independent training runs. '
                     'No superiority to SAC should be asserted without measured comparisons.')
    with (out/'README.txt').open('x', encoding='utf-8') as f:
        f.write(summary_notes + '\n')
    print('[stage51] analysis written:', out)
    for record in summary:
        if record['policy'] == 'wm_diffusion_rl':
            print(f"  {record['variant']:12s} Trust return: "
                  f"{record['mean_of_seed_means']:+.3f} "
                  f"+/- {record['sd_across_training_seeds']:.3f} (train-seed SD)")
    print(summary_notes)


if __name__ == '__main__':
    main()
