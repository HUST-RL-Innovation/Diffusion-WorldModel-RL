"""Summarize all twelve Stage5.1 gradient probes; no checkpoint/old CSV edits."""
from __future__ import annotations
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('full', 'no_q', 'no_imagine', 'neither')
SEEDS = (43, 44, 45)
KEYS = ('grad_cos_q_imagine', 'grad_cos_q_model_only',
        'grad_norm_bc', 'grad_norm_q', 'grad_norm_imagine',
        'grad_norm_model_only', 'grad_norm_anchor',
        'grad_norm_weighted_bc', 'grad_norm_weighted_q',
        'grad_norm_weighted_imagine', 'grad_norm_weighted_anchor',
        'grad_norm_total_weighted', 'clip_fraction',
        'terminal_q_abs_share_proxy', 'q_imagine_value_corr')


def collect(root: Path):
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            path = root / variant / f's{seed}' / 'gradient_summary.json'
            if not path.is_file():
                raise FileNotFoundError(f'Need all 12 results before summarizing: {path}')
            d = json.loads(path.read_text(encoding='utf-8'))
            if d['variant'] != variant or d['training_seed'] != seed:
                raise ValueError(f'Provenance mismatch: {path}')
            rows.append(dict(variant=variant, seed=seed,
                             **{k: d.get(k) for k in KEYS}))
    return rows


def summarize(rows):
    summaries = []
    for variant in VARIANTS:
        subset = [r for r in rows if r['variant'] == variant]
        result = {'variant': variant, 'training_seeds': len(subset)}
        for key in KEYS:
            values = [float(r[key]) for r in subset if r[key] is not None]
            result[key + '_mean'] = statistics.mean(values) if values else None
            result[key + '_sd_across_seeds'] = statistics.stdev(values) if len(values) >= 2 else None
        summaries.append(result)
    return summaries


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT / 'runs/stage51/diagnostics/gradient')
    args = p.parse_args(argv)
    rows = collect(args.root)
    report = summarize(rows)
    folder = args.root / 'analysis'
    folder.mkdir(parents=True, exist_ok=True)
    per_seed = folder / 'gradient_per_seed.csv'
    overall = folder / 'gradient_by_variant.csv'
    if per_seed.exists() or overall.exists():
        raise FileExistsError('Analysis already exists; inspect before rerunning, never overwrite')
    write_csv(per_seed, rows)
    write_csv(overall, report)
    print('Saved:', per_seed, overall)


if __name__ == '__main__':
    run()
