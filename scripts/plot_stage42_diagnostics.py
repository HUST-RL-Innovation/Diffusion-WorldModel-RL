"""Plot observer-only Stage4.2 diagnostic CSV from a run directory."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, help='model_stage42_diagnostics.csv')
    parser.add_argument('--output', default=None, help='output directory (PNG per metric)')
    args = parser.parse_args()
    import matplotlib.pyplot as plt
    source = Path(args.csv)
    target = Path(args.output) if args.output else source.parent / 'plots'
    target.mkdir(parents=True, exist_ok=True)
    with source.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'No Stage4.2 diagnostic rows in {source}')
    x = [int(row['online_step']) for row in rows]
    for key in ['actor_ref_mse', 'q_data_disagreement', 'td_proxy_mse_q1',
                'alpha', 'actor_log_std_mean', 'offline_fraction_actual']:
        fig, ax = plt.subplots(figsize=(7.5, 4.3))
        ax.plot(x, [float(row[key]) if row[key] else float('nan') for row in rows], marker='o')
        ax.set(xlabel='New online training environment steps', ylabel=key, title=f'Stage4.2 {key}')
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(target / f'{key}.png', dpi=150)
        plt.close(fig)
    print('Saved plots to', target)


if __name__ == '__main__':
    main()
