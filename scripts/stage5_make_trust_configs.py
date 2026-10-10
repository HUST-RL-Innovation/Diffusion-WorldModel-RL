"""Create three Stage5 action trust-region ablation configs from the installed base."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='configs/stage5_pendulum.yaml')
    args = parser.parse_args()
    base = yaml.safe_load(Path(args.base).read_text(encoding='utf-8'))
    cases = [('r025', 0.25), ('r050', 0.5), ('r100', 1.0)]
    for tag, radius in cases:
        config = copy.deepcopy(base)
        config['planner'].update(candidates=4, horizon=2, score_mode='world_full', trust_radius=radius)
        config['output_dir'] = f'runs/stage5/trust_k4_{tag}'
        out = Path(f'configs/stage5_trust_k4_{tag}.yaml')
        if out.exists():
            raise SystemExit(f'Refusing to overwrite existing {out}')
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True), encoding='utf-8')
        print(f'[config] {out} trust_radius={radius}')


if __name__ == '__main__':
    main()
