"""Stage6.7: build a MountainCarContinuous expert dataset with a bang-bang
energy-pumping controller.  Used as the second-task BC/diffusion dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import collect_transitions, infer_env_spec
from envs.task_registry import make_task_env
from utils import save_transition_batch, split_by_episode


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def expert_policy(obs: np.ndarray) -> np.ndarray:
    position, velocity = (float(x) for x in np.asarray(obs, dtype=np.float32).reshape(-1))
    if position < -0.5:
        action = 1.0
    else:
        action = 1.0 if velocity >= 0.0 else -1.0
    return np.asarray([action], dtype=np.float32)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261022)
    p.add_argument("--out", default="data/stage67/mountaincar_expert")
    args = p.parse_args(argv)
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    env = make_task_env("mountaincar", seed=args.seed)
    try:
        spec = infer_env_spec(env)
        data = collect_transitions(
            env,
            num_episodes=args.episodes,
            policy=expert_policy,
            seed=args.seed,
            env_id="MountainCarContinuous-v0",
        )
    finally:
        env.close()
    train, val, test = split_by_episode(data, train_ratio=0.70, val_ratio=0.15, seed=args.seed)
    out.mkdir(parents=True, exist_ok=True)
    save_transition_batch(out / "train.npz", train)
    save_transition_batch(out / "val.npz", val)
    save_transition_batch(out / "test.npz", test)
    returns = {}
    for episode in np.unique(data.episode_ids):
        mask = data.episode_ids == episode
        returns[int(episode)] = float(data.rewards[mask].sum())
    manifest = {
        "task": "mountaincar",
        "source": "bang-bang energy pumping heuristic",
        "seed": args.seed,
        "episodes": args.episodes,
        "obs_dim": int(spec.obs_dim),
        "action_dim": int(spec.action_dim),
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "episode_returns": {str(k): v for k, v in sorted(returns.items())},
        "mean_episode_return": float(np.mean(list(returns.values()))),
        "success_episodes": int(sum(v > 80.0 for v in returns.values())),
        "files_sha256": {p.name: sha256(p) for p in (out / "train.npz", out / "val.npz", out / "test.npz")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("counts", "mean_episode_return", "success_episodes", "episodes")}, indent=2))


if __name__ == "__main__":
    main()
