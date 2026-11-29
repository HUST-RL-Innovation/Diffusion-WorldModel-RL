"""Collect LunarLanderContinuous-v3 demonstrations from the trained SAC teacher."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import collect_transitions, infer_env_spec, make_env_from_config
from models.sac.checkpoint import build_sac_agent_from_checkpoint
from utils import save_transition_batch, split_by_episode


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/stage74/sac_lunar_s43.pt")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--out", default="data/stage74/lunarlander/sac_s43")
    args = p.parse_args(argv)
    device = torch.device("cpu")
    teacher = build_sac_agent_from_checkpoint(ROOT / args.checkpoint, device=device)[0]
    env = make_env_from_config({"id": "LunarLanderContinuous-v3", "horizon": 1000}, seed=args.seed)
    try:
        spec = infer_env_spec(env)
        data = collect_transitions(
            env, num_episodes=args.episodes,
            policy=lambda obs: teacher.act(obs, deterministic=False),
            seed=args.seed, env_id="LunarLanderContinuous-v3",
        )
    finally:
        env.close()
    train, val, test = split_by_episode(data, train_ratio=0.70, val_ratio=0.15, seed=args.seed)
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    save_transition_batch(out / "train.npz", train)
    save_transition_batch(out / "val.npz", val)
    save_transition_batch(out / "test.npz", test)
    returns = {}
    for e in np.unique(data.episode_ids):
        mask = data.episode_ids == e
        returns[int(e)] = float(data.rewards[mask].sum())
    manifest = {"task": "lunarlander", "source": args.checkpoint, "seed": args.seed,
                "episodes": args.episodes, "obs_dim": int(spec.obs_dim), "action_dim": int(spec.action_dim),
                "counts": {"train": len(train), "val": len(val), "test": len(test)},
                "mean_episode_return": float(np.mean(list(returns.values()))),
                "episode_returns": {str(k): v for k, v in sorted(returns.items())},
                "files_sha256": {p.name: sha256(p) for p in (out / "train.npz", out / "val.npz", out / "test.npz")}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("counts", "mean_episode_return", "episodes")}, indent=2))


if __name__ == "__main__":
    main()
