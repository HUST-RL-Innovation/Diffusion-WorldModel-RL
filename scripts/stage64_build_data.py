"""Stage6.4: build the task/data manifests.

Outputs (default `data/stage64/`):
  pendulum/quality_{100,50,25}/{train,val,test}.npz + manifest.json
  mountaincar/{train,val,test}.npz + manifest.json

Pendulum quality variants keep val/test unchanged and subsample *episodes*
from the original training split.  MountainCar is a second task scaffold:
random-policy data is intentionally a low-quality reference dataset; it is for
checking the task/data interface, not for claiming strong offline RL results.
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
from envs.task_registry import TASKS, make_task_env
from utils import load_transition_batch, save_transition_batch, split_by_episode


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def subset_episodes(data, fraction: float, seed: int):
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0,1]")
    if data.episode_ids is None:
        raise ValueError("episode_ids required")
    episodes = np.unique(data.episode_ids)
    rng = np.random.default_rng(seed)
    shuffled = episodes.copy()
    rng.shuffle(shuffled)
    n = max(1, int(round(len(shuffled) * fraction)))
    keep = np.sort(shuffled[:n])
    mask = np.isin(data.episode_ids, keep)
    from envs.wrapper import TransitionBatch

    return TransitionBatch(
        obs=data.obs[mask],
        actions=data.actions[mask],
        rewards=data.rewards[mask],
        next_obs=data.next_obs[mask],
        dones=data.dones[mask],
        episode_ids=data.episode_ids[mask],
        terminals=data.terminals[mask] if data.terminals is not None else None,
        timeouts=data.timeouts[mask] if data.timeouts is not None else None,
    ), keep


def build_pendulum_quality(out_root: Path) -> None:
    src = ROOT / "data/pendulum"
    train = load_transition_batch(src / "train.npz")
    val = load_transition_batch(src / "val.npz")
    test = load_transition_batch(src / "test.npz")
    for fraction in (1.0, 0.5, 0.25):
        name = f"quality_{int(round(fraction * 100)):03d}"
        out = out_root / "pendulum" / name
        if out.exists():
            print(f"[skip] {out.relative_to(ROOT)} exists")
            continue
        subset, episodes = subset_episodes(train, fraction, seed=20261022)
        save_transition_batch(out / "train.npz", subset)
        save_transition_batch(out / "val.npz", val)
        save_transition_batch(out / "test.npz", test)
        manifest = {
            "task": "pendulum",
            "variant": name,
            "source": str(src.relative_to(ROOT)),
            "source_sha256": {p.name: sha256(p) for p in (src / "train.npz", src / "val.npz", src / "test.npz")},
            "fraction": fraction,
            "seed": 20261022,
            "train_episodes": [int(x) for x in episodes],
            "counts": {
                "train": len(subset),
                "val": len(val),
                "test": len(test),
                "train_episodes": int(len(episodes)),
            },
            "note": "val/test unchanged; only train episodes subsampled",
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[created] {out.relative_to(ROOT)} train={len(subset)} episodes={len(episodes)}")


def build_mountaincar(out_root: Path, episodes: int, seed: int) -> None:
    out = out_root / "mountaincar"
    if out.exists():
        print(f"[skip] {out.relative_to(ROOT)} exists")
        return
    env = make_task_env("mountaincar", seed=seed)
    try:
        spec = infer_env_spec(env)
        data = collect_transitions(
            env,
            num_episodes=episodes,
            policy="random",
            seed=seed,
            env_id="MountainCarContinuous-v0",
        )
    finally:
        env.close()
    train, val, test = split_by_episode(data, train_ratio=0.70, val_ratio=0.15, seed=seed)
    save_transition_batch(out / "train.npz", train)
    save_transition_batch(out / "val.npz", val)
    save_transition_batch(out / "test.npz", test)
    manifest = {
        "task": "mountaincar",
        "variant": "random_120ep",
        "env_id": TASKS["mountaincar"].env_id,
        "horizon": TASKS["mountaincar"].horizon,
        "policy": "random",
        "seed": seed,
        "counts": {"train": len(train), "val": len(val), "test": len(test), "episodes": episodes},
        "obs_dim": int(spec.obs_dim),
        "action_dim": int(spec.action_dim),
        "note": "low-quality reference data for interface validation; not for SOTA claims",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[created] {out.relative_to(ROOT)} train={len(train)} val={len(val)} test={len(test)}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("pendulum", "mountaincar", "all"), default="all")
    p.add_argument("--out-root", default="data/stage64")
    p.add_argument("--mountaincar-episodes", type=int, default=120)
    p.add_argument("--seed", type=int, default=20261022)
    args = p.parse_args(argv)
    out_root = ROOT / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    if args.task in ("pendulum", "all"):
        build_pendulum_quality(out_root)
    if args.task in ("mountaincar", "all"):
        build_mountaincar(out_root, args.mountaincar_episodes, args.seed)


if __name__ == "__main__":
    main()
