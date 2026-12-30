"""Convert D4RL AntMaze v2 HDF5 to project npz splits (true trajectory split).

Stage 13.5 correction: D4RL v2 AntMaze trajectories are bounded by `timeouts`.
`terminals` (with reward=1) mark repeated goal-reaching events inside a
continuing trajectory; they are kept as the per-transition done/terminal flag
but are NOT used to cut trajectories.  Splits are 90/10 over true trajectories,
so train and validation trajectories never overlap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--split-seed", type=int, default=134)
    a = p.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(a.input, "r") as h:
        obs = h["observations"][:].astype(np.float32)
        act = h["actions"][:].astype(np.float32)
        rew = h["rewards"][:].astype(np.float32)
        term = h["terminals"][:].astype(np.float32)
        tout = h["timeouts"][:].astype(np.float32)
    # True trajectory boundaries: timeouts (+ final partial trajectory if any).
    ends = np.flatnonzero(tout > 0.5) + 1
    if ends.size == 0 or ends[-1] < len(obs):
        ends = np.r_[ends, len(obs)].astype(np.int64)
    lengths = ends - np.r_[0, ends[:-1]]
    traj_ids = np.repeat(np.arange(len(ends)), lengths)
    starts = np.r_[0, ends[:-1]]
    ep_returns = np.array([float(rew[s:e].sum()) for s, e in zip(starts, ends)])
    ep_success = np.array([bool(term[s:e].sum() > 0.5) for s, e in zip(starts, ends)])
    ep_success_events = np.array([int(term[s:e].sum()) for s, e in zip(starts, ends)])
    rng = np.random.default_rng(a.split_seed)
    perm = rng.permutation(len(ends))
    n_val = max(1, int(round(len(ends) * a.val_fraction)))
    train_eps, val_eps = np.sort(perm[:-n_val]), np.sort(perm[-n_val:])
    # next_obs within trajectory; at a true trajectory end use current obs.
    next_obs = np.empty_like(obs)
    next_obs[:-1] = obs[1:]
    next_obs[-1] = obs[-1]
    next_obs[ends - 1] = obs[ends - 1]
    manifest = {
        "input": str(a.input),
        "transitions": int(len(obs)),
        "trajectories": int(len(ends)),
        "train_trajectories": int(len(train_eps)),
        "val_trajectories": int(len(val_eps)),
        "obs_dim": int(obs.shape[1]),
        "action_dim": int(act.shape[1]),
        "success_trajectories": int(ep_success.sum()),
        "success_trajectory_rate": float(ep_success.mean()),
        "success_events": int(term.sum()),
        "mean_trajectory_return": float(ep_returns.mean()),
        "mean_success_trajectory_return": float(ep_returns[ep_success].mean()) if ep_success.any() else None,
        "train_mean_return": float(ep_returns[train_eps].mean()),
        "val_mean_return": float(ep_returns[val_eps].mean()),
        "split_unit": "true_timeout_trajectories",
        "terminal_semantics": "D4RL v2 success events retained as done=1, not trajectory boundaries",
        "splits": {},
    }
    for name, eps in (("train", train_eps), ("val", val_eps)):
        mask = np.isin(traj_ids, eps)
        path = a.out_dir / f"{name}.npz"
        np.savez_compressed(
            path, obs=obs[mask], actions=act[mask], rewards=rew[mask],
            next_obs=next_obs[mask], dones=term[mask], terminals=term[mask],
            timeouts=tout[mask], episode_ids=traj_ids[mask].astype(np.int64),
        )
        manifest["splits"][name] = {
            "transitions": int(mask.sum()),
            "trajectories": int(len(eps)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
