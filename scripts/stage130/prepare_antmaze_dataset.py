"""Convert D4RL AntMaze v2 HDF5 to project npz splits (episode-level 90/10)."""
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
    ends = np.flatnonzero((term > 0.5) | (tout > 0.5)) + 1
    if ends[-1] < len(obs):
        ends = np.r_[ends, len(obs)]
    end_ids = np.repeat(np.arange(len(ends)), ends - np.r_[0, ends[:-1]])
    starts = np.r_[0, ends[:-1]]
    ep_returns = np.array([rew[s:e].sum() for s, e in zip(starts, ends)])
    rng = np.random.default_rng(a.split_seed)
    perm = rng.permutation(len(ends))
    n_val = max(1, int(round(len(ends) * a.val_fraction)))
    train_eps, val_eps = np.sort(perm[:-n_val]), np.sort(perm[-n_val:])
    manifest = {"input": str(a.input), "transitions": int(len(obs)), "episodes": int(len(ends)),
                "train_episodes": int(len(train_eps)), "val_episodes": int(len(val_eps)),
                "obs_dim": int(obs.shape[1]), "action_dim": int(act.shape[1]),
                "successes": int(term.sum()), "success_rate_dataset": float(term.sum() / len(ends)),
                "train_mean_return": float(ep_returns[train_eps].mean()),
                "val_mean_return": float(ep_returns[val_eps].mean()), "splits": {}}
    # next_obs within episode; for last transition use current obs; bootstrap is terminals.
    next_obs = np.empty_like(obs)
    next_obs[:-1] = obs[1:]
    next_obs[-1] = obs[-1]
    end_positions = ends - 1
    next_obs[end_positions] = obs[end_positions]
    for name, eps in (("train", train_eps), ("val", val_eps)):
        mask = np.isin(end_ids, eps)
        path = a.out_dir / f"{name}.npz"
        np.savez_compressed(path, obs=obs[mask], actions=act[mask], rewards=rew[mask],
                            next_obs=next_obs[mask], dones=term[mask],
                            episode_ids=end_ids[mask].astype(np.int64),
                            terminals=term[mask], timeouts=tout[mask])
        manifest["splits"][name] = {"transitions": int(mask.sum()),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
