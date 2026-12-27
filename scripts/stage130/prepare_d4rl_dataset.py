"""Convert a D4RL MuJoCo HDF5 dataset to the project's transition .npz format."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--boundary", choices=("timeout", "both"), default="timeout",
                   help="episode boundary: timeouts only (legacy) or terminals|timeouts (fixed)")
    p.add_argument("--shuffle-split", action="store_true", help="shuffle episodes before train/val split")
    p.add_argument("--split-seed", type=int, default=130)
    args = p.parse_args()
    with h5py.File(args.input, "r") as f:
        obs = np.asarray(f["observations"], dtype=np.float32)
        actions = np.asarray(f["actions"], dtype=np.float32)
        rewards = np.asarray(f["rewards"], dtype=np.float32).reshape(-1)
        next_obs = np.asarray(f["next_observations"], dtype=np.float32) if "next_observations" in f else np.concatenate([obs[1:], obs[-1:]], axis=0)
        terminals = np.asarray(f["terminals"], dtype=np.float32).reshape(-1)
        timeouts = np.asarray(f["timeouts"], dtype=np.float32).reshape(-1) if "timeouts" in f else np.zeros_like(terminals)
    n = len(obs)
    assert obs.shape[0] == actions.shape[0] == rewards.shape[0] == next_obs.shape[0]
    # Episode boundaries are the timeout markers (D4RL MuJoCo episodes are fixed horizon);
    # terminals remain the provided termination flag for bootstrapping.
    boundary_mask = (timeouts > 0.5) if args.boundary == "timeout" else ((terminals > 0.5) | (timeouts > 0.5))
    ends = np.flatnonzero(boundary_mask) + 1
    if len(ends) == 0 or ends[-1] != n:
        if ends[-1] != n if len(ends) else True:
            ends = np.unique(np.concatenate([ends, [n]]))
    starts = np.concatenate([[0], ends[:-1]])
    episode_ids = np.empty(n, dtype=np.int64)
    for eid, (a, b) in enumerate(zip(starts, ends)):
        episode_ids[a:b] = eid
    n_ep = int(episode_ids.max()) + 1
    val_n = max(1, int(round(n_ep * args.val_fraction)))
    split = n_ep - val_n
    if args.shuffle_split:
        rng = np.random.default_rng(args.split_seed)
        perm = rng.permutation(n_ep)
        train_eps = np.sort(perm[:-val_n]); val_eps = np.sort(perm[-val_n:])
    else:
        train_eps = np.arange(split); val_eps = np.arange(split, n_ep)
    out = args.out_dir; out.mkdir(parents=True, exist_ok=True)
    manifest = {"input": str(args.input), "total_transitions": int(n), "episodes": n_ep,
                "train_episodes": split, "val_episodes": val_n, "val_fraction": args.val_fraction,
                "obs_dim": int(obs.shape[1]), "action_dim": int(actions.shape[1]), "files": {}}
    for name, keep_ep in (("train", train_eps), ("val", val_eps)):
        mask = np.isin(episode_ids, keep_ep)
        # episode-return diagnostic (sum reward per episode in this split)
        eids = episode_ids[mask]
        ep_returns = np.array([float(rewards[mask][eids == e].sum()) for e in np.unique(eids)])
        manifest.setdefault("split_stats", {})[name] = {
            "episode_mean_return": float(ep_returns.mean()),
            "episode_p90_return": float(np.quantile(ep_returns, 0.9)),
            "episodes": int(len(ep_returns)),
        }
        path = out / f"{name}.npz"
        np.savez_compressed(
            path,
            obs=obs[mask], actions=actions[mask], rewards=rewards[mask],
            next_obs=next_obs[mask], terminals=terminals[mask],
            dones=np.maximum(terminals[mask], timeouts[mask]),
            episode_ids=episode_ids[mask])
        manifest["files"][name] = {"transitions": int(mask.sum()), "sha256": sha256(path)}
        print(name, int(mask.sum()), "transitions", path)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
