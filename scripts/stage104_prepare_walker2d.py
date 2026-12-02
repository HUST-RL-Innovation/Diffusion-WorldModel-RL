"""Prepare a Minari Walker2d dataset in the project's transition .npz format."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import minari
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="mujoco/walker2d/medium-v0")
    p.add_argument("--out-dir", default="data/stage104/walker2d")
    p.add_argument("--val-fraction", type=float, default=0.1)
    args = p.parse_args(argv)
    ds = minari.load_dataset(args.dataset, download=False)
    n = ds.total_episodes
    val_n = max(1, int(round(n * args.val_fraction)))
    split = n - val_n
    for split_name, idxs in (("train", range(0, split)), ("val", range(split, n))):
        obs, actions, rewards, next_obs, terminals, episode_ids = [], [], [], [], [], []
        for eid in idxs:
            ep = ds[eid]
            length = len(ep.actions)
            o = np.asarray(ep.observations, dtype=np.float32)
            a = np.asarray(ep.actions, dtype=np.float32)
            r = np.asarray(ep.rewards, dtype=np.float32)
            term = np.asarray(ep.terminations, dtype=np.float32)
            obs.append(o[:length]); actions.append(a); rewards.append(r)
            next_obs.append(o[1:length + 1]); terminals.append(term)
            episode_ids.append(np.full(length, eid, dtype=np.int64))
        out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{split_name}.npz",
                            obs=np.concatenate(obs), actions=np.concatenate(actions),
                            rewards=np.concatenate(rewards), next_obs=np.concatenate(next_obs),
                            terminals=np.concatenate(terminals), dones=np.concatenate(terminals), episode_ids=np.concatenate(episode_ids))
        print(split_name, sum(len(x) for x in obs), "transitions")
    print("dataset id", ds.spec.dataset_id, "episodes", n)


if __name__ == "__main__":
    main()

