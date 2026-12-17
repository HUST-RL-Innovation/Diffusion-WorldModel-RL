"""Prepare a Minari MuJoCo dataset in the project's transition .npz format.

Usage:
  python scripts/stage130/prepare_minari_dataset.py \
    --dataset mujoco/halfcheetah/medium-v0 \
    --out-dir data/stage130/halfcheetah_medium --download
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import minari
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="mujoco/halfcheetah/medium-v0")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--download", action="store_true", help="allow Minari download if absent")
    args = p.parse_args(argv)
    if not 0.0 < args.val_fraction < 0.5:
        p.error("--val-fraction must be in (0, 0.5)")
    ds = minari.load_dataset(args.dataset, download=args.download)
    n = ds.total_episodes
    val_n = max(1, int(round(n * args.val_fraction)))
    split = n - val_n
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": args.dataset, "total_episodes": int(n),
                "train_episodes": int(split), "val_episodes": int(val_n),
                "val_fraction": args.val_fraction, "files": {}}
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
        path = out / f"{split_name}.npz"
        np.savez_compressed(
            path,
            obs=np.concatenate(obs), actions=np.concatenate(actions),
            rewards=np.concatenate(rewards), next_obs=np.concatenate(next_obs),
            terminals=np.concatenate(terminals), dones=np.concatenate(terminals),
            episode_ids=np.concatenate(episode_ids))
        manifest["files"][path.name] = {
            "transitions": int(sum(len(x) for x in obs)),
            "sha256": sha256(path),
        }
        print(split_name, sum(len(x) for x in obs), "transitions", path)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("dataset id", ds.spec.dataset_id, "episodes", n, "manifest", out / "manifest.json")


if __name__ == "__main__":
    main()
