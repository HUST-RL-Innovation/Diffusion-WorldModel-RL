from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import load_transition_batch


def episode_rows(split_name: str, data) -> list[dict[str, float | int | str]]:
    if data.episode_ids is None:
        raise ValueError(f"{split_name} dataset does not contain episode_ids")
    rows: list[dict[str, float | int | str]] = []
    for episode_id in np.unique(data.episode_ids):
        idx = np.flatnonzero(data.episode_ids == episode_id)
        actions = data.actions[idx]
        rows.append(
            {
                "split": split_name,
                "episode_id": int(episode_id),
                "length": int(len(idx)),
                "return": float(np.sum(data.rewards[idx])),
                "mean_abs_action": float(np.mean(np.abs(actions))),
                "max_abs_action": float(np.max(np.abs(actions))),
            }
        )
    return rows


def print_stats(name: str, rows: list[dict[str, float | int | str]]) -> None:
    returns = np.asarray([float(row["return"]) for row in rows], dtype=np.float64)
    lengths = np.asarray([int(row["length"]) for row in rows], dtype=np.int64)
    print(
        f"{name:>5}: episodes={len(rows):3d}, transitions={int(lengths.sum()):6d}, "
        f"return mean={returns.mean():9.3f}, std={returns.std():8.3f}, "
        f"median={np.median(returns):9.3f}, min={returns.min():9.3f}, max={returns.max():9.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(ROOT / "data" / "pendulum"))
    parser.add_argument("--output", default=str(ROOT / "runs" / "pendulum_dataset_returns.csv"))
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    all_rows: list[dict[str, float | int | str]] = []
    for split in ("train", "val", "test"):
        data = load_transition_batch(dataset_dir / f"{split}.npz")
        rows = episode_rows(split, data)
        all_rows.extend(rows)
        print_stats(split, rows)

    print_stats("all", all_rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "episode_id",
                "length",
                "return",
                "mean_abs_action",
                "max_abs_action",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Saved per-episode dataset statistics: {output}")


if __name__ == "__main__":
    main()
