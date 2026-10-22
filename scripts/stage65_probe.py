"""Linear probes for exported Stage6.5 latents.

A representation is useful for downstream control only if physical state and
actions are linearly recoverable to a reasonable degree.  This is a diagnostic,
not a policy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean(axis=0)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float):
    xm = x.mean(axis=0)
    xs = x.std(axis=0).clip(min=1e-6)
    ym = y.mean(axis=0)
    ys = y.std(axis=0).clip(min=1e-6)
    xz = (x - xm) / xs
    yz = (y - ym) / ys
    a = xz.T @ xz + lam * np.eye(x.shape[1])
    b = xz.T @ yz
    return np.linalg.solve(a, b), xm, xs, ym, ys


def apply_ridge(x, w, xm, xs, ym, ys):
    return ((x - xm) / xs) @ w * ys + ym


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-latents", required=True)
    p.add_argument("--test-latents", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ridge", type=float, default=1e-3)
    args = p.parse_args(argv)
    train = np.load(ROOT / args.train_latents)
    test = np.load(ROOT / args.test_latents)
    ztr, zte = train["latent"], test["latent"]
    results = {}
    for target in ("obs", "actions", "rewards"):
        ytr = train[target].reshape(len(train[target]), -1)
        yte = test[target].reshape(len(test[target]), -1)
        w, xm, xs, ym, ys = fit_ridge(ztr, ytr, args.ridge)
        pred = apply_ridge(zte, w, xm, xs, ym, ys)
        results[target] = {"r2": float(r2(yte, pred))}
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
