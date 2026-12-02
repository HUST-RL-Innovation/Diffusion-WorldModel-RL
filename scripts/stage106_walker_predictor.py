"""Held-out predictor: can state features predict K=32 harm in Walker2d?"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def auc_score(y, score):
    y = np.asarray(y); score = np.asarray(score)
    pos = score[y == 1]; neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U / (n_pos*n_neg)
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :]))
                 / (len(pos) * len(neg)))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/stage106/walker_predictor.csv")
    args = p.parse_args(argv)
    rows = []
    for path in sorted(glob.glob(str(ROOT / "runs/stage105/walker_audit_s*.csv"))):
        seed = int(Path(path).stem.split("_s")[-1])
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["seed"] = seed
                rows.append(r)
    feats = ["score_std", "score_margin", "score_unc", "qgap", "action_std"]
    X = np.asarray([[float(r[f]) for f in feats] for r in rows])
    harm = np.asarray([float(r["pred32_vs_baseline"]) - float(r["pred4_vs_baseline"]) for r in rows])
    y = (harm < 0).astype(int)
    seeds = np.asarray([r["seed"] for r in rows])
    out = []
    for test_seed in (43, 44, 45):
        tr = seeds != test_seed; te = seeds == test_seed
        mu = X[tr].mean(axis=0); sd = X[tr].std(axis=0) + 1e-8
        Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
        A = np.column_stack([np.ones(len(Xtr)), Xtr])
        w = np.linalg.lstsq(A, harm[tr], rcond=None)[0]
        pred_harm = np.column_stack([np.ones(len(Xte)), Xte]) @ w
        auc = auc_score(y[te], -pred_harm)  # lower predicted harm -> more likely harm
        choose_k4 = pred_harm < 0
        idxs = np.where(te)[0]
        gains = np.asarray([float(rows[i]["pred4_vs_baseline"]) if choose_k4[j] else float(rows[i]["pred32_vs_baseline"])
                            for j, i in enumerate(idxs)])
        out.append({"test_seed": test_seed, "n": int(te.sum()), "auc": round(auc, 3),
                    "harm_base_rate": round(float(y[te].mean()), 3),
                    "accuracy": round(float((choose_k4 == y[te]).mean()), 3),
                    "policy_mean_vs_baseline": round(float(gains.mean()), 3),
                    "always_k4": round(float(np.mean([float(rows[i]["pred4_vs_baseline"]) for i in idxs])), 3),
                    "always_k32": round(float(np.mean([float(rows[i]["pred32_vs_baseline"]) for i in idxs])), 3),
                    "oracle_gain": round(float(np.mean([float(rows[i]["oracle_vs_baseline"]) for i in idxs])), 3)})
    path = ROOT / args.out; path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for r in out: print(r)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
