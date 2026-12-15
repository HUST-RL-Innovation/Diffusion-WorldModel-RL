"""Locked source-45 test on fresh resets, excluding the source from the primary tests."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from stage114_summarize import SEEDS, DRAWS, write_csv, require
from stage114_summarize_confirm import load, validate

RESETS = range(280000, 280240)
BLOCKS = [(s, r) for s in SEEDS for r in RESETS]
TARGETS = (43, 44)
SOURCE = 45
LABELS = ("iql", "nearest", "local_random", "fqe", "local_fqe", "q43", "q44", "q45")


def get_row(data, block, key):
    if not key.startswith("q"):
        return data[block, key]
    options = [data[block, m] for m in ("local_fqe", "next", "prev")]
    require(sorted(r["critic"] for r in options) == list(SEEDS), f"Missing critic in {block}")
    return next(r for r in options if r["critic"] == int(key[1:]))


def summarize(data, out):
    require(SOURCE not in TARGETS and SEEDS == (*TARGETS, SOURCE), "Invalid test actors")
    total = {}
    results = []
    for key in LABELS:
        entries = [get_row(data, b, key) for b in BLOCKS]
        total[key] = np.array([r["total"] for r in entries]).reshape(len(SEEDS), -1)
        for i, seed in enumerate(SEEDS):
            rows = [r for r in entries if r["seed"] == seed]
            counts = sum(r["count"] for r in rows)
            length = sum(r["length"] for r in rows)
            results.append(dict(deployed=seed, method=key, critic=rows[0]["critic"], n=len(rows),
                                mean_return=total[key][i].mean(), delta_iql=(total[key][i]-total["iql"][i]).mean(),
                                mean_length=length/len(rows), rate=counts/length,
                                mean_l2=sum(r["distance_sum"] for r in rows)/max(1, counts)))
    for i, actor in enumerate(SEEDS):
        require(np.array_equal(total["local_fqe"][i], total[f"q{actor}"][i]), "Matched critic mismatch")
    rng = np.random.default_rng(114280)
    weights = rng.multinomial(len(RESETS), np.full(len(RESETS), 1 / len(RESETS)), size=DRAWS)
    weights = weights.astype(float)/len(RESETS)
    target = total[f"q{SOURCE}"][:len(TARGETS)]
    contrasts = []
    for key in ("iql", "local_fqe", "nearest", "local_random", "fqe", "q43", "q44"):
        control = total[key][:len(TARGETS)]
        diff = target - control
        draws = weights @ diff.mean(axis=0)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        primary = key in ("iql", "local_fqe")
        l_adj, h_adj = np.quantile(draws, [0.0125, 0.9875]) if primary else ("", "")
        contrasts.append(dict(source=SOURCE, actors="43+44", resets=len(RESETS), reference=key,
                              primary=int(primary), source_return=target.mean(), ref_return=control.mean(),
                              delta=diff.mean(), lo95=lo, hi95=hi, lo975=l_adj, hi975=h_adj,
                              delta_s43=diff[0].mean(), delta_s44=diff[1].mean()))
        if primary:
            print(f"q45 vs {key} {diff.mean():+.2f} [ {l_adj:.2f}, {h_adj:.2f} ]")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "transfer_by_seed.csv", results)
    write_csv(out / "transfer_contrasts.csv", contrasts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data, first = load(args.raw, BLOCKS)
    reached = validate(data, first, BLOCKS)
    print(f"Validated {len(data)} episodes, {reached} initial pools")
    summarize(data, args.out)


if __name__ == "__main__":
    main()
