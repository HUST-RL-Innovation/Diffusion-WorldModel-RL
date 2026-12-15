"""Offline archive checks, including negative controls, for three Stage 11.4 cohorts.

Pass the common extraction directory of the three tar archives.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
from pathlib import Path
from stage114_summarize import load_runs, require, validate
import stage114_summarize_confirm as confirm
import stage114_summarize_transfer as transfer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reject_edit(validate_fn, data, pools, key, column, altered):
    original = data[key][column]
    data[key][column] = altered
    try:
        validate_fn(data, pools)
    except ValueError as error:
        print(f"Rejected {column} edit: {error}")
    else:
        raise RuntimeError(f"Invalid {column} was accepted")
    finally:
        data[key][column] = original


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repo", type=Path, help="Verify the upstream model and actor source files")
    parser.add_argument("--weights", type=Path, help="Directory containing the 15 frozen .pt files by name")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = [line.split() for line in (root / "inputs.sha256").read_text().splitlines()]
    sources = [(h, Path(p).name) for h, p in manifest if p.endswith(".py")]
    weights = [(h, Path(p).name) for h, p in manifest if p.endswith(".pt")]
    require(len(set(p for _, p in weights)) == 15 and len(sources) == 3, "Unexpected model manifest")
    for h, p in sources:
        require(digest(root / p) == h, f"Input source mismatch {p}")
    if args.repo:
        upstream = [line.split() for line in (root / "upstream.sha256").read_text().splitlines()]
        require(len(upstream) == 2, "Incomplete upstream source manifest")
        for h, p in upstream:
            path = (args.repo / p.removeprefix("../../")).resolve()
            require(args.repo.resolve() in path.parents and digest(path) == h, f"Upstream mismatch {p}")
        for h, p in sources:
            require(digest(args.repo / "scripts" / p) == h, f"Repository mismatch {p}")
        print("Verified 5 source dependencies")
    else:
        print("Upstream repository sources not checked (optional --repo)")
    if args.weights:
        for h, p in weights:
            require(digest(args.weights / p) == h, f"Checkpoint mismatch {p}")
        print("Verified 15 frozen checkpoints by SHA-256")
    else:
        print("Model weights not checked (optional --weights)")
    for name in ["code", "raw", "confirm_code", "confirm_raw", "transfer_code", "transfer_raw"]:
        entries = (root / (name + ".sha256")).read_text(encoding="utf-8").splitlines()
        require(len(entries) > 0, "No archive hashes")
        for line in entries:
            checksum, rel = line.split()
            path = (root / rel).resolve()
            require(root in path.parents and digest(path) == checksum, f"Invalid hash for {path}")
        print(f"{name} checked {len(entries)} hashes")
    for name, n in [("jobs.tsv", 38), ("confirm_jobs.tsv", 37), ("transfer_jobs.tsv", 36)]:
        jobs = [line.split("|") for line in (root / name).read_text(encoding="utf-8").splitlines()]
        require(len(jobs) == len({row[0] for row in jobs}) == n and
                all(row[1:3] == ["COMPLETED", "0:0"] for row in jobs), f"Failed task in {name}")
    for extension, lines in [("csv", 26), ("jsonl", 1)]:
        filename = "sparse_s43_r260000." + extension
        part = (root / "raw" / filename).read_bytes().splitlines(keepends=True)[:lines]
        require(b"".join(part) == (root / "replay" / filename).read_bytes(), "Replay failed")
    original = {r["method"]: r for r in read(root / "replay/sparse_s43_r260000.csv")
                if int(r["period"]) in (-1, 5)}
    new = {r["method"]: r for r in read(root / "confirm_smoke/confirm_s43_r260000.csv")}
    common = set(original).intersection(new)
    require(len(common) == 5 and all(original[k] == {a: b for a, b in new[k].items() if a != "critic"}
                                     for k in common), "Cohort runner mismatch")
    data, pools = load_runs(root / "raw")
    validate(data, pools)
    key = ((43, 260000), ("fqe", 80))
    for col, value in [("first_index", -1), ("count", 0), ("prefix_hash", "bad"), ("window_hash", "bad")]:
        reject_edit(validate, data, pools, key, col, value)
    data, pools = confirm.load(root / "confirm")
    confirm.validate(data, pools)
    for col, value in [("first_index", -1), ("count", 0), ("critic", 43), ("period", 80)]:
        reject_edit(confirm.validate, data, pools, ((43, 270000), "next"), col, value)
    data, pools = confirm.load(root / "transfer", transfer.BLOCKS)
    confirm.validate(data, pools, transfer.BLOCKS)
    for block in transfer.BLOCKS:
        row = transfer.get_row(data, block, "q45")
        require(row["critic"] == 45 and row["period"] == 5, f"Source mismatch {block}")
    print("Three cohorts, replay, overlaps and 8 negative checks passed")


if __name__ == "__main__":
    main()
