"""Parallel range downloader for D4RL HDF5 datasets (rail server is slow per connection)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import time
import urllib.request
from pathlib import Path

BASE = "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/"


def fetch(url, start, end, dest, tries=5):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=240) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short chunk {len(data)} != {end-start+1}")
            with open(dest, "wb") as f:
                f.write(data)
            return len(data)
        except Exception as e:
            print(f"retry {attempt+1}/{tries} {dest}: {e}", flush=True)
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"failed {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--chunk-mb", type=int, default=4)
    p.add_argument("--base-url", default=BASE)
    args = p.parse_args()
    url = args.base_url + args.dataset
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers["Content-Length"])
    print(f"{url} size={size} workers={args.workers} chunk={args.chunk_mb}MB", flush=True)
    chunk = args.chunk_mb * 1024 * 1024
    parts = [(i, min(i + chunk - 1, size - 1)) for i in range(0, size, chunk)]
    tmp = args.out.with_suffix(args.out.suffix + ".parts")
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch, url, a, b, tmp / f"{i:04d}.part") for i, (a, b) in enumerate(parts)]
        for i, f in enumerate(cf.as_completed(futs)):
            f.result()
            if (i + 1) % 4 == 0 or i + 1 == len(parts):
                print(f"done {i+1}/{len(parts)} elapsed={time.time()-t0:.1f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as out:
        for i in range(len(parts)):
            out.write((tmp / f"{i:04d}.part").read_bytes())
    assert args.out.stat().st_size == size
    print(f"saved {args.out} size={size} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
