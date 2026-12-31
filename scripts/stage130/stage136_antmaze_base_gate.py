"""Phase 3B base-policy admission check from 64-reset antmaze_eval JSONs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seed-start", type=int, default=135)
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    res = {"seeds": [], "criteria": {"umaze_mean_min": 0.75, "medium_diverse_mean_min": 0.55}}
    means = {}
    for task in ("umaze", "medium_diverse"):
        vals = []
        for seed in range(a.seed_start, a.seed_start + a.n_seeds):
            path = a.root / f"runs/stage136_antmaze/base_eval/eval_{task}_s{seed}.json"
            if not path.exists():
                vals.append(None); continue
            data = json.loads(path.read_text())
            vals.append({"seed": seed, "success_rate": data["success_rate"],
                         "mean_length": data["mean_length"], "n": data["n"]})
            res["seeds"].append({"task": task, **vals[-1]})
        good = [v["success_rate"] for v in vals if v is not None]
        means[task] = sum(good) / len(good) if good else None
        res[task] = {"values": vals, "mean_success": means[task],
                     "n_present": len(good)}
    res["umaze_pass"] = bool(means["umaze"] is not None and means["umaze"] >= 0.75)
    res["medium_pass"] = bool(means["medium_diverse"] is not None and
                              means["medium_diverse"] >= 0.55)
    res["gate_pass"] = bool(res["umaze_pass"] and res["medium_pass"] and
                            res["umaze"]["n_present"] == a.n_seeds and
                            res["medium_diverse"]["n_present"] == a.n_seeds)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("umaze", "medium_diverse", "umaze_pass",
                                          "medium_pass", "gate_pass")}, indent=2))
    raise SystemExit(0 if res["gate_pass"] else 1)


if __name__ == "__main__":
    main()
