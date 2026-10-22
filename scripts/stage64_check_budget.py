"""Check that existing Stage6.1/6.3 online runs respect the Stage6.4 budget.

The budget file is the protocol-level source of truth.  This script reports,
rather than silently fixing, mismatches.  It is intentionally conservative:
the goal is to make "2000 new environment steps" auditable across stages.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def find_summaries() -> list[Path]:
    paths = []
    paths += sorted((ROOT / "runs/stage61").glob("*/s*/summary.json"))
    paths += sorted((ROOT / "runs/stage63/c_qnorm").glob("s*/summary.json"))
    return paths


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budget", default="configs/stage64_budget.yaml")
    p.add_argument("--out", default="runs/stage64/analysis/budget_check.csv")
    args = p.parse_args(argv)
    budget = yaml.safe_load((ROOT / args.budget).read_text(encoding="utf-8"))
    rows = []
    for path in find_summaries():
        data = json.loads(path.read_text(encoding="utf-8"))
        used = data.get("new_environment_interactions")
        rows.append(
            {
                "run": str(path.parent.relative_to(ROOT)),
                "variant": data.get("variant", ""),
                "seed": data.get("seed", ""),
                "new_environment_interactions": used,
                "budget_online_steps": budget["online_steps"],
                "within_online_budget": (used is not None and int(used) <= int(budget["online_steps"])),
                "num_updates": data.get("num_updates", ""),
                "offline_warmstart_updates": data.get("offline_warmstart_updates", ""),
            }
        )
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["run"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[stage64] wrote {out.relative_to(ROOT)} ({len(rows)} runs)")
    bad = [r for r in rows if not r["within_online_budget"]]
    if bad:
        print(f"[stage64] WARNING: {len(bad)} runs exceed the online budget", file=sys.stderr)
        for row in bad:
            print("  ", row, file=sys.stderr)
    else:
        print("[stage64] all audited runs are within the online budget")


if __name__ == "__main__":
    main()
