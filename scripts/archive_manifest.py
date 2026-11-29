"""Create a small reproducibility manifest for selected hep0 artifacts."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PATTERNS = [
    "checkpoints/stage65_v2/rssm_quality_100_s*.pt",
    "checkpoints/stage67/latent_bc_s*.pt",
    "checkpoints/stage72/latent_diffusion_s*.pt",
    "checkpoints/stage73/td3bc_s*.pt",
    "checkpoints/hybrid/offline_stable_offline.pt",
    "runs/stage72/latent_diffusion_eval/*/s*/summary.json",
    "runs/stage73/td3bc_eval/*/td3bc/s*/summary.json",
    "docs/results/stage71/*.csv",
    "docs/results/stage72/*.csv",
    "docs/results/stage73/*.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    out = ROOT / "ARTIFACTS.json"
    if out.exists():
        raise FileExistsError(out)
    items = []
    for pattern in PATTERNS:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                items.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                              "sha256": sha256(path)})
    out.write_text(json.dumps({"root": str(ROOT), "count": len(items), "files": items}, indent=2), encoding="utf-8")
    print(f"[artifacts] {len(items)} files -> {out}")


if __name__ == "__main__":
    main()
