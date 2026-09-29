from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping


class ExperimentLogger:
    """Small JSONL logger that also prints compact metrics to the console."""

    def __init__(self, log_dir: str | Path = "runs", name: str = "experiment") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.log_dir / f"{name}.jsonl"

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        record = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        pretty = " | ".join(f"{k}: {float(v):.4f}" for k, v in metrics.items())
        print(f"step {step:05d} | {pretty}")
