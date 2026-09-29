from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def load_torch_checkpoint(path: str | Path, map_location: Any = "cpu") -> Any:
    """Load a trusted local project checkpoint with explicit PyTorch semantics."""

    return torch.load(Path(path), map_location=map_location, weights_only=False)
