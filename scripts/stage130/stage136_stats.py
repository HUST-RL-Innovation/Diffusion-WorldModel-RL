"""Small shared statistics helpers for Stage 13.6 summaries."""
from __future__ import annotations

import numpy as np


def boot_pvalue(boot):
    """Two-sided paired-bootstrap p-value, floor 1/B, cap 1."""
    boot = np.asarray(boot, dtype=float)
    b = len(boot)
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return min(1.0, max(p, 1.0 / b))
