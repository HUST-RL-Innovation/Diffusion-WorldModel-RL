"""Lightweight contract tests for the Stage6.3 attribution package.

These tests do not train models. They check that the generated configs preserve the
intended factorial and that the aggregation helper is well-defined.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage63_a import SEEDS, VARIANTS, WEIGHTS, build_config
from scripts.stage63_aggregate import mean_ci
from scripts.stage63_c import build_config as build_c_config


def test_a_variant_weights_are_exact() -> None:
    expected = {
        "full_retrain": (1.0, 0.5, 0.25, 0.10),
        "bc_only": (1.0, 0.0, 0.0, 0.0),
        "anchor_only": (1.0, 0.5, 0.0, 0.0),
        "no_anchor": (1.0, 0.0, 0.25, 0.10),
        "no_q": (1.0, 0.5, 0.0, 0.10),
        "no_imagine": (1.0, 0.5, 0.25, 0.0),
    }
    assert expected == WEIGHTS
    for variant in VARIANTS:
        cfg = build_config(variant, 43)
        t = cfg["diffusion"]["training"]
        assert (t["bc_weight"], t["anchor_weight"], t["q_weight"], t["imagined_weight"]) == expected[variant]
        assert int(t["steps"]) == 4000
        assert cfg["planner"]["trust_radius"] == 1.0


def test_a_output_paths_are_unique() -> None:
    paths = {build_config(v, s)["diffusion"]["checkpoint"] for v in VARIANTS for s in SEEDS}
    assert len(paths) == len(VARIANTS) * len(SEEDS)
    assert all(Path(p).as_posix().startswith("checkpoints/stage63/a/") for p in paths)


def test_c_is_a_normal_lr_positive_control() -> None:
    cfg = build_c_config(43)
    c = cfg["stage61"]
    assert c["sac_normalized_q"] is True
    assert c["sac_actor_lr"] == 1e-4
    assert c["sac_critic_lr"] == 2e-4
    assert c["sac_reference_weight"] == 0.1
    assert c["sac_bc_weight"] == 0.1
    assert c["online_steps"] == 2000
    assert cfg["evaluation"]["seed"] == 110000


def test_mean_ci() -> None:
    mean, lo, hi = mean_ci([1.0, 2.0, 3.0])
    assert abs(mean - 2.0) < 1e-12
    assert lo < mean < hi
