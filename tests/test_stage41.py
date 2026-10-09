from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.hybrid import HybridSACAgent
from utils.ablation_schedule import coefficient, online_coefficients, apply_online_lr_scale
from scripts.run_stage41 import choose_variants, VARIANTS
from scripts.evaluate_stage41 import aggregate_seed_curves, ci_half_width_from_seeds


def test_ablation_coefficients():
    cfg = dict(offline_fraction_start=.75, offline_fraction_end=.2,
               bc_weight_start=3, bc_weight_end=.1,
               conservative_weight_start=.1, conservative_weight_end=0)
    assert online_coefficients(cfg, 0.) == (.75, 3., .1)
    assert np.allclose(online_coefficients(cfg, 1.), (.2, .1, 0.))
    assert coefficient(3, .1, 1., "constant") == 3.
    assert coefficient(3, .1, .8, "off") == 0.
    for name in choose_variants(["ratio", "bc", "lr"]):
        candidate = deepcopy(cfg)
        candidate.update(VARIANTS[name]["changes"])
        for t in (0., .5, 1.):
            ratio, bc, cql = online_coefficients(candidate, t)
            assert 0 <= ratio <= 1 and bc >= 0 and cql >= 0
    with pytest.raises(ValueError):
        coefficient(1, 2, 1.2, "linear")
    with pytest.raises(ValueError):
        coefficient(1, 2, .5, "unsupported")
    with pytest.raises(ValueError):
        online_coefficients(dict(cfg, offline_fraction_start=1.2), 0.)


def test_online_lr_scale():
    agent = HybridSACAgent(3, 1, [-1.], [1.], hidden_dim=16, device="cpu")
    apply_online_lr_scale(agent, {"actor_lr": .0003, "critic_lr": .0005,
                                  "alpha_lr": .0007}, .2)
    assert agent.actor_optimizer.param_groups[0]["lr"] == pytest.approx(.00006)
    assert agent.q_optimizer.param_groups[0]["lr"] == pytest.approx(.0001)
    assert agent.alpha_optimizer.param_groups[0]["lr"] == pytest.approx(.00014)
    # Never compound scales on already changed optimizer settings.
    apply_online_lr_scale(agent, {"actor_lr": .0003, "critic_lr": .0005,
                                  "alpha_lr": .0007}, .5)
    assert agent.actor_optimizer.param_groups[0]["lr"] == pytest.approx(.00015)
    with pytest.raises(ValueError):
        apply_online_lr_scale(agent, {}, 0.)


def test_seed_aggregate_is_not_episode_ci():
    rows = [
        {"variant":"baseline", "step":2000, "training_seed":42, "mean_return":-100},
        {"variant":"baseline", "step":2000, "training_seed":43, "mean_return":-110},
        {"variant":"bc_off", "step":2000, "training_seed":42, "mean_return":-90},
        {"variant":"bc_off", "step":2000, "training_seed":43, "mean_return":-105},
    ]
    curves, comparisons = aggregate_seed_curves(rows)
    row = next(r for r in comparisons if r["variant"] == "bc_off")
    assert row["n_online_seeds"] == 2
    assert row["mean_paired_delta"] == 7.5
    assert row["paired_ci95_halfwidth"] > 0
    assert ci_half_width_from_seeds([3.]) is None
    assert any(r["variant"] == "baseline" and r["mean_return"] == -105 for r in curves)


def test_resume_offline_checkpoint_and_eval_snapshots(tmp_path, monkeypatch):
    """End-to-end toy smoke test: selected offline checkpoint → online ablation."""
    from envs import collect_transitions, make_env_from_config
    from utils.dataset import save_transition_batch, split_by_episode
    import scripts.train_hybrid as train_hybrid

    torch.set_num_threads(1)
    env_cfg = {"id":"toy", "horizon":6, "process_noise":0.}
    env = make_env_from_config(env_cfg, seed=123)
    data = collect_transitions(env, num_episodes=8, seed=123)
    train, val, _ = split_by_episode(data, seed=123)
    data_dir = tmp_path / "data"
    save_transition_batch(data_dir / "train.npz", train)
    save_transition_batch(data_dir / "val.npz", val)
    cfg = {
        "seed": 123, "env": env_cfg,
        "data": {"offline_train": str(data_dir / "train.npz"),
                 "offline_val": str(data_dir / "val.npz")},
        "model": {"hidden_dim":16},
        "training": {"batch_size":8, "autotune_alpha":True},
        "offline": {"actor_bc_warmup_updates":2, "gradient_updates":3,
                    "bc_weight":1., "conservative_weight":.1,
                    "conservative_samples":2, "log_every":1, "validate_every":1,
                    "stop_mse_ratio":10., "stop_patience":3,
                    "normalized_actor_q":True},
        "online": {"environment_steps":4, "replay_capacity":50,
                   "random_steps_scratch":2, "updates_per_step":1,
                   "offline_fraction_start":.5, "offline_fraction_end":.5,
                   "offline_fraction_schedule":"constant",
                   "bc_weight_start":2., "bc_weight_end":0.,
                   "bc_schedule":"off", "lr_scale":.5,
                   "conservative_weight_start":.1, "conservative_weight_end":0.,
                   "log_every":1, "eval_every":2, "save_eval_checkpoints":True},
        "evaluation": {"episodes":2, "seed":1000},
        "outputs": {"directory":str(tmp_path / "runs"),
                    "checkpoint_directory":str(tmp_path / "ckpts")},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train_hybrid.py", "--config", str(config_path),
                                     "--mode", "offline", "--run-name", "base"])
    train_hybrid.main()
    source = tmp_path / "ckpts" / "base_offline.pt"
    assert source.exists()
    monkeypatch.setattr(sys, "argv", ["train_hybrid.py", "--config", str(config_path),
                                     "--mode", "hybrid", "--run-name", "variant",
                                     "--offline-checkpoint", str(source), "--seed", "124"])
    train_hybrid.main()
    summary = json.loads((tmp_path / "runs" / "variant_summary.json").read_text())
    assert summary["seed"] == 124
    assert summary["offline_pretrain_source"] == str(source)
    assert summary["offline_gradient_updates_this_run"] == 0
    assert summary["online_training_env_steps"] == 4
    assert set(summary["eval_checkpoints"]) == {"0", "2", "4"}
    for path in summary["eval_checkpoints"].values():
        assert Path(path).exists()
    payload = torch.load(tmp_path / "ckpts" / "variant_last.pt", weights_only=False)
    assert payload["config"]["seed"] == 124
    assert payload["actor_optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(.00015)
