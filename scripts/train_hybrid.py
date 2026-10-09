"""Fixed-data offline pretraining + budgeted online fine-tuning.

Modes:
  hybrid:      offline BC warmup + regularized SAC → mixed replay online fine-tuning
  offline:     offline-only policy with zero training environment interactions
  online_only: from-scratch SAC under the SAME online interaction budget

Examples:
  python scripts/train_hybrid.py --mode hybrid --config configs/hybrid_pendulum.yaml
  python scripts/train_hybrid.py --mode online_only --config configs/hybrid_pendulum.yaml
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import infer_env_spec, make_env_from_config, random_policy, reset_env, step_env_full
from models.hybrid import HybridSACAgent
from utils import load_config, load_transition_batch
from utils.hybrid_replay import MixedReplay, ReplayBank
from utils.ablation_schedule import online_coefficients, apply_online_lr_scale
from utils.checkpoint import load_torch_checkpoint
from utils.stage42_diagnostics import (frozen_actor_copy, anchor_coefficient,
                                      parse_steps, diagnostic_snapshot)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def linear(start: float, end: float, fraction: float) -> float:
    x = float(np.clip(fraction, 0.0, 1.0))
    return float(start + (end - start) * x)


def evaluate(agent: HybridSACAgent, env_config: dict, episodes: int,
             seed: int) -> tuple[np.ndarray, int]:
    """Returns per-episode returns and real env steps spent on evaluation."""
    if episodes < 1:
        raise ValueError("evaluation.episodes must be >= 1")
    env = make_env_from_config(env_config, seed=seed)
    returns = []
    steps_used = 0
    try:
        for ep in range(episodes):
            obs = reset_env(env, seed=seed + ep)
            episode_return = 0.0
            for _ in range(100000):  # emergency safety limit, normal time limit comes from env
                action = agent.act(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = step_env_full(env, action)
                episode_return += reward
                steps_used += 1
                if terminated or truncated:
                    break
            else:
                raise RuntimeError("Evaluation environment never terminated/truncated")
            returns.append(episode_return)
    finally:
        if hasattr(env, "close"):
            env.close()
    return np.asarray(returns, dtype=np.float64), steps_used


class CSVLogger:
    def __init__(self, path: Path, fields: list[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        self.fields = fields
        self.writer.writeheader()

    def log(self, **values):
        self.writer.writerow({k: values.get(k, "") for k in self.fields})
        self.file.flush()

    def close(self):
        self.file.close()


def save_checkpoint(agent: HybridSACAgent, path: Path, *, config: dict,
                    mode: str, phase: str, offline_updates: int,
                    online_steps: int, evaluation_steps: int,
                    validation_mean: float | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **agent.full_checkpoint(),
        "config": config,
        "obs_dim": agent.obs_dim,
        "action_dim": agent.action_dim,
        "hidden_dim": agent.hidden_dim,
        "action_low": agent.actor.action_low.detach().cpu().numpy(),
        "action_high": agent.actor.action_high.detach().cpu().numpy(),
        "step": int(online_steps),
        "phase": phase,
        "mode": mode,
        "offline_updates": int(offline_updates),
        "online_training_env_steps": int(online_steps),
        "evaluation_env_steps": int(evaluation_steps),
        "eval_return": validation_mean,
    }
    torch.save(payload, path)


@torch.no_grad()
def heldout_behavior_mse(agent: HybridSACAgent, val_data, device: torch.device) -> float:
    """Supervised diagnostic only; never updates agent parameters or Q targets."""
    losses = []
    n = len(val_data)
    for start in range(0, n, 1024):
        obs = torch.as_tensor(val_data.obs[start:start+1024], device=device)
        actions = torch.as_tensor(val_data.actions[start:start+1024], device=device)
        pred, _ = agent.actor.sample(obs, deterministic=True, with_logprob=False)
        squared = ((pred - actions) ** 2).mean(dim=-1)
        losses.append(squared.cpu().numpy())
    return float(np.concatenate(losses).mean())


def restore_full_checkpoint(agent: HybridSACAgent, snapshot: dict) -> None:
    """Restore a selected offline checkpoint INCLUDING optimizer state.

    Hybrid online fine-tuning must not inherit optimizer momentum from an
    unselected (possibly diverged) offline trajectory.
    """
    agent.load_checkpoint_state(snapshot)
    agent.actor_optimizer.load_state_dict(snapshot["actor_optimizer_state_dict"])
    agent.q_optimizer.load_state_dict(snapshot["q_optimizer_state_dict"])
    if agent.alpha_optimizer is not None and snapshot["alpha_optimizer_state_dict"] is not None:
        agent.alpha_optimizer.load_state_dict(snapshot["alpha_optimizer_state_dict"])


def validate_dataset(data, spec, low, high):
    n = len(data)
    if n < 1 or data.obs.shape != (n, spec.obs_dim) or data.next_obs.shape != (n, spec.obs_dim):
        raise ValueError("Offline observations incompatible with selected environment")
    if data.actions.shape != (n, spec.action_dim):
        raise ValueError("Offline actions incompatible with selected environment")
    if data.terminals is None or data.timeouts is None:
        raise ValueError("Dataset needs terminals AND timeouts. Recollect data with Stage3 collector.")
    if np.any(~np.isfinite(data.obs)) or np.any(~np.isfinite(data.actions)) or np.any(~np.isfinite(data.rewards)):
        raise ValueError("Offline dataset contains NaN/Inf")
    if not np.all((data.actions >= low - 1e-4) & (data.actions <= high + 1e-4)):
        raise ValueError("Offline actions outside environment bounds")
    if not np.all((data.terminals == 0) | (data.terminals == 1)):
        raise ValueError("Expected binary terminals")
    if np.any((data.terminals > 0) & (data.timeouts > 0)):
        raise ValueError("terminals and timeouts overlap")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/hybrid_pendulum.yaml"))
    parser.add_argument("--mode", choices=["hybrid", "offline", "online_only"], default="hybrid")
    parser.add_argument("--offline-updates", type=int, default=None)
    parser.add_argument("--online-steps", type=int, default=None)
    parser.add_argument("--warmup-updates", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="Override the training seed (not the fixed evaluation reset seeds).")
    parser.add_argument("--offline-checkpoint", default=None,
                        help="Hybrid only: initialize from a selected Stage4 offline checkpoint, "
                             "including critic, target critics, alpha and optimizer states.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    mode = args.mode
    if args.offline_checkpoint and mode != "hybrid":
        parser.error("--offline-checkpoint is only valid with --mode hybrid")
    name = args.run_name or mode
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("run-name must be a simple filename")
    seed = int(config.get("seed", 0))
    seed_everything(seed)
    device = torch.device(args.device)
    train = config["training"]
    diagnostic_cfg = config.get("stage42", {})
    diagnostic_enabled = bool(diagnostic_cfg.get("enabled", False))
    if diagnostic_enabled:
        # Tiny MLP + sequential environment: massive BLAS threading overhead
        # can dominate CPU time. Optional setting applies only to Stage4.2.
        threads = int(diagnostic_cfg.get("torch_threads", 1))
        if threads < 1:
            raise ValueError("stage42.torch_threads must be >= 1")
        torch.set_num_threads(threads)
    diagnostic_steps = parse_steps(diagnostic_cfg.get("diagnostic_steps", [])) if diagnostic_enabled else set()
    early_eval_steps = parse_steps(diagnostic_cfg.get("evaluation_steps", [])) if diagnostic_enabled else set()
    freeze_steps = int(diagnostic_cfg.get("critic_only_steps", 0)) if diagnostic_enabled else 0
    if freeze_steps < 0:
        raise ValueError("critic_only_steps must be >= 0")
    offline_cfg = config["offline"]
    online_cfg = config["online"]
    eval_cfg = config["evaluation"]
    out_cfg = config["outputs"]
    output_dir = ROOT / out_cfg["directory"]
    ckpt_dir = ROOT / out_cfg["checkpoint_directory"]
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    offline_updates_total = (int(args.offline_updates) if args.offline_updates is not None
                             else int(offline_cfg["gradient_updates"]))
    warmup_total = (int(args.warmup_updates) if args.warmup_updates is not None
                    else int(offline_cfg["actor_bc_warmup_updates"]))
    online_steps_total = (int(args.online_steps) if args.online_steps is not None
                          else int(online_cfg["environment_steps"]))
    if offline_updates_total < 0 or warmup_total < 0 or online_steps_total < 0:
        raise ValueError("Step counts must not be negative")
    if mode != "online_only" and offline_updates_total == 0 and warmup_total == 0:
        raise ValueError("An offline mode needs some pretraining updates")
    if mode == "online_only" and online_steps_total == 0:
        raise ValueError("online_only requires online_steps > 0")
    if mode == "hybrid" and online_steps_total == 0:
        raise ValueError("hybrid requires online_steps > 0; use --mode offline otherwise")

    env_cfg = config["env"]
    env = make_env_from_config(env_cfg, seed=seed)
    spec = infer_env_spec(env)
    agent = HybridSACAgent(
        obs_dim=spec.obs_dim, action_dim=spec.action_dim,
        action_low=spec.action_low, action_high=spec.action_high,
        hidden_dim=int(config.get("model", {}).get("hidden_dim", 256)),
        gamma=float(train.get("gamma", 0.99)), tau=float(train.get("tau", 0.005)),
        actor_lr=float(train.get("actor_lr", 3e-4)),
        critic_lr=float(train.get("critic_lr", 3e-4)),
        alpha_lr=float(train.get("alpha_lr", 3e-4)),
        init_alpha=float(train.get("init_alpha", 0.2)),
        autotune_alpha=bool(train.get("autotune_alpha", True)),
        target_entropy=train.get("target_entropy"), device=device,
    )
    batch_size = int(train["batch_size"])
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    offline = None
    val = None
    if mode != "online_only":
        path_train = ROOT / config["data"]["offline_train"]
        path_val = ROOT / config["data"]["offline_val"]
        if path_train.resolve() == path_val.resolve():
            raise ValueError("train and val dataset must be distinct files")
        offline_data = load_transition_batch(path_train)
        val = load_transition_batch(path_val)
        validate_dataset(offline_data, spec, spec.action_low, spec.action_high)
        validate_dataset(val, spec, spec.action_low, spec.action_high)
        if offline_data.episode_ids is not None and val.episode_ids is not None:
            if set(np.unique(offline_data.episode_ids)) & set(np.unique(val.episode_ids)):
                raise ValueError("Train and validation episode_ids overlap")
        offline = ReplayBank.from_dataset(offline_data, seed + 11)
        print(f"Loaded fixed offline train={len(offline_data)} val={len(val)}. Test data is not used.")

    online = ReplayBank(spec.obs_dim, spec.action_dim,
                        int(online_cfg["replay_capacity"]), seed + 13)
    mixed = MixedReplay(offline, online, seed + 17)
    eval_steps_total = 0
    metrics_path = output_dir / f"{name}_training.csv"
    evaluations_path = output_dir / f"{name}_evaluations.csv"
    metrics_logger = CSVLogger(metrics_path, ["phase", "offline_update", "online_step", "loss_name", "loss_value",
                                              "critic_loss", "actor_loss", "bc_loss", "cql_penalty", "alpha",
                                              "offline_batch", "online_batch", "bc_weight", "conservative_weight", "offline_fraction",
                                              "q_data_mean", "q_policy_mean", "actor_q_weight_effective", "val_action_mse"])
    eval_logger = CSVLogger(evaluations_path, ["phase", "offline_update", "online_step", "eval_mean", "eval_std", "eval_env_steps", "cumulative_eval_env_steps"])
    offline_total_updates = 0
    best_online = -float("inf")
    offline_eval_mean = None
    offline_val_action_mse = None
    best_offline_update = None
    final_offline_update = None
    final_online_eval_mean = None
    eval_checkpoints = {}
    diagnostic_logger = None
    episode_logger = None
    offline_reference_actor = None
    if diagnostic_enabled:
        diag_fields = ["online_step", "train_return_last_complete", "train_episodes_complete",
                       "offline_batch_actual", "online_batch_actual", "offline_fraction_actual",
                       "offline_fraction_requested", "bc_weight", "conservative_weight",
                       "reference_weight", "critic_only", "anchor_loss", "actor_loss",
                       "critic_loss", "actor_ref_mse", "actor_ref_mae",
                       "actor_ref_max_abs", "actor_log_std_mean", "anchor_log_std_mean",
                       "q1_data_mean", "q2_data_mean", "q_data_disagreement",
                       "q_policy_mean", "q_data_policy_gap", "td_proxy_mse_q1", "td_proxy_mse_q2",
                       "alpha", "actor_lr", "critic_lr", "alpha_lr", "probe_count"]
        diagnostic_logger = CSVLogger(output_dir / f"{name}_stage42_diagnostics.csv", diag_fields)
        episode_logger = CSVLogger(output_dir / f"{name}_stage42_online_episodes.csv",
                                   ["online_step", "episode", "length", "return"])
    completed_training_episodes = 0
    last_completed_training_return = None
    preloaded_checkpoint = None
    fresh_offline_updates = 0
    rng = np.random.default_rng(seed + 19)
    print(f"HybridSAC mode={mode}, env={env_cfg.get('id')}, device={device}, offline_updates={offline_updates_total}, online_steps={online_steps_total if mode != 'offline' else 0}")

    def run_eval(phase: str, online_step: int, offline_step: int) -> float:
        nonlocal eval_steps_total
        rets, spent = evaluate(agent, env_cfg, int(eval_cfg["episodes"]), int(eval_cfg["seed"]))
        eval_steps_total += spent
        mean = float(rets.mean())
        std = float(rets.std())
        eval_logger.log(phase=phase, online_step=online_step, offline_update=offline_step,
                        eval_mean=mean, eval_std=std, eval_env_steps=spent,
                        cumulative_eval_env_steps=eval_steps_total)
        print(f"[{phase}] online_steps={online_step} | return={mean:.2f} +/- {std:.2f} | evaluation_env_steps_total={eval_steps_total}")
        return mean

    try:
        if args.offline_checkpoint:
            source = Path(args.offline_checkpoint)
            if not source.is_absolute():
                source = ROOT / source
            payload = load_torch_checkpoint(source, map_location=device)
            if payload.get("phase") != "offline_selected" or int(payload.get("online_training_env_steps", -1)) != 0:
                raise ValueError("Offline init must be a selected offline checkpoint with zero online training steps")
            if payload.get("config", {}).get("env", {}).get("id") != env_cfg["id"]:
                raise ValueError("Offline checkpoint environment mismatch")
            if (int(payload.get("obs_dim", -1)) != spec.obs_dim or
                    int(payload.get("action_dim", -1)) != spec.action_dim or
                    not np.allclose(payload["action_low"], spec.action_low) or
                    not np.allclose(payload["action_high"], spec.action_high)):
                raise ValueError("Offline checkpoint observation/action space mismatch")
            if int(payload.get("hidden_dim", -1)) != agent.hidden_dim:
                raise ValueError("Offline checkpoint network size mismatch")
            restore_full_checkpoint(agent, payload)
            preloaded_checkpoint = str(source.resolve())
            offline_total_updates = int(payload["offline_updates"])
            best_offline_update = offline_total_updates
            final_offline_update = offline_total_updates
            offline_val_action_mse = heldout_behavior_mse(agent, val, device)
            offline_eval_mean = run_eval("offline_end", 0, offline_total_updates)
            save_checkpoint(agent, ckpt_dir / f"{name}_offline.pt", config=config,
                            mode=mode, phase="offline_selected", offline_updates=offline_total_updates,
                            online_steps=0, evaluation_steps=eval_steps_total,
                            validation_mean=offline_eval_mean)
            eval_checkpoints["0"] = str(ckpt_dir / f"{name}_offline.pt")
            print(f"[offline_init] reused={source} | behavior_mse={offline_val_action_mse:.6f}")

        if mode in {"hybrid", "offline"} and not args.offline_checkpoint:
            for i in range(1, warmup_total + 1):
                batch, _ = mixed.sample(batch_size, 1.0, device)
                loss = agent.behavior_pretrain(batch)
                offline_total_updates += 1
                fresh_offline_updates += 1
                if i == 1 or i % int(offline_cfg["log_every"]) == 0 or i == warmup_total:
                    metrics_logger.log(phase="bc_warmup", offline_update=offline_total_updates,
                                       online_step=0, loss_name="bc_warmup_loss", loss_value=loss,
                                       bc_weight=1.0, conservative_weight=0, offline_fraction=1)
                    print(f"[bc_warmup] update={i} loss={loss:.5f}")
            # Select a stable offline checkpoint *without* using environment
            # reward or the held-out test split. Validation action MSE is an
            # explicit behavior-preservation criterion, not an RL return proxy.
            best_val = heldout_behavior_mse(agent, val, device)
            best_snapshot = deepcopy(agent.full_checkpoint())
            best_offline_update = offline_total_updates
            print(f"[bc_warmup] held-out action MSE={best_val:.6f}")
            metrics_logger.log(phase="bc_warmup_val", offline_update=offline_total_updates,
                               online_step=0, val_action_mse=best_val)
            save_checkpoint(agent, ckpt_dir / f"{name}_warmup.pt", config=config,
                            mode=mode, phase="bc_warmup", offline_updates=offline_total_updates,
                            online_steps=0, evaluation_steps=eval_steps_total,
                            validation_mean=None)
            val_every = max(1, int(offline_cfg.get("validate_every", 500)))
            normalized_q = bool(offline_cfg.get("normalized_actor_q", True))
            actor_q_weight = float(offline_cfg.get("actor_q_weight", 1.0))
            max_mse_factor = float(offline_cfg.get("stop_mse_ratio", 2.0))
            early_stop_patience = max(1, int(offline_cfg.get("stop_patience", 3)))
            bad_val_count = 0
            warmup_val_mse = best_val
            for i in range(1, offline_updates_total + 1):
                batch, _ = mixed.sample(batch_size, 1.0, device)
                info = agent.update_hybrid(
                    batch, bc_weight=float(offline_cfg["bc_weight"]),
                    conservative_weight=float(offline_cfg["conservative_weight"]),
                    conservative_samples=int(offline_cfg["conservative_samples"]),
                    normalized_actor_q=normalized_q, actor_q_weight=actor_q_weight)
                offline_total_updates += 1
                fresh_offline_updates += 1
                if i == 1 or i % int(offline_cfg["log_every"]) == 0 or i == offline_updates_total:
                    metrics_logger.log(phase="offline", offline_update=offline_total_updates,
                                       online_step=0, offline_batch=batch_size, online_batch=0,
                                       bc_weight=offline_cfg["bc_weight"],
                                       conservative_weight=offline_cfg["conservative_weight"],
                                       offline_fraction=1, **info)
                    print(f"[offline] step={i} critic={info['critic_loss']:.3f} "
                          f"actor={info['actor_loss']:.3f} bc={info['bc_loss']:.3f} "
                          f"q_data={info['q_data_mean']:.3f} "
                          f"q_pi={info['q_policy_mean']:.3f} "
                          f"q_weight={info['actor_q_weight_effective']:.4f}")
                if i % val_every == 0 or i == offline_updates_total:
                    val_mse = heldout_behavior_mse(agent, val, device)
                    metrics_logger.log(phase="offline_val", offline_update=offline_total_updates,
                                       online_step=0, val_action_mse=val_mse)
                    print(f"[offline_val] step={i} action_mse={val_mse:.6f} "
                          f"best={best_val:.6f}")
                    if np.isfinite(val_mse) and val_mse < best_val:
                        best_val = val_mse
                        best_snapshot = deepcopy(agent.full_checkpoint())
                        best_offline_update = offline_total_updates
                    # Guardrail: stop if repeated checkpoints deviate too far
                    # from the BC-warmup behavior on the held-out set.
                    if not np.isfinite(val_mse) or val_mse > max_mse_factor * max(warmup_val_mse, 1e-8):
                        bad_val_count += 1
                    else:
                        bad_val_count = 0
                    if bad_val_count >= early_stop_patience:
                        print(f"[offline] early stop at update={i}: "
                              f"behavior MSE deteriorated for {bad_val_count} checks")
                        break
            final_offline_update = offline_total_updates
            # Keep the *last* snapshot as a diagnostic; deploy the selected one.
            save_checkpoint(agent, ckpt_dir / f"{name}_offline_last.pt", config=config,
                            mode=mode, phase="offline_last", offline_updates=offline_total_updates,
                            online_steps=0, evaluation_steps=eval_steps_total,
                            validation_mean=None)
            restore_full_checkpoint(agent, best_snapshot)
            offline_val_action_mse = heldout_behavior_mse(agent, val, device)
            print(f"[offline] restored selected checkpoint at update={best_offline_update}, "
                  f"held-out action MSE={offline_val_action_mse:.6f}")
            # Only the selected policy is evaluated; no environment-based
            # policy selection during offline pretraining.
            offline_eval_mean = run_eval("offline_end", 0, best_offline_update)
            save_checkpoint(agent, ckpt_dir / f"{name}_offline.pt", config=config,
                            mode=mode, phase="offline_selected", offline_updates=best_offline_update,
                            online_steps=0, evaluation_steps=eval_steps_total,
                            validation_mean=offline_eval_mean)
            eval_checkpoints["0"] = str(ckpt_dir / f"{name}_offline.pt")

        if mode in {"hybrid", "online_only"}:
            if diagnostic_enabled and mode == "hybrid":
                offline_reference_actor = frozen_actor_copy(agent.actor)
                initial_diag = diagnostic_snapshot(agent, offline_reference_actor, val.__dict__,
                                                   int(diagnostic_cfg.get("probe_size", 512)))
                diagnostic_logger.log(online_step=0, offline_batch_actual=0, online_batch_actual=0,
                                      offline_fraction_actual=0.0, train_episodes_complete=0,
                                      reference_weight=0., critic_only=0, **initial_diag)
                print(f"[stage42] step=0 actor_ref_mse={initial_diag['actor_ref_mse']:.8f} "
                      f"q_disagreement={initial_diag['q_data_disagreement']:.4f}")
            online_lr_scale = float(online_cfg.get("lr_scale", 1.0))
            apply_online_lr_scale(agent, train, online_lr_scale)
            print(f"[online_setup] lr_scale={online_lr_scale:.3f}, "
                  f"ratio_schedule={online_cfg.get('offline_fraction_schedule', 'linear')}, "
                  f"bc_schedule={online_cfg.get('bc_schedule', 'linear')}")
            obs = reset_env(env, seed=seed)
            episode_return = 0.0
            episode_length = 0
            random_steps = int(online_cfg["random_steps_scratch"]) if mode == "online_only" else 0
            updates_per_step = int(online_cfg["updates_per_step"])
            log_every = max(1, int(online_cfg["log_every"]))
            eval_every = max(1, int(online_cfg["eval_every"]))
            if updates_per_step < 1:
                raise ValueError("updates_per_step must be >= 1")
            for t in range(1, online_steps_total + 1):
                frac = (t - 1) / max(1, online_steps_total - 1)
                if t <= random_steps:
                    action = random_policy(spec.action_low, spec.action_high, rng)
                else:
                    action = agent.act(obs, deterministic=False)
                next_obs, reward, terminated, truncated, _ = step_env_full(env, action)
                online.add(obs, action, reward, next_obs, terminal=terminated)
                obs = next_obs
                episode_return += reward
                episode_length += 1
                if terminated or truncated:
                    print(f"[online] step={t} episode_return={episode_return:.2f} length={episode_length}")
                    completed_training_episodes += 1
                    last_completed_training_return = episode_return
                    if episode_logger is not None:
                        episode_logger.log(online_step=t, episode=completed_training_episodes,
                                           length=episode_length, **{"return": episode_return})
                    obs = reset_env(env, seed=seed + 30000 + t)
                    episode_return = 0.0
                    episode_length = 0

                if mode == "hybrid":
                    offline_fraction, bc_weight, cql_weight = online_coefficients(online_cfg, frac)
                else:
                    offline_fraction, bc_weight, cql_weight = 0.0, 0.0, 0.0
                info = {}
                counts = None
                critic_only = bool(diagnostic_enabled and mode == "hybrid" and t <= freeze_steps)
                reference_weight = (anchor_coefficient(diagnostic_cfg, t)
                                    if diagnostic_enabled and mode == "hybrid" else 0.0)
                if t > random_steps or mode == "hybrid":
                    for _ in range(updates_per_step):
                        batch, counts = mixed.sample(batch_size, offline_fraction, device)
                        if mode == "hybrid":
                            info = agent.update_hybrid(
                                batch, bc_weight=bc_weight, conservative_weight=cql_weight,
                                conservative_samples=int(offline_cfg["conservative_samples"]),
                                normalized_actor_q=bool(online_cfg.get("normalized_actor_q", False)),
                                actor_q_weight=float(online_cfg.get("actor_q_weight", 1.0)),
                                freeze_actor=critic_only,
                                reference_actor=offline_reference_actor,
                                reference_weight=reference_weight)
                        else:
                            info = agent.update(batch)
                if t == 1 or t % log_every == 0 or t == online_steps_total:
                    metrics_logger.log(phase="online", offline_update=offline_total_updates,
                                       online_step=t,
                                       offline_batch=counts.offline if counts else 0,
                                       online_batch=counts.online if counts else 0,
                                       bc_weight=bc_weight, conservative_weight=cql_weight,
                                       offline_fraction=offline_fraction, **info)
                if (diagnostic_enabled and mode == "hybrid" and
                        (t in diagnostic_steps or t in early_eval_steps or t == online_steps_total)):
                    observation = diagnostic_snapshot(agent, offline_reference_actor, val.__dict__,
                                                      int(diagnostic_cfg.get("probe_size", 512)))
                    c_off = counts.offline if counts else 0
                    c_on = counts.online if counts else 0
                    diagnostic_logger.log(online_step=t,
                                          train_return_last_complete=last_completed_training_return,
                                          train_episodes_complete=completed_training_episodes,
                                          offline_batch_actual=c_off, online_batch_actual=c_on,
                                          offline_fraction_actual=c_off / max(1, c_off + c_on),
                                          offline_fraction_requested=offline_fraction,
                                          bc_weight=bc_weight, conservative_weight=cql_weight,
                                          reference_weight=reference_weight, critic_only=int(critic_only),
                                          anchor_loss=info.get("anchor_loss"),
                                          actor_loss=info.get("actor_loss"),
                                          critic_loss=info.get("critic_loss"), **observation)
                    print(f"[stage42] step={t} actor_ref_mse={observation['actor_ref_mse']:.6f} "
                          f"td_mse={observation['td_proxy_mse_q1']:.3f} "
                          f"batch_offline={c_off}/{c_off+c_on}")
                if t % eval_every == 0 or t in early_eval_steps or t == online_steps_total:
                    mean = run_eval("online", t, offline_total_updates)
                    final_online_eval_mean = mean
                    if bool(online_cfg.get("save_eval_checkpoints", False)):
                        path = ckpt_dir / f"{name}_step_{t:08d}.pt"
                        save_checkpoint(agent, path, config=config,
                                        mode=mode, phase="online_eval", offline_updates=offline_total_updates,
                                        online_steps=t, evaluation_steps=eval_steps_total,
                                        validation_mean=mean)
                        eval_checkpoints[str(t)] = str(path)
                    if mean > best_online:
                        best_online = mean
                        save_checkpoint(agent, ckpt_dir / f"{name}_best.pt", config=config,
                                        mode=mode, phase="online_best", offline_updates=offline_total_updates,
                                        online_steps=t, evaluation_steps=eval_steps_total,
                                        validation_mean=mean)
            save_checkpoint(agent, ckpt_dir / f"{name}_last.pt", config=config,
                            mode=mode, phase="online_last", offline_updates=offline_total_updates,
                            online_steps=online_steps_total, evaluation_steps=eval_steps_total,
                            validation_mean=final_online_eval_mean)

        summary = {
            "run_name": name, "mode": mode, "environment": env_cfg["id"],
            "seed": seed, "offline_gradient_updates_including_warmup": offline_total_updates,
            "online_training_env_steps": online_steps_total if mode != "offline" else 0,
            "evaluation_env_steps": eval_steps_total,
            "offline_end_eval_mean": offline_eval_mean,
            "heldout_validation_action_mse": offline_val_action_mse,
            "selected_offline_update": best_offline_update,
            "actual_offline_update_count": final_offline_update,
            "offline_selection_metric": "heldout_action_mse" if mode != "online_only" else None,
            "best_online_eval_mean": None if best_online == -float("inf") else best_online,
            "final_online_eval_mean": final_online_eval_mean,
            "offline_data_used": mode != "online_only",
            "offline_pretrain_source": preloaded_checkpoint,
            "offline_gradient_updates_this_run": fresh_offline_updates,
            "online_ablation": {
                "offline_fraction_start": online_cfg.get("offline_fraction_start"),
                "offline_fraction_end": online_cfg.get("offline_fraction_end"),
                "offline_fraction_schedule": online_cfg.get("offline_fraction_schedule", "linear"),
                "bc_weight_start": online_cfg.get("bc_weight_start"),
                "bc_weight_end": online_cfg.get("bc_weight_end"),
                "bc_schedule": online_cfg.get("bc_schedule", "linear"),
                "lr_scale": online_cfg.get("lr_scale", 1.0),
            },
            "eval_checkpoints": eval_checkpoints,
            "stage42": {
                "enabled": diagnostic_enabled,
                "config": diagnostic_cfg if diagnostic_enabled else None,
                "diagnostics_file": (str(output_dir / f"{name}_stage42_diagnostics.csv")
                                     if diagnostic_enabled else None),
                "online_episodes_file": (str(output_dir / f"{name}_stage42_online_episodes.csv")
                                         if diagnostic_enabled else None),
                "completed_training_episodes": completed_training_episodes,
                "last_completed_training_return": last_completed_training_return,
            },
            "training_metrics_file": str(metrics_path),
            "evaluation_metrics_file": str(evaluations_path),
        }
        summary_path = output_dir / f"{name}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Finished {mode}. Results: {summary_path}")
        print(f"Interaction budget: train={summary['online_training_env_steps']} | eval={summary['evaluation_env_steps']} (separate)")
    finally:
        metrics_logger.close()
        eval_logger.close()
        if diagnostic_logger is not None:
            diagnostic_logger.close()
        if episode_logger is not None:
            episode_logger.close()
        if hasattr(env, "close"):
            env.close()


if __name__ == "__main__":
    main()
