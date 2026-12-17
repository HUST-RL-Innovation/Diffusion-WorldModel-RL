"""Four-role causal separation for Stage 11.9.

Roles:
    E: actual deployed controller (prefix, non-intervention steps, post-window)
    H: neighborhood anchor used to define the nearest four candidates
    C: imagined continuation actor used by the two-step WM score
    Q: terminal FQE evaluator passed to the two-step WM score

The DDPM proposal and residual world model are supplied by one block donor
(the left or right seed of a pair).  H is evaluated by showing both L arms
inside one formal row; F and P4 are H-independent.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

# Imported lazily by run.py after sys.path is configured.
from models.stage5 import ResidualWorldModelEnsemble
from models.stage5.policy import imagined_value
from scripts.stage105_walker_audit import TeacherAdapter, load_diff, load_iql
from stage113_train_fqe import load_fqe

GAMMA = 0.99
IMAGINATION_STEPS = 2
POOL_SIZE = 32
LOCAL_SIZE = 4
INTERVENTIONS = 16
STRIDE = 5
MAX_STEPS = 1000
ENV_NAMES = {"hopper": "Hopper-v5", "walker": "Walker2d-v5"}
PAIRS = {"hopper": [(52, 53), (54, 55), (56, 57), (58, 59)],
         "walker": [(52, 53), (54, 55), (56, 57), (58, 59)]}
QA_RESETS = {"hopper": [600000, 600001], "walker": [600000, 600001]}
FORMAL_RESETS = {"hopper": 601000, "walker": 602000}
OLD_REPLAY = {"hopper": [510000, 510001], "walker": [500000, 500001]}


def f32_hash(a) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.float32).tobytes()).hexdigest()


def token(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()[:20]


class ModelStore:
    """Load the four frozen model components for one task and seed."""

    def __init__(self, repo: Path, models_dir: Path, task: str):
        self.repo, self.models_dir, self.task = Path(repo), Path(models_dir), task
        self.cache = {}

    def get(self, seed: int):
        if seed not in self.cache:
            name = f"{self.task}_s{seed}.pt"
            folder = self.models_dir
            actor = load_iql(folder / f"iql_{name}")
            proposal = load_diff(folder / f"diff_{name}")
            critic = load_fqe(folder / f"fqe_{name}")
            world = ResidualWorldModelEnsemble.from_checkpoint(
                str(folder / f"world_{name}"), device="cpu")
            assert world.members == 5
            assert world.obs_dim == actor.obs_dim and world.action_dim == actor.action_dim
            assert proposal.action_dim == actor.action_dim
            self.cache[seed] = SimpleNamespace(
                actor=actor, proposal=proposal, q=critic, world=world)
        return self.cache[seed]


def make_adapter(c_model, q_model):
    """C supplies the continuation actor, Q supplies both terminal critics."""
    return SimpleNamespace(
        actor=TeacherAdapter(c_model.actor),
        q1=q_model.q.q1,
        q2=q_model.q.q2,
    )


def start_for(reset: int) -> int:
    return int(np.random.default_rng([114, reset]).integers(5, 25))


def noise_for(noise_seed: int, reset: int) -> np.ndarray:
    return np.random.default_rng([noise_seed, reset]).integers(
        0, np.iinfo(np.int64).max, 1000)


def make_pool(proposal, obs, noise: np.int64):
    """Use the same global torch RNG stream as Stage 11.8."""
    torch.manual_seed(int(noise))
    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
    with torch.no_grad():
        pool = proposal.sample_many(state, num_samples=POOL_SIZE)[0]
    assert pool.shape == (POOL_SIZE, proposal.action_dim) and torch.isfinite(pool).all()
    return pool


def score_pool(obs, pool, world, adapter):
    state = torch.as_tensor(obs, dtype=torch.float32).view(1, -1).expand(POOL_SIZE, -1)
    with torch.no_grad():
        score, _ = imagined_value(state, pool, world, adapter, GAMMA,
                                  IMAGINATION_STEPS, 1.0)
    assert score.shape == (POOL_SIZE,) and torch.isfinite(score).all()
    return score


def nearest_four(pool, anchor):
    d2 = (pool - torch.as_tensor(anchor, dtype=torch.float32)).square().sum(1)
    assert torch.isfinite(d2).all()
    return torch.argsort(d2, stable=True)[:LOCAL_SIZE].numpy()


def select(arm: str, score: torch.Tensor, near: np.ndarray | None) -> int:
    if arm == "F":
        return int(score.argmax())
    if arm == "P4":
        return int(score[:4].argmax())
    if arm.startswith("L"):
        assert near is not None
        return int(near[int(score[near].argmax())])
    raise ValueError(f"unknown arm {arm!r}")


def choose_arm(arm, pools, scores, anchors):
    """Pick the selected index from precomputed decision data."""
    near = nearest_four(pools, anchors) if arm.startswith("L") else None
    return select(arm, scores, near), near


def run_arm(env, models: ModelStore, pair, block: int, e_seed: int,
            c_seed: int, q_seed: int, h_seed: int | None, arm: str,
            reset: int, noise_seed: int, *, collect_first: bool = True):
    """Run one episode for one arm.

    ``arm`` is B, F, P4 or L (L uses ``h_seed`` as its neighborhood anchor).
    For F and P4, ``h_seed`` is ignored so swapping H cannot change them.
    """
    left, right = pair
    proposal_seed = left if block == 0 else right
    base = models.get(proposal_seed)
    exec_model = models.get(e_seed)
    anchor_model = models.get(h_seed) if h_seed is not None else None
    cont_model = models.get(c_seed)
    q_model = models.get(q_seed)
    adapter = make_adapter(cont_model, q_model)

    start = start_for(reset)
    noise = noise_for(noise_seed, reset)
    obs, _ = env.reset(seed=reset)
    prefix = hashlib.sha256()
    rewards = []
    events = []
    first = None
    term = trunc = False
    calls = 0
    t = 0
    for t in range(MAX_STEPS):
        exec_action = np.asarray(exec_model.actor.act(obs), dtype=np.float32)
        if t <= start:
            prefix.update(np.asarray(obs).tobytes())
            prefix.update(exec_action.tobytes())
        action = exec_action
        rel = t - start
        if 0 <= rel and rel % STRIDE == 0:
            k = rel // STRIDE
            if k < INTERVENTIONS:
                if arm == "B":
                    pass
                else:
                    if arm.startswith("L"):
                        assert anchor_model is not None
                        anchor = np.asarray(anchor_model.actor.act(obs), dtype=np.float32)
                    elif arm in ("F", "P4"):
                        anchor = None
                    else:
                        raise ValueError(arm)
                    pool = make_pool(base.proposal, obs, noise[t])
                    score = score_pool(obs, pool, base.world, adapter)
                    near = nearest_four(pool, anchor) if anchor is not None else None
                    pick = select(arm, score, near)
                    action = pool[pick].numpy()
                    calls += 1
                    tok = token(obs, exec_action, pool.numpy())
                    event = {
                        "k": k, "t": t, "selected": int(pick), "token": tok,
                        "action": [round(float(x), 7) for x in action],
                        "pool_sha": f32_hash(pool.numpy()),
                        "score_sha": f32_hash(score.numpy()),
                    }
                    events.append(event)
                    if k == 0 and first is None and collect_first:
                        first = {
                            "obs": [float(x) for x in obs],
                            "exec": [float(x) for x in exec_action],
                            "anchor": None if anchor is None else [float(x) for x in anchor],
                            "near": None if near is None else [int(x) for x in near],
                            "selected": int(pick),
                            "pool_sha": f32_hash(pool.numpy()),
                            "score_sha": f32_hash(score.numpy()),
                            "token": tok,
                        }
        obs, reward, term, trunc, _ = env.step(action)
        rewards.append(float(reward))
        if term or trunc:
            break
    assert term or trunc
    assert len(rewards) == t + 1
    if first is not None:
        assert np.isfinite(first["obs"]).all()
    return {
        "arm": arm,
        "return": float(sum(rewards)),
        "length": len(rewards),
        "terminated": bool(term),
        "truncated": bool(trunc),
        "calls": calls,
        "start": start,
        "events": events,
        "first": first,
        "prefix": prefix.hexdigest()[:24],
        "reward_sha": f32_hash(np.asarray(rewards)),
    }


def formal_arm_specs(left, right):
    return [
        ("F", None),
        ("P4", None),
        ("L_Hleft", left),
        ("L_Hright", right),
    ]


def qa_arm_specs(h_seed):
    return [("F", None), ("P4", None), ("L", h_seed)]
