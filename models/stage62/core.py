"""Diagnostic objectives and gradient agreement; never update trainable parameters.

The action variable is differentiable, while learned models and critic weights
are frozen. `true_*` targets must be computed separately by real simulator
rollouts; no clone-based target is fed into offline/online training.
"""
from __future__ import annotations

import math
import numpy as np
import torch

from models.stage5.policy import imagined_value


def world_scores(world, teacher, states, actions, *, gamma=0.99, horizon=2,
                 uncertainty_weight=1.0):
    """Return scores [N] for three differentiable, distinct objectives."""
    if states.ndim != 2 or actions.ndim != 2 or states.shape[0] != actions.shape[0]:
        raise ValueError('Expected matching [B,D] state and [B,A] action batches')
    kw = dict(gamma=float(gamma), horizon=int(horizon))
    full, spread = imagined_value(states, actions, world, teacher,
                                  uncertainty_weight=float(uncertainty_weight),
                                  bootstrap_weight=1., **kw)
    unpenalized, _ = imagined_value(states, actions, world, teacher,
                                   uncertainty_weight=0., bootstrap_weight=1., **kw)
    reward_only, _ = imagined_value(states, actions, world, teacher,
                                   uncertainty_weight=0., bootstrap_weight=0., **kw)
    q_only = torch.minimum(teacher.q1(states, actions), teacher.q2(states, actions))
    return {'model_full': full, 'model_no_uncertainty': unpenalized,
            'model_reward_only': reward_only, 'critic_q_only': q_only,
            'uncertainty': spread}


def action_gradients(world, teacher, state, action, *, gamma=0.99, horizon=2,
                     uncertainty_weight=1.0, device='cpu'):
    """Return model/critic gradients wrt ACTION, not network parameters.

    Do not wrap this in torch.no_grad. Recompute objective per gradient to avoid
    retaining large computational graphs and avoid accidental parameter grads.
    """
    s = torch.as_tensor(np.asarray(state, dtype=np.float32), device=device).reshape(1, -1)
    a = torch.as_tensor(np.asarray(action, dtype=np.float32), device=device).reshape(1, -1).clone().requires_grad_(True)
    out = world_scores(world, teacher, s, a, gamma=gamma, horizon=horizon,
                       uncertainty_weight=uncertainty_weight)
    gradients = {}
    keys = ['model_full', 'model_no_uncertainty', 'model_reward_only', 'critic_q_only']
    for i, key in enumerate(keys):
        grad = torch.autograd.grad(out[key].sum(), a, retain_graph=(i+1<len(keys)),
                                   allow_unused=False)[0]
        gradients[key] = grad[0].detach().cpu().numpy().astype(np.float64)
    values = {key: float(val[0].detach().cpu()) for key,val in out.items()}
    if not all(math.isfinite(v) for v in values.values()):
        raise FloatingPointError(f'Non-finite model score: {values}')
    if not all(np.isfinite(g).all() for g in gradients.values()):
        raise FloatingPointError('Non-finite action gradient')
    return values, gradients


def finite_difference(fun, action, *, step, low, high):
    """Bound-aware finite difference. `fun` takes a 1-D action and returns a scalar."""
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    lo = np.asarray(low, dtype=np.float64).reshape(-1)
    hi = np.asarray(high, dtype=np.float64).reshape(-1)
    if a.shape != lo.shape or a.shape != hi.shape or not np.all(hi>lo):
        raise ValueError('Incompatible action bounds')
    if step <= 0 or not np.isfinite(step):
        raise ValueError('step must be finite and positive')
    g = np.zeros_like(a)
    for i in range(len(a)):
        plus = a.copy(); minus = a.copy()
        plus[i] = min(hi[i], a[i]+step)
        minus[i] = max(lo[i], a[i]-step)
        width = plus[i]-minus[i]
        if width < 1e-12:
            raise ValueError('Degenerate finite-difference width')
        g[i] = (float(fun(plus.astype(np.float32))) - float(fun(minus.astype(np.float32))))/width
    return g


def gradient_agreement(pred, actual, minimum_magnitude=0.05):
    """Gradient sign agreement for informative components; NaN if none qualify."""
    x=np.asarray(pred, dtype=np.float64).reshape(-1)
    y=np.asarray(actual, dtype=np.float64).reshape(-1)
    if x.shape!=y.shape:
        raise ValueError('Shape mismatch')
    keep=np.abs(y)>=minimum_magnitude
    if not keep.any():
        return float('nan'),0
    return float(np.mean(np.sign(x[keep])==np.sign(y[keep]))),int(keep.sum())


def auc_higher_risk(scores, labels):
    """Tie-aware AUROC without scikit-learn; NaN if both classes absent."""
    sc=np.asarray(scores, dtype=np.float64)
    lb=np.asarray(labels, dtype=bool)
    finite=np.isfinite(sc)
    sc=sc[finite];lb=lb[finite]
    positive=int(lb.sum()); negative=len(lb)-positive
    if not positive or not negative:
        return float('nan')
    # Average ranks for ties; pure NumPy to avoid a new SciPy dependency.
    order=np.argsort(sc,kind='stable')
    ranks=np.empty(len(sc),dtype=np.float64)
    start=0
    while start<len(sc):
        stop=start+1
        while stop<len(sc) and sc[order[stop]]==sc[order[start]]:
            stop+=1
        ranks[order[start:stop]]=(start+1+stop)/2.0
        start=stop
    return float((ranks[lb].sum()-positive*(positive+1)/2)/(positive*negative))
