"""Pendulum-v1-only, privileged simulator reset for MECHANISM DIAGNOSIS.

These oracle returns must never be used as free supervision in deployed online RL.
Resetting from an observation is possible here because Pendulum's [cos,sin,omega]
state determines its physical simulator state (angle modulo 2*pi, angular speed).
No claims of generic Gymnasium / MuJoCo state restoration are made.
"""
from __future__ import annotations

import math
import numpy as np
from envs import make_env_from_config, reset_env, step_env_full


class PendulumOracle:
    def __init__(self, env_config, teacher, *, device='cpu', gamma=0.99, seed=0):
        if env_config.get('id') != 'Pendulum-v1':
            raise ValueError('Stage6.2 privileged simulator oracle currently supports ONLY Pendulum-v1')
        self.env = make_env_from_config(env_config, seed=seed)
        self.teacher=teacher
        self.device=device
        self.gamma=float(gamma)
        self.seed=int(seed)
        self.calls=0
        self.environment_steps=0

    def close(self):
        self.env.close()

    def restore(self, obs):
        s=np.asarray(obs,dtype=np.float64).reshape(-1)
        if s.shape != (3,) or not np.isfinite(s).all():
            raise ValueError('Expected finite Pendulum [cos(theta), sin(theta), theta_dot]')
        if abs(np.hypot(s[0], s[1])-1)>0.03:
            raise ValueError('Pendulum cos/sin invalid: input is not a physical observation')
        reset_env(self.env, seed=self.seed)
        self.env.unwrapped.state=np.array([math.atan2(s[1],s[0]),s[2]], dtype=np.float64)
        # Every query deliberately starts a fresh H-step episode window;
        # stored offline observations do not include the original elapsed time.
        observed=np.asarray(self.env.unwrapped._get_obs(),dtype=np.float32)
        if not np.allclose(observed,s,atol=1e-4):
            raise RuntimeError('Simulator state clone does not reproduce observation')
        return observed

    def _critic_tail(self, state):
        import torch
        with torch.no_grad():
            o=torch.as_tensor(state,dtype=torch.float32,device=self.device).reshape(1,-1)
            a,_=self.teacher.actor.sample(o,deterministic=True,with_logprob=False)
            q=torch.minimum(self.teacher.q1(o,a),self.teacher.q2(o,a))
            return float(q.item())

    def rollout(self, state, first_action, horizon, *, bootstrap=False):
        if horizon<1:
            raise ValueError('horizon must be >=1')
        self.restore(state)
        self.calls+=1
        action=np.asarray(first_action,dtype=np.float32).reshape(-1)
        result=0.0; final_state=None; term=False; n=0
        for t in range(horizon):
            if t>0:
                action=self.teacher.act(final_state,deterministic=True)
            final_state,reward,terminated,truncated,_=step_env_full(self.env,action)
            self.environment_steps+=1
            result+=(self.gamma**t)*reward
            n+=1
            term=bool(terminated or truncated)
            if term: break
        # Include identical terminal SAC Q ONLY if horizon was fully reached
        # without any episode boundary; no Q bootstrap past an artificial limit.
        if bootstrap and not term:
            result+=(self.gamma**n)*self._critic_tail(final_state)
        return float(result)

    def onestep(self, state, action):
        self.restore(state)
        next_state,reward,term,trunc,_=step_env_full(self.env,
                              np.asarray(action,dtype=np.float32).reshape(-1))
        self.environment_steps+=1; self.calls+=1
        return next_state,float(reward)
