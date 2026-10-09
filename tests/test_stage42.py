from __future__ import annotations
from copy import deepcopy
import csv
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
from utils.stage42_diagnostics import (frozen_actor_copy, anchor_coefficient,
                                       parse_steps, diagnostic_snapshot)
from utils.hybrid_replay import MixedReplay, ReplayBank
from scripts.run_stage42 import VARIANTS


def agent_and_batch():
    torch.manual_seed(39)
    agent = HybridSACAgent(3, 1, [-1.0], [1.0], hidden_dim=16, device='cpu')
    bank = ReplayBank(3, 1, capacity=12, seed=5)
    for j in range(8):
        s = np.array([j*.03, 0., .5], dtype=np.float32)
        bank.add(s, np.array([.1], dtype=np.float32), -1., s+.001, False)
    batch, _ = MixedReplay(bank, None).sample(8, 1., torch.device('cpu'))
    return agent, batch


def test_critic_freeze_actor_and_alpha_exact():
    agent, batch = agent_and_batch()
    before_actor = [x.detach().clone() for x in agent.actor.parameters()]
    before_q = [x.detach().clone() for x in agent.q1.parameters()]
    before_alpha = agent.log_alpha.detach().clone()
    info = agent.update_hybrid(batch, bc_weight=1., conservative_weight=0.,
                               freeze_actor=True)
    assert info['actor_frozen'] == 1
    assert all(torch.equal(a, b) for a, b in zip(before_actor, agent.actor.parameters()))
    assert torch.equal(before_alpha, agent.log_alpha.detach())
    assert any(not torch.equal(a, b) for a, b in zip(before_q, agent.q1.parameters()))


def test_anchor_gradients_and_config_validation():
    agent, batch = agent_and_batch()
    reference = frozen_actor_copy(agent.actor)
    before_actor = [x.detach().clone() for x in agent.actor.parameters()]
    result = agent.update_hybrid(batch, bc_weight=0., conservative_weight=0.,
                                 reference_actor=reference, reference_weight=4.)
    assert result['actor_frozen'] == 0
    assert result['anchor_loss'] >= 0
    assert any(not torch.equal(a, b) for a, b in zip(before_actor, agent.actor.parameters()))
    assert all(not p.requires_grad for p in reference.parameters())
    with pytest.raises(ValueError):
        agent.update_hybrid(batch, bc_weight=0., conservative_weight=0., reference_weight=1.)
    assert anchor_coefficient({'actor_anchor_weight': 5., 'actor_anchor_decay_steps': 2000}, 1) == 5.
    assert anchor_coefficient({'actor_anchor_weight': 5., 'actor_anchor_decay_steps': 2000}, 2001) == 0.
    assert parse_steps([0, 250, 250, 500]) == {0, 250, 500}
    with pytest.raises(ValueError):
        parse_steps([-2])
    assert set(VARIANTS) == {'baseline', 'q_norm', 'critic_delay', 'actor_anchor', 'combined'}


def test_diagnostics_does_not_consume_torch_rng():
    agent, batch = agent_and_batch()
    reference = frozen_actor_copy(agent.actor)
    state = torch.get_rng_state().clone()
    diagnostics = diagnostic_snapshot(agent, reference,
       {key: val.cpu().numpy() for key, val in batch.items()}, 6)
    assert torch.equal(state, torch.get_rng_state())
    assert diagnostics['actor_ref_mse'] == pytest.approx(0.)
    assert diagnostics['probe_count'] == 6
    assert all(np.isfinite(value) for value in diagnostics.values())


def test_stage42_toy_end_to_end(tmp_path, monkeypatch):
    from envs import collect_transitions, make_env_from_config
    from utils.dataset import save_transition_batch, split_by_episode
    from scripts import train_hybrid

    torch.set_num_threads(1)
    env = make_env_from_config({'id': 'toy', 'horizon': 5, 'process_noise': 0.}, seed=11)
    data = collect_transitions(env, num_episodes=9, seed=11)
    train, val, _ = split_by_episode(data, seed=11)
    path_train = tmp_path / 'train.npz'
    path_val = tmp_path / 'val.npz'
    save_transition_batch(path_train, train)
    save_transition_batch(path_val, val)
    cfg = {
        'seed': 11, 'env': {'id':'toy', 'horizon':5, 'process_noise':0.},
        'data': {'offline_train':str(path_train),'offline_val':str(path_val)},
        'model': {'hidden_dim':16},
        'training': {'batch_size':8,'autotune_alpha':True},
        'offline': {'actor_bc_warmup_updates':2,'gradient_updates':3,
                    'bc_weight':1.,'conservative_weight':0.,
                    'conservative_samples':1,'log_every':1,'validate_every':1,
                    'normalized_actor_q':True,'stop_mse_ratio':100.,'stop_patience':4},
        'online': {'environment_steps':6,'replay_capacity':50,'random_steps_scratch':0,
                   'updates_per_step':1,'offline_fraction_start':.75,
                   'offline_fraction_end':.25,'bc_weight_start':2.,
                   'bc_weight_end':0.,'conservative_weight_start':0.,
                   'conservative_weight_end':0.,'log_every':1,'eval_every':4,
                   'save_eval_checkpoints':True},
        'stage42': {'enabled': True, 'critic_only_steps':2,
                    'actor_anchor_weight':2.,'actor_anchor_decay_steps':6,
                    'diagnostic_steps':[1,2,4,6], 'evaluation_steps':[1,2,4,6],
                    'probe_size':8},
        'evaluation': {'episodes':2,'seed':1000},
        'outputs': {'directory':str(tmp_path/'runs'),'checkpoint_directory':str(tmp_path/'ckpts')},
    }
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', ['train_hybrid.py', '--mode','offline','--config',str(config_path),
                                      '--run-name','offline_ref','--device','cpu'])
    train_hybrid.main()
    checkpoint = tmp_path/'ckpts'/'offline_ref_offline.pt'
    assert checkpoint.exists()
    monkeypatch.setattr(sys, 'argv', ['train_hybrid.py', '--mode','hybrid','--config',str(config_path),
                  '--run-name','stage42_test','--seed','12', '--offline-checkpoint',str(checkpoint),
                  '--device','cpu'])
    train_hybrid.main()
    result = json.loads((tmp_path/'runs'/'stage42_test_summary.json').read_text())
    assert result['stage42']['enabled'] is True
    assert set(result['eval_checkpoints']) == {'0','1','2','4','6'}
    assert result['stage42']['completed_training_episodes'] >= 1
    assert result['offline_gradient_updates_this_run'] == 0
    with (tmp_path/'runs'/'stage42_test_stage42_diagnostics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert [int(x['online_step']) for x in rows] == [0,1,2,4,6]
    assert rows[0]['actor_ref_mse'] == '0.0'
    assert rows[1]['critic_only'] == '1'
    assert rows[2]['critic_only'] == '1'
    assert rows[-1]['critic_only'] == '0'
    assert all(float(row['offline_fraction_actual']) >= 0 for row in rows)
    assert (tmp_path/'runs'/'stage42_test_stage42_online_episodes.csv').exists()
