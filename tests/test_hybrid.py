from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs import make_env_from_config, collect_transitions
from models.hybrid import HybridSACAgent
from models.sac import build_sac_agent_from_checkpoint
from utils.dataset import split_by_episode, save_transition_batch
from utils.hybrid_replay import MixedReplay, ReplayBank


def build_agent():
    return HybridSACAgent(3, 1, action_low=[-1.0], action_high=[1.0],
                          hidden_dim=16, device="cpu")


def build_bank(seed, value):
    bank = ReplayBank(obs_dim=3, action_dim=1, capacity=10, seed=seed)
    for _ in range(5):
        bank.add(np.full(3, value, dtype=np.float32), [0.2],
                 0., np.full(3, value, dtype=np.float32), False)
    return bank


def test_mixed_sampling_and_timeout_bootstrap():
    offline = build_bank(0, 1.0)
    online = build_bank(1, 2.0)
    mixed = MixedReplay(offline, online, seed=3)
    batch, counts = mixed.sample(20, 0.75, torch.device('cpu'))
    assert (counts.offline, counts.online) == (15, 5)
    assert batch['obs'].shape == (20, 3)
    assert int((batch['obs'][:, 0] == 1).sum()) == 15
    assert int((batch['obs'][:, 0] == 2).sum()) == 5
    assert float(batch['terminals'].sum()) == 0.
    empty_online = ReplayBank(3, 1, 4, seed=5)
    batch2, c2 = MixedReplay(offline, empty_online).sample(10, 0.1, torch.device('cpu'))
    assert (c2.offline, c2.online) == (10, 0)
    assert torch.all(batch2['obs'][:, 0] == 1)
    with pytest.raises(ValueError):
        mixed.sample(10, 1.2, torch.device('cpu'))


def test_regularized_agent_and_checkpoint(tmp_path):
    torch.manual_seed(13)
    bank = build_bank(3, 0.5)
    batch, _ = MixedReplay(bank, None).sample(8, 1.0, torch.device('cpu'))
    agent = build_agent()
    assert np.isfinite(agent.behavior_pretrain(batch))
    out = agent.update_hybrid(batch, bc_weight=3, conservative_weight=0.2,
                               conservative_samples=2, normalized_actor_q=True)
    assert 0 < out['actor_q_weight_effective'] <= 1
    assert np.isfinite(out['q_data_mean'])
    assert np.isfinite(out['q_policy_mean'])
    assert all(np.isfinite(x) for x in out.values())
    assert out['bc_loss'] >= 0
    with pytest.raises(ValueError):
        agent.update_hybrid(batch, bc_weight=-1, conservative_weight=0.0)
    from scripts.train_hybrid import save_checkpoint
    path = tmp_path / 'model.pt'
    config = {"training": {}, "model": {"hidden_dim": 16}, "env": {"id": "toy"}}
    save_checkpoint(agent, path, config=config, mode='hybrid', phase='online_last',
                    offline_updates=3, online_steps=5, evaluation_steps=7,
                    validation_mean=-10.)
    reloaded, payload = build_sac_agent_from_checkpoint(path, 'cpu')
    assert payload['online_training_env_steps'] == 5
    assert payload['evaluation_env_steps'] == 7
    assert reloaded.act(np.zeros(3, np.float32)).shape == (1,)
    from scripts.train_hybrid import restore_full_checkpoint
    from copy import deepcopy
    snap = deepcopy(agent.full_checkpoint())
    original_action = agent.act(np.zeros(3, np.float32), deterministic=True)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(1.0)
    restore_full_checkpoint(agent, snap)
    np.testing.assert_allclose(agent.act(np.zeros(3, np.float32), deterministic=True),
                               original_action, atol=1e-6)


def test_end_to_end_three_modes(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    env_cfg = {'id': 'toy', 'horizon': 8, 'process_noise': 0.0}
    env = make_env_from_config(env_cfg, seed=21)
    data = collect_transitions(env, num_episodes=10, seed=21)
    train, val, test = split_by_episode(data, seed=21)
    data_dir = tmp_path / 'dataset'
    save_transition_batch(data_dir / 'train.npz', train)
    save_transition_batch(data_dir / 'val.npz', val)
    save_transition_batch(data_dir / 'test.npz', test)
    cfg = {
        'seed': 21, 'env': env_cfg,
        'data': {'offline_train': str(data_dir / 'train.npz'),
                 'offline_val': str(data_dir / 'val.npz')},
        'model': {'hidden_dim': 16},
        'training': {'batch_size': 8, 'autotune_alpha': True},
        'offline': {'actor_bc_warmup_updates': 2, 'gradient_updates': 3,
                    'bc_weight': 1.0, 'conservative_weight': 0.1,
                    'conservative_samples': 2, 'log_every': 1,
                    'normalized_actor_q': True, 'validate_every': 1,
                    'stop_mse_ratio': 10.0, 'stop_patience': 3},
        'online': {'environment_steps': 4, 'replay_capacity': 50,
                   'random_steps_scratch': 2, 'updates_per_step': 1,
                   'offline_fraction_start': 0.75, 'offline_fraction_end': 0.25,
                   'bc_weight_start': 1.0, 'bc_weight_end': 0.1,
                   'conservative_weight_start': 0.1, 'conservative_weight_end': 0.,
                   'log_every': 2, 'eval_every': 2},
        'evaluation': {'episodes': 2, 'seed': 500},
        'outputs': {'directory': str(tmp_path / 'runs'),
                    'checkpoint_directory': str(tmp_path / 'checkpoints')},
    }
    config_path = tmp_path / 'cfg.yaml'
    config_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    import scripts.train_hybrid as script
    for mode in ('offline', 'hybrid', 'online_only'):
        monkeypatch.setattr(sys, 'argv', ['train_hybrid.py', '--config', str(config_path),
                                        '--mode', mode, '--device', 'cpu'])
        script.main()
        summary = json.loads((tmp_path / 'runs' / f'{mode}_summary.json').read_text())
        assert summary['mode'] == mode
        assert summary['online_training_env_steps'] == (0 if mode == 'offline' else 4)
        assert summary['evaluation_env_steps'] > 0
        assert (tmp_path / 'checkpoints' / (f'{mode}_offline.pt' if mode == 'offline'
                   else f'{mode}_best.pt')).exists()
        if mode != 'online_only':
            assert (tmp_path / 'checkpoints' / f'{mode}_warmup.pt').exists()
            assert (tmp_path / 'checkpoints' / f'{mode}_offline_last.pt').exists()
            assert summary['offline_selection_metric'] == 'heldout_action_mse'
            assert summary['selected_offline_update'] <= summary['actual_offline_update_count']

    import scripts.compare_hybrid as comparator
    monkeypatch.setattr(sys, 'argv', ['compare_hybrid.py', '--config', str(config_path),
        '--checkpoints', str(tmp_path/'checkpoints'/'offline_offline.pt'),
        str(tmp_path/'checkpoints'/'hybrid_best.pt'),
        str(tmp_path/'checkpoints'/'online_only_best.pt'),
        '--labels', 'offline','hybrid','online_only', '--reference','hybrid',
        '--episodes','3','--output-prefix',str(tmp_path/'runs'/'comparison')])
    comparator.main()
    assert (tmp_path / 'runs' / 'comparison.csv').exists()


def test_actor_q_scale_reacts_to_q_magnitude():
    torch.manual_seed(7)
    bank = build_bank(8, 0.0)
    batch, _ = MixedReplay(bank, None).sample(6, 1., torch.device('cpu'))
    agent = build_agent()
    with torch.no_grad():
        # Inflate both critics' output scale to simulate offline Q drift.
        agent.q1.net[-1].bias.add_(250.)
        agent.q2.net[-1].bias.add_(250.)
    stats = agent.update_hybrid(batch, bc_weight=5., conservative_weight=0.,
                                normalized_actor_q=True, actor_q_weight=1.)
    assert 0.0 < stats['actor_q_weight_effective'] < 0.01
    assert np.isfinite(stats['actor_loss'])
    assert np.isfinite(stats['bc_loss'])
