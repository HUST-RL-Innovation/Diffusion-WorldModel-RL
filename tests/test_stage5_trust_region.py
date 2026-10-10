"""Trust-radius ranking remains opt-in; candidate 0 is a safe *algorithmic* fallback."""
import numpy as np
import pytest
import torch
from models.stage5.planner import WorldModelPlanner

class DummyTeacher:
    @staticmethod
    def q1(obs, action):
        return action[:, :1]

    @staticmethod
    def q2(obs, action):
        return action[:, :1]


def planner(radius):
    obj = WorldModelPlanner(None, DummyTeacher(), None, source='sac', candidates=4,
                            score_mode='q_only', trust_radius=radius)
    return obj


def test_trust_region_selects_best_admissible_action_in_each_batch():
    obj = planner(0.5)
    candidates = torch.tensor([[[0.0], [0.4], [1.5], [-0.4]],
                               [[-1.0], [-0.6], [0.2], [-1.3]]], dtype=torch.float32)
    obs = torch.zeros(2,3)
    obj.propose = lambda x: candidates
    action, meta = obj.select(obs)
    assert torch.allclose(action, torch.tensor([[0.4],[-0.6]]))
    assert meta['selected_index_mean'] == pytest.approx(1.0)


def test_zero_trust_radius_always_uses_original_candidate():
    obj = planner(0.0)
    candidates = torch.tensor([[[0.25], [0.5], [1.], [0.6]]], dtype=torch.float32)
    obj.propose = lambda x: candidates
    action, _ = obj.select(torch.zeros(1,3))
    assert torch.allclose(action, candidates[:,0])


def test_no_trust_radius_preserves_unrestricted_ranking():
    obj = planner(None)
    candidates = torch.tensor([[[0.], [0.4], [1.5], [-0.4]]], dtype=torch.float32)
    obj.propose = lambda x: candidates
    action,_ = obj.select(torch.zeros(1,3))
    assert torch.allclose(action, candidates[:,2])


@pytest.mark.parametrize('invalid',[-0.1, float('nan'), float('inf'), -float('inf')])
def test_invalid_radius_rejected(invalid):
    with pytest.raises(ValueError,match='trust_radius'):
        planner(invalid)


def test_mask_admits_first_for_multidim_action():
    obj = planner(.2)
    candidates=torch.tensor([[[0.,0.],[.1,.21],[.1,.19],[.5,0.]]],dtype=torch.float32)
    obj.propose=lambda x:candidates
    action,_=obj.select(torch.zeros(1,3))
    assert torch.allclose(action, candidates[:,2])
