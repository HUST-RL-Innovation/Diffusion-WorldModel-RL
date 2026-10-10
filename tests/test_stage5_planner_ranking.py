"""Stage5 score ablations, using fixed candidates and small deterministic components."""
import pytest
import torch
from models.stage5 import WorldModelPlanner
from models.stage5.policy import imagined_value
from models.stage5.ensemble import ResidualWorldModelEnsemble
from models.sac import SACAgent


def setup():
    torch.manual_seed(5)
    world = ResidualWorldModelEnsemble(3, 1, members=3, hidden_dim=16)
    obs = torch.randn(24, 3)
    act = torch.randn(24, 1).clamp(-2, 2)
    world.fit_statistics(obs, act, obs + .01, -act.square().squeeze(-1))
    teacher = SACAgent(3, 1, [-2.], [2.], hidden_dim=16)
    candidates = torch.tensor([[[0.1], [1.2], [-0.8], [1.9]],
                               [[-0.2], [1.7], [-1.1], [0.8]]])
    current_obs = torch.tensor([[1.0, 0.0, 0.1], [0.5, 0.5, -0.2]])
    return world, teacher, candidates, current_obs


def test_invalid_score_mode():
    world, teacher, *_ = setup()
    with pytest.raises(ValueError, match="score_mode"):
        WorldModelPlanner(world, teacher, None, source='sac', score_mode='invalid')


@pytest.mark.parametrize('mode', ['first', 'q_only', 'reward_only', 'world_full'])
def test_score_modes_select_expected_candidate(mode):
    world, teacher, candidates, obs = setup()
    planner = WorldModelPlanner(world, teacher, None, source='sac',
                                candidates=4, horizon=2, score_mode=mode)
    planner.propose = lambda _: candidates
    chosen, meta = planner.select(obs)
    b,k,a = candidates.shape
    if mode == 'first':
        expected_idx = torch.zeros(b, dtype=torch.long)
    else:
        flat_obs = obs.repeat_interleave(k, dim=0)
        flat_act = candidates.reshape(b*k,a)
        with torch.no_grad():
            if mode == 'q_only':
                vals = torch.minimum(teacher.q1(flat_obs, flat_act), teacher.q2(flat_obs, flat_act)).reshape(-1)
            else:
                vals, _ = imagined_value(flat_obs, flat_act, world, teacher, 0.99, 2,
                                         1.0, bootstrap_weight=0. if mode=='reward_only' else 1.)
        expected_idx = vals.reshape(b,k).argmax(-1)
    expected = candidates[torch.arange(b),expected_idx]
    assert torch.equal(chosen, expected)
    assert meta['selected_index_mean'] == pytest.approx(expected_idx.float().mean().item())
    assert torch.isfinite(chosen).all()


def test_default_is_unchanged_world_full():
    world, teacher, candidates, obs = setup()
    default = WorldModelPlanner(world, teacher, None, source='sac', candidates=4, horizon=2)
    explicit = WorldModelPlanner(world, teacher, None, source='sac', candidates=4,
                                 horizon=2, score_mode='world_full')
    default.propose = lambda _: candidates
    explicit.propose = lambda _: candidates
    a, am = default.select(obs)
    b, bm = explicit.select(obs)
    assert torch.equal(a,b)
    assert am['predicted_score'] == bm['predicted_score']
