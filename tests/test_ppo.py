"""Tests for SharedPPO. The expected numbers are worked out in docs/ppo.md."""

import numpy as np
import pytest

from marlattice.envs.warehouse import WarehouseEnv

torch = pytest.importorskip("torch")

from marlattice.ppo import SharedPPO, _generalized_advantages  # noqa: E402

GAMMA, LAMBDA = 0.5, 0.5


def advantages(rewards, values, next_values, terminated, truncated):
    """Run GAE for one robot with gamma = lambda = 0.5."""
    columns = [torch.tensor(x).unsqueeze(1) for x in (rewards, values, next_values)]
    flags = [torch.tensor(x, dtype=torch.bool).unsqueeze(1) for x in (terminated, truncated)]
    return _generalized_advantages(*columns, *flags, GAMMA, LAMBDA).squeeze(1).tolist()


def test_gae_by_hand():
    # delta = [1 + 0.5*2 - 1, 0 + 0.5*4 - 2, 2 + 0 - 4] = [1, 0, -2]
    # A2 = -2,  A1 = 0 + 0.25*(-2) = -0.5,  A0 = 1 + 0.25*(-0.5) = 0.875
    result = advantages([1.0, 0.0, 2.0], [1.0, 2.0, 4.0], [2.0, 4.0, 8.0], [0, 0, 1], [0, 0, 0])
    assert result == [0.875, -0.5, -2.0]


def test_timeout_uses_the_next_value_but_termination_does_not():
    # Timeout: 1 + 0.5*4 - 1 = 2.  Termination: 1 + 0 - 1 = 0.
    assert advantages([1.0], [1.0], [4.0], [0], [1]) == [2.0]
    assert advantages([1.0], [1.0], [4.0], [1], [0]) == [0.0]


@pytest.mark.parametrize("ending", ["terminated", "truncated"])
def test_nothing_leaks_from_the_next_episode(ending):
    flags = {"terminated": [0, 0], "truncated": [0, 0], ending: [1, 0]}
    first = [
        advantages([1.0, later], [1.0, 1.0], [1.0, 1.0], **flags)[0] for later in (0.0, 100.0)
    ]
    assert first[0] == first[1]


def test_new_policy_starts_at_ratio_one():
    brain = SharedPPO(WarehouseEnv(grid_size=4, num_agents=3), seed=0)
    rollout = brain._collect(16)
    distribution, values = brain(rollout.states)
    ratio = (distribution.log_prob(rollout.actions) - rollout.old_log_probs).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio))
    torch.testing.assert_close(values, rollout.values)


def test_rollout_matches_the_environment():
    """Replaying the recorded actions gives the recorded rewards and flags."""
    settings = {"grid_size": 4, "num_agents": 2, "max_steps": 5}
    brain = SharedPPO(WarehouseEnv(**settings), seed=0)
    rollout = brain._collect(40)
    env = WarehouseEnv(**settings)
    env.reset()
    for tick in range(40):
        actions = dict(zip(brain.agent_ids, rollout.actions[tick].tolist(), strict=True))
        _, rewards, terminations, truncations, _ = env.step(actions)
        for column, agent in enumerate(brain.agent_ids):
            assert rollout.rewards[tick, column].item() == pytest.approx(rewards[agent])
            assert rollout.terminated[tick, column].item() == terminations[agent]
            assert rollout.truncated[tick, column].item() == truncations[agent]
        if not env.agents:
            env.reset()
    assert rollout.truncated.any() or rollout.terminated.any()


@pytest.mark.parametrize("reward_mode", ["individual", "team"])
def test_learns_the_default_layout(reward_mode):
    """Every robot starts next to its goal, so a few updates are enough."""
    env = WarehouseEnv(grid_size=4, num_agents=2, max_steps=10, reward_mode=reward_mode)
    brain = SharedPPO(env, seed=0, learning_rate=3e-3)
    for _ in range(20):
        metrics = brain.update(rollout_steps=64)
        assert np.isfinite(list(metrics.values())).all()
    observations, _ = env.reset()
    while env.agents:
        actions = {agent: brain.act(observations[agent]) for agent in env.agents}
        observations, _, terminations, _, _ = env.step(actions)
    assert env.snapshot()["tick"] == 1
    assert all(terminations.values())


def test_same_seed_gives_the_same_brain():
    def weights(seed):
        brain = SharedPPO(WarehouseEnv(grid_size=4, num_agents=2, max_steps=10), seed=seed)
        brain.update(rollout_steps=32)
        return torch.cat([p.detach().flatten() for p in brain.parameters()])

    assert torch.equal(weights(1), weights(1))
    assert not torch.equal(weights(1), weights(2))
