"""Tests for the warehouse environment contract in docs/environment-api.md."""

import json
import random

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test, parallel_seed_test

from marlattice.envs.warehouse import WarehouseEnv

STAY, UP, DOWN, LEFT, RIGHT = range(5)


def make_env(starts, goals, obstacles=(), grid_size=5, **kwargs):
    """Return an environment reset to an explicit layout, robots in ID order."""
    env = WarehouseEnv(grid_size=grid_size, num_agents=len(starts), **kwargs)
    env.reset(options={"scenario": make_scenario(starts, goals, obstacles)})
    return env


def make_scenario(starts, goals, obstacles=()):
    return {
        "obstacles": [list(cell) for cell in obstacles],
        "starts": {f"robot_{i}": list(cell) for i, cell in enumerate(starts)},
        "goals": {f"robot_{i}": list(cell) for i, cell in enumerate(goals)},
    }


def step(env, *actions):
    return env.step(dict(zip(env.possible_agents, actions, strict=True)))


def positions(env):
    return [tuple(robot["position"]) for robot in env.snapshot()["robots"].values()]


# Configuration


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("grid_size", 1),
        ("grid_size", -1),
        ("grid_size", 5.0),
        ("grid_size", "5"),
        ("num_agents", 1),
        ("num_agents", 6),
        ("num_agents", 2.5),
        ("num_agents", "3"),
        ("max_steps", 0),
        ("max_steps", 1.5),
        ("max_steps", "5"),
        ("max_steps", True),
        ("reward_mode", "shared"),
    ],
)
def test_invalid_configuration_names_the_bad_parameter(name, value):
    with pytest.raises(ValueError, match=f"<{name}>"):
        WarehouseEnv(**{name: value})


@pytest.mark.parametrize("num_agents", [2, 3, 4, 5])
def test_robot_ids_follow_num_agents(num_agents):
    env = WarehouseEnv(num_agents=num_agents)
    assert env.possible_agents == [f"robot_{i}" for i in range(num_agents)]
    assert env.agents == []


# PettingZoo API and observations


def test_parallel_api():
    parallel_api_test(WarehouseEnv(), num_cycles=200)


def test_parallel_seed():
    parallel_seed_test(WarehouseEnv, num_cycles=200)


def test_spaces_are_stable_across_resets():
    env = WarehouseEnv()
    before = [(env.action_space(a), env.observation_space(a)) for a in env.possible_agents]
    env.reset()
    for agent, (action_space, observation_space) in zip(env.possible_agents, before, strict=True):
        assert env.action_space(agent) is action_space
        assert env.observation_space(agent) is observation_space


def test_observation_contents():
    env = make_env([(2, 1), (4, 4)], [(2, 4), (4, 4)], obstacles=[(0, 3)])
    observations = step(env, STAY, STAY)[0]
    first, second = observations["robot_0"], observations["robot_1"]

    np.testing.assert_allclose(first["position"], [0.5, 0.25])
    np.testing.assert_allclose(first["goal"], [0.5, 1.0])
    assert np.argwhere(first["obstacles"]).tolist() == [[0, 3]]
    assert np.argwhere(first["other_agents"]).tolist() == [[4, 4]]
    assert first["reached_goal"].tolist() == [0.0]
    assert second["reached_goal"].tolist() == [1.0]
    for agent, observation in observations.items():
        assert env.observation_space(agent).contains(observation)


# Scenarios


def test_default_scenario_finishes_in_one_tick():
    env = WarehouseEnv(grid_size=4, num_agents=5)
    env.reset()
    actions = {}
    for agent, robot in env.snapshot()["robots"].items():
        (row, col), (goal_row, goal_col) = robot["position"], robot["goal"]
        actions[agent] = {(-1, 0): UP, (1, 0): DOWN, (0, -1): LEFT, (0, 1): RIGHT}[
            goal_row - row, goal_col - col
        ]
    terminations = env.step(actions)[2]
    assert all(terminations.values())


def test_default_scenario_needs_two_cells_per_robot():
    with pytest.raises(ValueError, match="two cells per robot"):
        WarehouseEnv(grid_size=2, num_agents=3).reset()


GOOD_STARTS, GOOD_GOALS = [(0, 0), (4, 4)], [(0, 4), (4, 0)]


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(None, id="not-a-mapping"),
        pytest.param({}, id="missing-keys"),
        pytest.param(make_scenario([(0, 0)], GOOD_GOALS), id="missing-robot"),
        pytest.param(make_scenario([(0, 0), (0, 5)], GOOD_GOALS), id="outside-grid"),
        pytest.param(make_scenario([(0, 0), (0, 1.0)], GOOD_GOALS), id="non-integer"),
        pytest.param(make_scenario([(0, 0), (0, 0)], GOOD_GOALS), id="shared-start"),
        pytest.param(make_scenario(GOOD_STARTS, [(1, 1), (1, 1)]), id="shared-goal"),
        pytest.param(make_scenario(GOOD_STARTS, GOOD_GOALS, [(0, 0)]), id="obstacle-on-start"),
        pytest.param(make_scenario(GOOD_STARTS, GOOD_GOALS, [(0, 4)]), id="obstacle-on-goal"),
        pytest.param(make_scenario(GOOD_STARTS, GOOD_STARTS), id="already-solved"),
        pytest.param(
            make_scenario(GOOD_STARTS, GOOD_GOALS, [(0, 1), (1, 0)]), id="unreachable-goal"
        ),
    ],
)
def test_invalid_scenario_keeps_the_current_episode(scenario):
    env = WarehouseEnv(grid_size=5, num_agents=2)
    env.reset()
    before = env.snapshot()
    with pytest.raises(ValueError):
        env.reset(options={"scenario": scenario})
    assert env.snapshot() == before


# Movement, collisions, and rewards


@pytest.mark.parametrize(
    ("action", "expected"),
    [(STAY, (2, 2)), (UP, (1, 2)), (DOWN, (3, 2)), (LEFT, (2, 1)), (RIGHT, (2, 3))],
)
def test_moves(action, expected):
    env = make_env([(2, 2), (4, 4)], [(0, 0), (4, 0)])
    _, rewards, _, _, infos = step(env, action, STAY)
    assert positions(env) == [expected, (4, 4)]
    assert rewards["robot_0"] == pytest.approx(-0.01)
    assert infos["robot_0"] == {"collision_attempt": False}


@pytest.mark.parametrize(
    ("starts", "obstacles", "actions", "collisions"),
    [
        pytest.param([(0, 0), (4, 4)], [], (UP, STAY), (True, False), id="boundary"),
        pytest.param([(0, 0), (4, 4)], [(0, 1)], (RIGHT, STAY), (True, False), id="obstacle"),
        pytest.param([(2, 1), (2, 3)], [], (RIGHT, LEFT), (True, True), id="same-cell"),
        pytest.param([(2, 1), (2, 2)], [], (RIGHT, LEFT), (True, True), id="swap"),
        pytest.param([(2, 1), (2, 2)], [], (RIGHT, STAY), (True, False), id="occupied"),
    ],
)
def test_rejected_moves(starts, obstacles, actions, collisions):
    env = make_env(starts, [(4, 0), (0, 4)], obstacles)
    _, rewards, _, _, infos = step(env, *actions)
    assert positions(env) == starts
    assert env.snapshot()["tick"] == 1
    for agent, collided in zip(env.possible_agents, collisions, strict=True):
        assert infos[agent]["collision_attempt"] is collided
        assert rewards[agent] == pytest.approx(-0.11 if collided else -0.01)


def test_robot_cannot_follow_into_a_cell_being_vacated():
    env = make_env([(2, 1), (2, 2)], [(4, 0), (0, 4)])
    infos = step(env, RIGHT, RIGHT)[4]
    assert positions(env) == [(2, 1), (2, 3)]
    assert infos["robot_0"]["collision_attempt"]
    assert not infos["robot_1"]["collision_attempt"]


def test_arrived_robot_stays_and_earns_nothing_more():
    env = make_env([(0, 0), (4, 4)], [(0, 1), (4, 0)])
    rewards = step(env, RIGHT, STAY)[1]
    assert rewards["robot_0"] == pytest.approx(0.99)

    _, rewards, terminations, _, infos = step(env, DOWN, STAY)
    assert positions(env)[0] == (0, 1)
    assert rewards["robot_0"] == 0.0
    assert not infos["robot_0"]["collision_attempt"]
    assert not any(terminations.values())
    assert env.agents == env.possible_agents


def test_team_reward_is_the_mean():
    env = make_env([(0, 0), (4, 4)], [(0, 1), (4, 0)], reward_mode="team")
    rewards = step(env, RIGHT, STAY)[1]
    assert rewards == pytest.approx({"robot_0": 0.49, "robot_1": 0.49})


def shelf_trace(num_agents, reverse):
    """Play fixed random actions on a 10x10 shelf map and record everything."""
    shelves = [(row, col) for col in (2, 6) for row in range(2, 8)]
    env = make_env(
        [(1, 0), (5, 7), (0, 4), (6, 0), (9, 9)][:num_agents],
        [(9, 8), (9, 7), (8, 4), (9, 0), (0, 9)][:num_agents],
        shelves,
        grid_size=10,
        max_steps=80,
    )
    rng = random.Random(1)
    trace = [env.snapshot()]
    while env.agents:
        actions = {agent: rng.randrange(5) for agent in env.agents}
        if reverse:
            actions = dict(reversed(actions.items()))
        _, rewards, terminations, truncations, infos = env.step(actions)
        trace.append((env.snapshot(), rewards, terminations, truncations, infos))
    return trace


@pytest.mark.parametrize("num_agents", [3, 4, 5])
def test_replay_does_not_depend_on_action_order(num_agents):
    trace = shelf_trace(num_agents, reverse=False)
    assert trace == shelf_trace(num_agents, reverse=False)
    assert trace == shelf_trace(num_agents, reverse=True)


# Episode lifecycle


def test_success_on_the_last_tick_is_not_a_timeout():
    env = make_env([(0, 0), (4, 4)], [(0, 1), (4, 3)], max_steps=1)
    observations, _, terminations, truncations, _ = step(env, RIGHT, LEFT)
    assert all(terminations.values())
    assert not any(truncations.values())
    assert set(observations) == set(env.possible_agents)
    assert env.agents == []


def test_timeout_truncates():
    env = make_env([(0, 0), (4, 4)], [(0, 1), (4, 3)], max_steps=2)
    assert not any(step(env, STAY, STAY)[3].values())
    _, _, terminations, truncations, _ = step(env, STAY, STAY)
    assert all(truncations.values())
    assert not any(terminations.values())
    assert env.agents == []


def test_step_requires_an_active_episode():
    env = WarehouseEnv(num_agents=2, max_steps=1)
    with pytest.raises(RuntimeError):
        env.step({})
    env.reset()
    step(env, STAY, STAY)
    with pytest.raises(RuntimeError):
        env.step({})


@pytest.mark.parametrize(
    "actions",
    [
        {},
        {"robot_0": STAY},
        {"robot_0": STAY, "robot_1": STAY, "robot_2": STAY},
        {"robot_0": RIGHT, "robot_1": 5},
        {"robot_0": RIGHT, "robot_1": -1},
    ],
)
def test_invalid_actions_change_nothing(actions):
    env = make_env([(0, 0), (4, 4)], GOOD_GOALS)
    before = env.snapshot()
    with pytest.raises(ValueError):
        env.step(actions)
    assert env.snapshot() == before


def test_snapshot_is_an_independent_json_copy():
    env = make_env([(0, 0), (4, 4)], GOOD_GOALS, obstacles=[(2, 2)])
    snapshot = env.snapshot()
    assert json.loads(json.dumps(snapshot)) == snapshot
    snapshot["robots"]["robot_0"]["position"][0] = 3
    snapshot["obstacles"].clear()
    assert positions(env)[0] == (0, 0)
    assert env.snapshot()["obstacles"] == [[2, 2]]


def test_snapshot_requires_reset():
    with pytest.raises(RuntimeError):
        WarehouseEnv().snapshot()


def test_random_play_never_overlaps_robots_or_obstacles():
    rng = random.Random(0)
    obstacles = {(1, 1), (2, 3), (3, 1)}
    for _ in range(50):
        env = make_env(
            [(0, 0), (0, 4), (4, 0), (4, 4)],
            [(4, 4), (4, 0), (0, 4), (0, 0)],
            obstacles,
            max_steps=60,
        )
        while env.agents:
            before = positions(env)
            env.step({agent: rng.randrange(5) for agent in env.agents})
            after = positions(env)
            assert len(set(after)) == len(after)
            assert not obstacles.intersection(after)
            for (row, col), (new_row, new_col) in zip(before, after, strict=True):
                assert 0 <= new_row < 5 and 0 <= new_col < 5
                assert abs(row - new_row) + abs(col - new_col) <= 1
