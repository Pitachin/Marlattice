"""Tests for the maps, the exact solver, and the space-time A* planner."""

from itertools import product

import pytest

from marlattice.envs.warehouse import WarehouseEnv
from marlattice.planner import path_actions, plan_paths
from marlattice.scenarios import SCENARIO_SETS, random_scenarios
from marlattice.solver import (
    TwoRobotMap,
    best_team_plan,
    hidden_goal_steps,
    optimal_steps,
)


def follow(scenario, paths, grid_size):
    """Run a plan in the real environment. Return its ticks and collisions."""
    env = WarehouseEnv(grid_size=grid_size, num_agents=len(paths), max_steps=60)
    env.reset(options={"scenario": scenario})
    actions = {agent: path_actions(path) for agent, path in paths.items()}
    collisions = 0
    while env.agents:
        _, _, terminations, _, infos = env.step(
            {agent: actions[agent].pop(0) if actions[agent] else 0 for agent in env.agents}
        )
        collisions += sum(info["collision_attempt"] for info in infos.values())
    assert all(terminations.values())
    return env.snapshot()["tick"], collisions


@pytest.mark.parametrize("name", SCENARIO_SETS)
def test_stored_steps_match_the_solver(name):
    worlds = list(SCENARIO_SETS[name].values())
    assert [w["optimal_steps"] for w in worlds] == [optimal_steps(w, 5) for w in worlds]
    assert [w["hidden_goal_steps"] for w in worlds] == hidden_goal_steps(worlds, 5)


@pytest.mark.parametrize("scenario", random_scenarios(5, seed=3, grid_size=4, obstacles=3))
def test_solver_moves_like_the_environment(scenario):
    """Compare every joint move from every reachable state."""
    rules = TwoRobotMap(scenario, 4)
    env = WarehouseEnv(grid_size=4, num_agents=2)
    for state in rules.steps_to_finish():
        if state == rules.goals:
            continue
        starts = {"robot_0": list(state[0]), "robot_1": list(state[1])}
        for actions in product(range(5), repeat=2):
            env.reset(options={"scenario": {**scenario, "starts": starts}})
            env.step(dict(zip(env.possible_agents, actions, strict=True)))
            after = [tuple(r["position"]) for r in env.snapshot()["robots"].values()]
            assert rules.move(state, actions) == tuple(after)


def test_corridor_can_deadlock_but_detour_cannot():
    # robot_0 has entered its goal while robot_1 still needs to pass.
    too_early = ((2, 2), (2, 1))
    steps = {
        name: TwoRobotMap(SCENARIO_SETS[name]["world_1"], 5).steps_to_finish()
        for name in ("corridor", "detour")
    }
    assert too_early not in steps["corridor"]
    assert steps["detour"][too_early] == 7  # Eight ticks in total instead of four.


@pytest.mark.parametrize("name", SCENARIO_SETS)
def test_team_reward_prefers_the_fewest_steps(name):
    """Otherwise extra steps would not show a mistake by the trained policy."""
    for scenario in SCENARIO_SETS[name].values():
        _, plan = best_team_plan(scenario, 5)
        assert len(plan) - 1 == scenario["optimal_steps"]


def discounted_team_reward(scenario, plans, gamma=0.99):
    env = WarehouseEnv(grid_size=5, num_agents=2, max_steps=30, reward_mode="team")
    env.reset(options={"scenario": scenario})
    total, tick = 0.0, 0
    while env.agents:
        actions = {a: plans[a][tick] if tick < len(plans[a]) else 0 for a in env.agents}
        total += gamma**tick * env.step(actions)[1]["robot_0"]
        tick += 1
    return total


def test_team_reward_of_waiting_and_entering_at_once():
    """The numbers in docs/experiment.md, played in the real environment."""
    stay, down, right = 0, 2, 4
    around = [right, down, down, right, right, 1, 1, right]
    rewards = {}
    for name in ("corridor", "detour"):
        world_1, world_2 = SCENARIO_SETS[name].values()
        after_entering = around if name == "detour" else [right]
        rewards[name] = [
            discounted_team_reward(world_1, {"robot_0": [stay] * 3 + [down], "robot_1": [right] * 4}),
            discounted_team_reward(world_1, {"robot_0": [down], "robot_1": after_entering}),
            discounted_team_reward(world_2, {"robot_0": [stay] * 2 + [down], "robot_1": [right]}),
            discounted_team_reward(world_2, {"robot_0": [down], "robot_1": [right]}),
        ]
    # World 1 waiting, world 1 entering at once, world 2 waiting, world 2 entering at once.
    assert rewards["detour"] == pytest.approx([0.9309, 0.9224, 0.9702, 0.99], abs=5e-5)
    assert rewards["corridor"][0] == pytest.approx(0.9309, abs=5e-5)
    assert rewards["corridor"][1] == pytest.approx(0.3649, abs=5e-5)

    # World 2 if robot_1 stands still for one tick to signal "you can go".
    world_2 = SCENARIO_SETS["corridor"]["world_2"]
    signal = {"robot_0": [stay, down], "robot_1": [stay, right]}
    assert discounted_team_reward(world_2, signal) == pytest.approx(0.9701, abs=5e-5)


def test_solver_reports_an_impossible_map():
    # Two robots cannot swap ends of a corridor.
    swap = {
        "obstacles": [[1, col] for col in range(3)] + [[2, col] for col in range(3)],
        "starts": {"robot_0": [0, 0], "robot_1": [0, 2]},
        "goals": {"robot_0": [0, 2], "robot_1": [0, 0]},
    }
    assert optimal_steps(swap, 3) is None
    assert plan_paths(swap, 3, 30) is None


def test_plans_work_and_never_beat_the_optimum():
    for scenario in random_scenarios(60, seed=0):
        steps, collisions = follow(scenario, plan_paths(scenario, 5, 30), 5)
        assert (steps, collisions) == (scenario["planner_steps"], 0)
        assert steps >= optimal_steps(scenario, 5)


@pytest.mark.parametrize("num_agents", [3, 4, 5])
def test_plans_for_more_robots(num_agents):
    settings = {"grid_size": 6, "num_agents": num_agents, "obstacles": 5}
    for scenario in random_scenarios(15, seed=num_agents, **settings):
        steps, collisions = follow(scenario, plan_paths(scenario, 6, 30), 6)
        assert (steps, collisions) == (scenario["planner_steps"], 0)


def test_random_scenarios_repeat_with_the_seed():
    assert random_scenarios(5, seed=1) == random_scenarios(5, seed=1)
    assert random_scenarios(5, seed=1) != random_scenarios(5, seed=2)
