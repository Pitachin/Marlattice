"""Tests for InfoWarehouseEnv, evaluation, training runs, and the report."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from marlattice.envs.info_warehouse import InfoWarehouseEnv
from marlattice.evaluation import planner_policy, play, random_policy, summarize
from marlattice.scenarios import SCENARIO_SETS

STAY, UP, DOWN, LEFT, RIGHT = range(5)
CORRIDOR = SCENARIO_SETS["corridor"]
WORLD_1, WORLD_2 = CORRIDOR["world_1"], CORRIDOR["world_2"]


def make_env(**kwargs):
    return InfoWarehouseEnv([WORLD_1, WORLD_2], grid_size=5, num_agents=2, **kwargs)


def cells(board):
    return [tuple(cell) for cell in np.argwhere(board).tolist()]


def test_parallel_api():
    parallel_api_test(make_env(show_goals=True, show_previous=True), num_cycles=200)


def test_worlds_differ_only_when_goals_are_shown():
    for show_goals in (False, True):
        env = make_env(show_goals=show_goals, show_previous=True)
        first, second = (
            env.reset(options={"scenario": world})[0]["robot_0"] for world in (WORLD_1, WORLD_2)
        )
        same = all(np.array_equal(first[key], second[key]) for key in first)
        assert same is not show_goals


def test_goal_and_previous_maps():
    env = make_env(show_goals=True, show_previous=True)
    observations, _ = env.reset(options={"scenario": WORLD_1})
    assert cells(observations["robot_0"]["other_goals"]) == [(2, 4)]
    assert cells(observations["robot_1"]["other_goals"]) == [(2, 2)]
    assert cells(observations["robot_0"]["previous_agents"]) == []

    observations = env.step({"robot_0": STAY, "robot_1": RIGHT})[0]
    assert cells(observations["robot_0"]["previous_agents"]) == [(2, 0)]
    assert cells(observations["robot_0"]["other_agents"]) == [(2, 1)]

    with pytest.raises(ValueError):
        env.step({})
    observations = env.step({"robot_0": STAY, "robot_1": STAY})[0]
    assert cells(observations["robot_0"]["previous_agents"]) == [(2, 1)]

    observations, _ = env.reset(options={"scenario": WORLD_1})
    assert cells(observations["robot_0"]["previous_agents"]) == []


def test_maps_stay_empty_when_switched_off():
    env = make_env()
    env.reset(options={"scenario": WORLD_1})
    for observation in env.step({"robot_0": STAY, "robot_1": RIGHT})[0].values():
        assert not observation["other_goals"].any()
        assert not observation["previous_agents"].any()


def test_seed_repeats_the_scenario_sequence():
    def sequence(env, seed):
        env.reset(seed=seed)
        goals = []
        for _ in range(30):
            goals.append(tuple(env.snapshot()["robots"]["robot_1"]["goal"]))
            env.reset()
        return goals

    env = make_env()
    first = sequence(env, 7)
    assert set(first) == {(2, 4), (2, 1)}
    assert sequence(env, 7) == first
    assert sequence(make_env(), 7) == first
    assert sequence(env, 8) != first


def test_bad_scenarios_are_rejected_at_construction():
    with pytest.raises(ValueError, match="<scenarios>"):
        InfoWarehouseEnv([], grid_size=5, num_agents=2)
    with pytest.raises(ValueError):
        InfoWarehouseEnv([WORLD_1, {**WORLD_2, "goals": {}}], grid_size=5, num_agents=2)


def test_replays_follow_the_simulator_contract():
    """Check frames with the frontend's own validator."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "frontend" / "fixtures"))
    from validate_frames import validate_replay

    env = make_env()
    plan = planner_policy(WORLD_1, 5, 30)
    for policy, success in ((plan, True), (random_policy(0), False)):
        frames = play(env, policy, WORLD_1)
        assert validate_replay(json.loads(json.dumps(frames))) == []
        summary = summarize(frames)
        assert summary["success"] is success
        assert summary["steps"] == len(frames) - 1
    assert summarize(play(env, planner_policy(WORLD_1, 5, 30), WORLD_1)) == {
        "success": True, "steps": 4, "arrivals": {"robot_1": 4, "robot_0": 4}, "collisions": 0
    }


def test_training_run_is_saved_reproducible_and_reused(tmp_path):
    torch = pytest.importorskip("torch")
    from marlattice.ppo import SharedPPO
    from marlattice.train import RunConfig, make_env, train

    config = RunConfig(info="visible", updates=2, rollout_steps=32, eval_episodes=3)
    scores = train(config, tmp_path / "a")
    folder = tmp_path / "a" / config.name
    assert set(scores) == {"world_1", "world_2"}
    assert json.loads((folder / "scores.json").read_text()) == scores
    assert len((folder / "metrics.jsonl").read_text().splitlines()) == 2
    assert train(config, tmp_path / "b") == scores

    brain = SharedPPO(make_env(config))
    brain.load_state_dict(torch.load(folder / "model.pt")["model"])

    saved = (folder / "model.pt").stat().st_mtime_ns
    assert train(config, tmp_path / "a") == scores
    assert (folder / "model.pt").stat().st_mtime_ns == saved
    with pytest.raises(ValueError, match="other settings"):
        train(RunConfig(info="visible", updates=3), tmp_path / "a")


def test_report_statistics():
    pytest.importorskip("torch")
    from marlattice.report import bootstrap_difference, bootstrap_mean, select

    assert bootstrap_mean(np.array([2.0, 2.0, 2.0])) == (2.0, 2.0, 2.0)
    mean, low, high = bootstrap_mean(np.arange(20.0))
    # The normal approximation gives 9.5 +- 1.96 * 5.77 / sqrt(20) = 6.97 to 12.03.
    assert mean == 9.5
    assert low == pytest.approx(6.97, abs=0.2) and high == pytest.approx(12.03, abs=0.2)
    assert bootstrap_difference(np.array([3.0, 3.0]), np.array([1.0, 1.0])) == (2.0, 2.0, 2.0)

    rows = [{"map": "a", "extra_steps": 1.0}, {"map": "a", "extra_steps": None},
            {"map": "b", "extra_steps": 5.0}]
    assert select(rows, "extra_steps", map="a").tolist() == [1.0]


def test_report_hides_extra_steps_when_many_episodes_fail(tmp_path):
    pytest.importorskip("torch")
    from marlattice.report import write_tables

    rows = [
        {"map": "corridor", "reward": "team", "info": info, "world": "world_2",
         "success_rate": success, "extra_steps": extra, "robot_0_arrival": 1.0}
        for info, success, extra in (
            ("memory", 1.0, 2.0), ("visible_memory", 0.95, 0.0),
            ("hidden", 0.85, 3.0), ("visible", 1.0, 0.0),
        )
    ]
    write_tables(rows, tmp_path / "tables.md")
    table = (tmp_path / "tables.md").read_text()
    assert "| corridor | team | memory | 2 | 1 | 100% | 2.00 (2.00 to 2.00) |" in table
    assert "| corridor | team | hidden | 2 | 1 | 85% | too few successes |" in table
    knowing_the_goal, without_memory = table.split("Value of knowing the goal")[1].split("The same")
    assert "| corridor | team | too few successes | 2.00 (2.00 to 2.00) |" in knowing_the_goal
    assert "| corridor | team | too few successes | too few successes |" in without_memory
