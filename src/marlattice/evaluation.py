"""Play one episode with any policy and measure how it went.

A policy here is just a function: it takes the observations dictionary and
returns the actions dictionary.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from marlattice.envs.warehouse import WarehouseEnv
from marlattice.planner import path_actions, plan_paths

Frame = dict[str, Any]
Policy = Callable[[dict[str, Any]], dict[str, int]]


def play(env: WarehouseEnv, policy: Policy, scenario: Mapping[str, Any]) -> list[Frame]:
    """Play one episode and return one frame per tick, starting with the reset.

    Frames use the format in frontend/design/README.md, so the simulator page
    can open a saved list of them.
    """
    observations, _ = env.reset(options={"scenario": scenario})
    frames = [_frame(env, "running", None)]
    while env.agents:
        actions = policy(observations)
        observations, rewards, terminations, truncations, infos = env.step(actions)
        if all(terminations.values()):
            status = "terminated"
        elif all(truncations.values()):
            status = "truncated"
        else:
            status = "running"
        collisions = {agent: info["collision_attempt"] for agent, info in infos.items()}
        last_step = {"actions": actions, "rewards": rewards, "collision_attempt": collisions}
        frames.append(_frame(env, status, last_step))
    return frames


def _frame(env: WarehouseEnv, status: str, last_step: dict[str, Any] | None) -> Frame:
    return {
        "episode_status": status,
        "max_steps": env.max_steps,
        "snapshot": env.snapshot(),
        "last_step": last_step,
    }


def summarize(frames: list[Frame]) -> dict[str, Any]:
    """Count what happened in one episode."""
    arrivals = {}  # The tick at which each robot reached its goal, if it did.
    for tick, frame in enumerate(frames):
        for agent, robot in frame["snapshot"]["robots"].items():
            if robot["reached_goal"]:
                arrivals.setdefault(agent, tick)
    return {
        "success": frames[-1]["episode_status"] == "terminated",
        "steps": len(frames) - 1,
        "arrivals": arrivals,
        "collisions": sum(sum(f["last_step"]["collision_attempt"].values()) for f in frames[1:]),
    }


def save_replay(frames: list[Frame], path: Path) -> None:
    """Save an episode for the simulator page's "Open a replay file" option."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[\n" + ",\n".join(json.dumps(frame) for frame in frames) + "\n]\n")


def learned_policy(brain: Any, *, deterministic: bool) -> Policy:
    """Let a trained SharedPPO choose for every robot."""
    return lambda observations: {
        agent: brain.act(observation, deterministic=deterministic)
        for agent, observation in observations.items()
    }


def random_policy(seed: int) -> Policy:
    """Pick every action at random."""
    rng = np.random.default_rng(seed)
    return lambda observations: {agent: int(rng.integers(5)) for agent in observations}


def planner_policy(scenario: Mapping[str, Any], grid_size: int, max_steps: int) -> Policy:
    """Follow a plan from space-time A*, or stay put if it finds none."""
    paths = plan_paths(scenario, grid_size, max_steps) or {}
    waiting = {agent: path_actions(path) for agent, path in paths.items()}

    def policy(observations: dict[str, Any]) -> dict[str, int]:
        return {
            agent: waiting[agent].pop(0) if waiting.get(agent) else 0 for agent in observations
        }

    return policy
