"""Compare SharedPPO with a random policy and space-time A* on unseen maps.

    PYTHONPATH=src python -m marlattice.benchmark

PPO trains on one set of random maps and is tested on another set, so a good
score means it learned to navigate and did not just remember its maps.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from marlattice.envs.info_warehouse import InfoWarehouseEnv
from marlattice.evaluation import (
    Policy,
    learned_policy,
    planner_policy,
    play,
    random_policy,
    summarize,
)
from marlattice.ppo import SharedPPO
from marlattice.scenarios import Scenario, random_scenarios
from marlattice.train import code_version

GRID_SIZE = 5
MAX_STEPS = 30
TRAIN_SEED, TEST_SEED = 0, 1  # Different seeds, and shared maps are removed below.


def split_scenarios(train_maps: int, test_maps: int) -> tuple[list[Scenario], list[Scenario]]:
    """Return training and test maps with no map in both."""
    test = random_scenarios(test_maps, TEST_SEED, grid_size=GRID_SIZE, max_steps=MAX_STEPS)
    train = random_scenarios(train_maps, TRAIN_SEED, grid_size=GRID_SIZE, max_steps=MAX_STEPS)
    return [scenario for scenario in train if scenario not in test], test


def make_env(scenarios: list[Scenario]) -> InfoWarehouseEnv:
    return InfoWarehouseEnv(
        scenarios,
        show_goals=True,
        show_previous=True,
        grid_size=GRID_SIZE,
        num_agents=2,
        max_steps=MAX_STEPS,
        reward_mode="team",
    )


def score(policy_for: Callable[[Scenario], Policy], scenarios: list[Scenario]) -> dict[str, float]:
    """Play every scenario once and average the results."""
    env = make_env(scenarios)
    episodes = [summarize(play(env, policy_for(s), s)) for s in scenarios]
    extra = [
        episode["steps"] - scenario["planner_steps"]
        for episode, scenario in zip(episodes, scenarios, strict=True)
        if episode["success"]
    ]
    ticks = sum(e["steps"] for e in episodes)
    return {
        "success_rate": len(extra) / len(episodes),
        "episode_length": ticks / len(episodes),
        "arrivals_per_tick": sum(len(e["arrivals"]) for e in episodes) / ticks,  # Throughput.
        "collisions": sum(e["collisions"] for e in episodes) / len(episodes),
        # Successful episodes only. Negative means faster than the planner.
        "steps_beyond_planner": sum(extra) / len(extra) if extra else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare policies on unseen random maps.")
    parser.add_argument("--train-maps", type=int, default=2000)
    parser.add_argument("--test-maps", type=int, default=200)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark.json"))
    args = parser.parse_args()

    train_maps, test_maps = split_scenarios(args.train_maps, args.test_maps)
    brain = SharedPPO(make_env(train_maps), seed=args.seed)
    for update in range(args.updates):
        brain.optimizer.param_groups[0]["lr"] = 3e-4 * (1 - update / args.updates)
        metrics = brain.update(rollout_steps=args.rollout_steps, minibatch_size=256)
        if (update + 1) % 50 == 0:
            print(f"update {update + 1}: reward per tick {metrics['mean_step_reward']:.3f}")

    ppo = learned_policy(brain, deterministic=False)
    chance = random_policy(args.seed)
    results: dict[str, Any] = {
        "random": score(lambda s: chance, test_maps),
        "ppo, training maps": score(lambda s: ppo, train_maps[: args.test_maps]),
        "ppo, unseen maps": score(lambda s: ppo, test_maps),
        "space-time A*": score(lambda s: planner_policy(s, GRID_SIZE, MAX_STEPS), test_maps),
    }
    columns = list(results["random"])
    print(f"{'policy':<20}" + "".join(f"{column:>22}" for column in columns))
    for name, scores in results.items():
        print(f"{name:<20}" + "".join(f"{scores[column]:>22.2f}" for column in columns))
    settings = {key: value for key, value in vars(args).items() if key != "output"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"settings": settings, "results": results, **code_version()}, indent=2)
    )


if __name__ == "__main__":
    main()
