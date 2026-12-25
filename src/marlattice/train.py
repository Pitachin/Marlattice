"""Train SharedPPO on one map for every reward mode, information mode, and seed.

    PYTHONPATH=src python -m marlattice.train --map corridor --seeds 5

Read this file from top to bottom:
    RunConfig   the settings of one run
    make_env    settings -> environment
    evaluate    trained brain -> scores
    train       one complete run, saved to its own folder
    main        all runs, several at a time
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from marlattice.envs.info_warehouse import InfoWarehouseEnv
from marlattice.evaluation import learned_policy, play, save_replay, summarize
from marlattice.ppo import SharedPPO
from marlattice.scenarios import SCENARIO_SETS

GRID_SIZE = 5
REWARD_MODES = ("individual", "team")

# The files that can change a training result. Each run stores their hash.
TRAINING_CODE = (
    "envs/warehouse.py",
    "envs/info_warehouse.py",
    "ppo.py",
    "planner.py",
    "scenarios.py",
    "evaluation.py",
    "train.py",
)

# What each robot knows about the others, besides where they are now.
INFO_MODES = {
    "hidden": {"show_goals": False, "show_previous": False},
    "memory": {"show_goals": False, "show_previous": True},
    "visible": {"show_goals": True, "show_previous": False},
    "visible_memory": {"show_goals": True, "show_previous": True},
}


@dataclass(frozen=True)
class RunConfig:
    """The settings of one run. Equal settings give equal results."""

    map: str = "corridor"
    reward: str = "team"
    info: str = "hidden"
    seed: int = 0
    updates: int = 300  # How many times PPO collects experience and learns from it.
    rollout_steps: int = 256  # Ticks of experience per update.
    learning_rate: float = 3e-4  # At the first update. It falls in a straight line to 0.
    max_steps: int = 30  # Time limit of one episode.
    eval_episodes: int = 40  # Sampled test episodes per world.

    @property
    def name(self) -> str:
        return f"{self.map}-{self.reward}-{self.info}-seed{self.seed}"


def make_env(config: RunConfig) -> InfoWarehouseEnv:
    """Build an environment that picks world 1 or world 2 at random on each reset."""
    return InfoWarehouseEnv(
        list(SCENARIO_SETS[config.map].values()),
        **INFO_MODES[config.info],
        grid_size=GRID_SIZE,
        num_agents=2,
        max_steps=config.max_steps,
        reward_mode=config.reward,
    )


def evaluate(brain: SharedPPO, config: RunConfig) -> dict[str, dict[str, Any]]:
    """Test the brain in each world separately.

    Sampled episodes draw actions from the policy, as in training. The greedy
    episode always takes the most likely action, so one episode is enough.
    """
    env = make_env(config)
    sampled_policy = learned_policy(brain, deterministic=False)
    greedy_policy = learned_policy(brain, deterministic=True)
    scores = {}
    for world, scenario in SCENARIO_SETS[config.map].items():
        episodes = [
            summarize(play(env, sampled_policy, scenario)) for _ in range(config.eval_episodes)
        ]
        extra = [e["steps"] - scenario["optimal_steps"] for e in episodes if e["success"]]
        entered = [e["arrivals"]["robot_0"] for e in episodes if "robot_0" in e["arrivals"]]
        greedy = summarize(play(env, greedy_policy, scenario))
        scores[world] = {
            "success_rate": len(extra) / len(episodes),
            # Successful episodes only, so always read it next to success_rate.
            "extra_steps": sum(extra) / len(extra) if extra else None,
            # All episodes. A timeout counts as max_steps.
            "mean_steps": sum(e["steps"] for e in episodes) / len(episodes),
            # When robot_0 enters its goal: early means it did not let robot_1 pass.
            "robot_0_arrival": sum(entered) / len(entered) if entered else None,
            "collisions": sum(e["collisions"] for e in episodes) / len(episodes),
            "greedy_steps": greedy["steps"] if greedy["success"] else None,
        }
    return scores


def train(config: RunConfig, output: Path) -> dict[str, dict[str, Any]]:
    """Do one complete run: train, save, test. Finished runs are loaded instead."""
    folder = output / config.name
    config_file, scores_file = folder / "config.json", folder / "scores.json"
    if scores_file.exists():
        if json.loads(config_file.read_text())["config"] != asdict(config):
            raise ValueError(f"{folder} holds a run with other settings; use another --output")
        return json.loads(scores_file.read_text())

    folder.mkdir(parents=True, exist_ok=True)
    config_file.write_text(json.dumps({"config": asdict(config), **code_version()}, indent=2))

    brain = SharedPPO(make_env(config), seed=config.seed)
    with (folder / "metrics.jsonl").open("w") as metrics_file:
        for update in range(config.updates):
            share_left = 1 - update / config.updates
            brain.optimizer.param_groups[0]["lr"] = config.learning_rate * share_left
            metrics = brain.update(rollout_steps=config.rollout_steps)
            env_steps = (update + 1) * config.rollout_steps
            metrics_file.write(json.dumps({"env_steps": env_steps, **metrics}) + "\n")

    torch.save(
        {"model": brain.state_dict(), "optimizer": brain.optimizer.state_dict()},
        folder / "model.pt",
    )
    greedy_policy = learned_policy(brain, deterministic=True)
    for world, scenario in SCENARIO_SETS[config.map].items():
        frames = play(make_env(config), greedy_policy, scenario)
        save_replay(frames, folder / f"replay_{world}.json")
    scores = evaluate(brain, config)
    scores_file.write_text(json.dumps(scores, indent=2))  # Last, so it marks a finished run.
    return scores


def code_version() -> dict[str, str | None]:
    """Describe the code behind a run: the Git commit and a hash of TRAINING_CODE."""
    package = Path(__file__).parent
    digest = hashlib.sha256()
    for file in TRAINING_CODE:
        digest.update((package / file).read_bytes())
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=package, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"commit": commit, "code_sha256": digest.hexdigest(), "torch": torch.__version__}


def use_one_thread() -> None:
    """The networks are tiny, so the CPU cores are better spent on more runs."""
    torch.set_num_threads(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SharedPPO for the information experiment.")
    parser.add_argument("--map", nargs="+", choices=SCENARIO_SETS, default=list(SCENARIO_SETS))
    parser.add_argument("--reward", nargs="+", choices=REWARD_MODES, default=list(REWARD_MODES))
    parser.add_argument("--info", nargs="+", choices=INFO_MODES, default=list(INFO_MODES))
    parser.add_argument("--seeds", type=int, default=5, help="use seeds 0 to N-1")
    parser.add_argument("--updates", type=int, default=RunConfig.updates)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()

    configs = [
        RunConfig(map=map_name, reward=reward, info=info, seed=seed, updates=args.updates)
        for map_name in args.map
        for reward in args.reward
        for info in args.info
        for seed in range(args.seeds)
    ]
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, spawn, initializer=use_one_thread) as pool:
        jobs = [pool.submit(train, config, args.output) for config in configs]
        for number, (config, job) in enumerate(zip(configs, jobs, strict=True), start=1):
            rates = [f"{world} {s['success_rate']:.0%}" for world, s in job.result().items()]
            print(f"[{number}/{len(configs)}] {config.name}: {', '.join(rates)}", flush=True)


if __name__ == "__main__":
    main()
