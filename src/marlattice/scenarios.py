"""Maps for the experiments: hand-made world pairs and random scenarios.

Each hand-made map has two "worlds" that differ only in robot_1's goal, so
robot_0 cannot tell them apart at the start unless it can see that goal.

``optimal_steps`` is the fewest ticks to finish when both goals are known.
``hidden_goal_steps`` is what the best possible plan needs in that world when
robot_0 cannot see the goal. Tests recompute both with ``marlattice.solver``.
``WarehouseEnv`` ignores these two keys.
"""

import random
from typing import Any

from marlattice.planner import plan_paths

Scenario = dict[str, Any]


def _worlds(
    rows: list[str], optimal_steps: tuple[int, int], hidden_goal_steps: tuple[int, int]
) -> dict[str, Scenario]:
    """Read a drawing: '#' obstacle, 'A'/'B' starts, 'a' robot_0's goal,
    '1'/'2' robot_1's goal in world 1 and world 2."""
    where = {
        mark: [row, col] for row, line in enumerate(rows) for col, mark in enumerate(line)
        if mark not in "#."
    }
    obstacles = [
        [row, col] for row, line in enumerate(rows) for col, mark in enumerate(line) if mark == "#"
    ]
    return {
        f"world_{world}": {
            "obstacles": obstacles,
            "starts": {"robot_0": where["A"], "robot_1": where["B"]},
            "goals": {"robot_0": where["a"], "robot_1": where[str(world)]},
            "optimal_steps": optimal_steps[world - 1],
            "hidden_goal_steps": hidden_goal_steps[world - 1],
        }
        for world in (1, 2)
    }


SCENARIO_SETS: dict[str, dict[str, Scenario]] = {
    # robot_0's goal is inside the corridor. An arrived robot never moves again,
    # so entering too early in world 1 blocks robot_1 for good.
    "corridor": _worlds(
        ["#####",
         "##A##",
         "B2a.1",
         "#####",
         "#####"],
        optimal_steps=(4, 1),
        hidden_goal_steps=(4, 2),
    ),
    # The same corridor with a way around. Entering too early in world 1 now
    # costs robot_1 four extra ticks instead of blocking it for good. A shorter
    # way around would be unfair: the team reward would then favor entering early.
    "detour": _worlds(
        ["#####",
         "##A##",
         "B2a.1",
         "#.#.#",
         "#...#"],
        optimal_steps=(4, 1),
        hidden_goal_steps=(4, 2),
    ),
    # Control: enough room to walk around each other, so the goal is not worth knowing.
    "open": _worlds(
        ["..a..",
         ".....",
         "A...B",
         "2....",
         "..1.."],
        optimal_steps=(4, 5),
        hidden_goal_steps=(4, 5),
    ),
}


def random_scenarios(
    amount: int,
    seed: int,
    *,
    grid_size: int = 5,
    num_agents: int = 2,
    obstacles: int = 4,
    max_steps: int = 30,
) -> list[Scenario]:
    """Return random maps that the planner can solve, so all of them are possible."""
    rng = random.Random(seed)
    cells = [[row, col] for row in range(grid_size) for col in range(grid_size)]
    agents = [f"robot_{i}" for i in range(num_agents)]
    scenarios: list[Scenario] = []
    while len(scenarios) < amount:
        blocked = rng.sample(cells, obstacles)
        free = [cell for cell in cells if cell not in blocked]
        starts, goals = rng.sample(free, num_agents), rng.sample(free, num_agents)
        scenario = {
            "obstacles": sorted(blocked),
            "starts": dict(zip(agents, starts, strict=True)),
            "goals": dict(zip(agents, goals, strict=True)),
        }
        if starts == goals:
            continue
        paths = plan_paths(scenario, grid_size, max_steps)
        if paths is not None:
            planner_steps = max(len(path) for path in paths.values()) - 1
            scenarios.append({**scenario, "planner_steps": planner_steps})
    return scenarios
