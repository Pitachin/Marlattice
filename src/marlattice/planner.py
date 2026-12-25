"""Prioritized space-time A*: a classical baseline that plans every robot's path.

Robots are planned one after another. Each new robot searches over (cell, tick)
and must stay out of the way of the robots already planned. Every priority
order is tried and the best plan is kept. Plans are always valid, but they are
not always the shortest possible.
"""

import heapq
from collections import deque
from collections.abc import Mapping
from itertools import count, permutations
from typing import Any

from marlattice.envs.warehouse import MOVES, Cell

Path = list[Cell]  # The robot's cell at tick 0, 1, 2, ... until it arrives.


def plan_paths(
    scenario: Mapping[str, Any], grid_size: int, max_steps: int
) -> dict[str, Path] | None:
    """Return one path per robot that finishes within max_steps, or None."""
    obstacles = {tuple(cell) for cell in scenario["obstacles"]}
    starts = {agent: tuple(cell) for agent, cell in scenario["starts"].items()}
    goals = {agent: tuple(cell) for agent, cell in scenario["goals"].items()}
    distances = {agent: _distances(goals[agent], obstacles, grid_size) for agent in goals}

    best, best_cost = None, None
    for order in permutations(starts):
        paths: dict[str, Path] = {}
        for agent in order:
            path = _plan_one(
                starts[agent], goals[agent], distances[agent], list(paths.values()), max_steps
            )
            if path is None:
                break
            paths[agent] = path
        else:
            lengths = [len(path) - 1 for path in paths.values()]
            cost = (max(lengths), sum(lengths))
            if best_cost is None or cost < best_cost:
                best, best_cost = {agent: paths[agent] for agent in starts}, cost
    return best


def path_actions(path: Path) -> list[int]:
    """Convert a path to WarehouseEnv actions, one per tick."""
    return [
        MOVES.index((after[0] - before[0], after[1] - before[1]))
        for before, after in zip(path, path[1:])
    ]


def _distances(goal: Cell, obstacles: set[Cell], grid_size: int) -> dict[Cell, int]:
    """Steps from every connected free cell to the goal, ignoring other robots."""
    distances = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for d_row, d_col in MOVES[1:]:
            near = (cell[0] + d_row, cell[1] + d_col)
            if (
                0 <= near[0] < grid_size
                and 0 <= near[1] < grid_size
                and near not in obstacles
                and near not in distances
            ):
                distances[near] = distances[cell] + 1
                queue.append(near)
    return distances


def _at(path: Path, tick: int) -> Cell:
    """An arrived robot stays on the last cell of its path."""
    return path[min(tick, len(path) - 1)]


def _allowed(cell: Cell, target: Cell, tick: int, others: list[Path]) -> bool:
    """Check one move against the WarehouseEnv collision rules."""
    for other in others:
        now, later = _at(other, tick), _at(other, tick + 1)
        if later in (cell, target):  # Same target, or it needs the cell we are leaving.
            return False
        if target != cell and now == target:  # Occupied when the tick starts.
            return False
    return True


def _plan_one(
    start: Cell, goal: Cell, distances: dict[Cell, int], others: list[Path], max_steps: int
) -> Path | None:
    """Find the earliest arrival that never disturbs the paths in ``others``."""
    # From this tick on, no earlier robot crosses the goal, so we may stay there.
    goal_free_from = max(
        (tick + 1 for other in others for tick, cell in enumerate(other) if cell == goal),
        default=0,
    )
    if start not in distances:
        return None
    if start == goal and goal_free_from > 0:  # It never moves, and someone needs its cell.
        return None
    tie = count()
    queue = [(distances[start], next(tie), start, 0)]
    came_from: dict[tuple[Cell, int], Cell | None] = {(start, 0): None}
    while queue:
        _, _, cell, tick = heapq.heappop(queue)
        if cell == goal:
            path = [cell]
            while (previous := came_from[cell, tick]) is not None:
                cell, tick = previous, tick - 1
                path.append(cell)
            return path[::-1]
        if tick == max_steps:
            continue
        for d_row, d_col in MOVES:
            target = (cell[0] + d_row, cell[1] + d_col)
            state = (target, tick + 1)
            if target not in distances or state in came_from:
                continue
            # Entering the goal is final, so it must stay clear from then on.
            if target == goal and tick + 1 < goal_free_from:
                continue
            if _allowed(cell, target, tick, others):
                came_from[state] = cell
                estimate = tick + 1 + distances[target]
                heapq.heappush(queue, (estimate, next(tie), target, tick + 1))
    return None
