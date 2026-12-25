"""Exact answers for small two-robot maps, to compare trained policies against.

``optimal_steps``         fewest ticks when both goals are known.
``hidden_goal_steps``     fewest average ticks when robot_0 does not know which
                          world it is in and can only watch robot_1 move.
``best_team_plan``        the plan with the highest team reward, goals known.

Steps are counted until the last robot arrives. The first two functions ignore
rewards. The third one checks that a map is fair: if the team reward preferred
a slower plan, extra steps would not show a mistake by the trained policy.
"""

from collections import deque
from collections.abc import Mapping, Sequence
from itertools import product
from math import inf
from typing import Any

from marlattice.envs.warehouse import MOVES, Cell

State = tuple[Cell, Cell]  # Positions of robot_0 and robot_1.


class TwoRobotMap:
    """The movement rules for one scenario, without rewards or a time limit."""

    def __init__(self, scenario: Mapping[str, Any], grid_size: int) -> None:
        if set(scenario["starts"]) != {"robot_0", "robot_1"}:
            raise ValueError("The solver supports exactly two robots")
        self.grid_size = grid_size
        self.obstacles = {tuple(cell) for cell in scenario["obstacles"]}
        self.start = self._pair(scenario["starts"])
        self.goals = self._pair(scenario["goals"])

    @staticmethod
    def _pair(cells: Mapping[str, Sequence[int]]) -> State:
        return tuple(cells["robot_0"]), tuple(cells["robot_1"])

    def move(self, state: State, actions: tuple[int, int]) -> State:
        """Apply both actions at once, as ``WarehouseEnv.step`` does."""
        targets = []
        for cell, goal, action in zip(state, self.goals, actions, strict=True):
            d_row, d_col = MOVES[0 if cell == goal else action]
            targets.append((cell[0] + d_row, cell[1] + d_col))
        same_target = targets[0] == targets[1]
        after = [
            cell if same_target or not self._free(target) or target in state else target
            for cell, target in zip(state, targets, strict=True)
        ]
        return after[0], after[1]

    def _free(self, cell: Cell) -> bool:
        inside = all(0 <= value < self.grid_size for value in cell)
        return inside and cell not in self.obstacles

    def steps_to_finish(self) -> dict[State, int]:
        """Fewest ticks to finish from every state reachable from the start.

        States that can no longer finish (deadlocks) are left out.
        """
        reached_from: dict[State, set[State]] = {self.start: set()}
        queue = deque([self.start])
        while queue:
            state = queue.popleft()
            for actions in product(range(5), repeat=2):
                after = self.move(state, actions)
                if after not in reached_from:
                    reached_from[after] = set()
                    queue.append(after)
                reached_from[after].add(state)

        # Walk backwards from the finished state.
        steps = {self.goals: 0} if self.goals in reached_from else {}
        queue = deque(steps)
        while queue:
            state = queue.popleft()
            for before in reached_from[state]:
                if before not in steps:
                    steps[before] = steps[state] + 1
                    queue.append(before)
        return steps


def optimal_steps(scenario: Mapping[str, Any], grid_size: int) -> int | None:
    """Return the fewest ticks to finish, or None if the map is unsolvable."""
    warehouse = TwoRobotMap(scenario, grid_size)
    return warehouse.steps_to_finish().get(warehouse.start)


def best_team_plan(
    scenario: Mapping[str, Any], grid_size: int, gamma: float = 0.99
) -> tuple[float, list[State]]:
    """Return the highest discounted team reward and the states of that plan.

    Value iteration solves V(s) = max over joint actions of r + gamma * V(s').
    Plans with equal reward are possible. The one with fewer ticks is returned.
    """
    warehouse = TwoRobotMap(scenario, grid_size)
    steps = warehouse.steps_to_finish()
    if warehouse.start not in steps:
        raise ValueError("The scenario has no solution")

    choices: dict[State, list[tuple[float, State]]] = {}
    queue = deque([warehouse.start])
    while queue:
        state = queue.popleft()
        if state in choices or state == warehouse.goals:
            continue
        choices[state] = []
        for actions in product(range(5), repeat=2):
            after = warehouse.move(state, actions)
            choices[state].append((_team_reward(warehouse, state, actions, after), after))
            queue.append(after)

    values = dict.fromkeys(choices, 0.0)
    values[warehouse.goals] = 0.0
    change = 1.0
    while change > 1e-12:
        change = 0.0
        for state, options in choices.items():
            best = max(reward + gamma * values[after] for reward, after in options)
            change = max(change, abs(best - values[state]))
            values[state] = best

    plan = [warehouse.start]
    while plan[-1] != warehouse.goals:
        options = choices[plan[-1]]
        best = max(reward + gamma * values[after] for reward, after in options)
        equal = [after for reward, after in options if reward + gamma * values[after] > best - 1e-9]
        plan.append(min(equal, key=lambda after: steps.get(after, inf)))
    return values[warehouse.start], plan


def _team_reward(
    warehouse: TwoRobotMap, state: State, actions: tuple[int, int], after: State
) -> float:
    """Return the mean of the individual rewards in docs/environment-api.md."""
    total = 0.0
    for cell, goal, action, new in zip(state, warehouse.goals, actions, after, strict=True):
        if cell == goal:
            continue
        total -= 0.01
        if action != 0 and new == cell:
            total -= 0.10
        if new == goal:
            total += 1.0
    return total / 2


def hidden_goal_steps(scenarios: Sequence[Mapping[str, Any]], grid_size: int) -> list[int]:
    """Return the ticks per world of the best plan when robot_0 can't see the goal.

    The worlds are equally likely and may differ only in robot_1's goal. The
    plan minimizes the average ticks. robot_0 remembers everything it has seen,
    and the robots agree on the plan beforehand, so robot_1 may use its moves
    as a signal.

    While every move so far looks the same in all worlds, robot_0 must act the
    same in all of them. Once two worlds look different, robot_0 can tell them
    apart and each group continues separately.
    """
    worlds = [TwoRobotMap(scenario, grid_size) for scenario in scenarios]
    first = worlds[0]
    for world in worlds:
        if (world.start, world.goals[0], world.obstacles) != (
            first.start, first.goals[0], first.obstacles
        ):
            raise ValueError("Scenarios may differ only in the goal of robot_1")
    known = [world.steps_to_finish() for world in worlds]

    # best[(state, group)]: ticks still needed in each world of an undecided group.
    best: dict[tuple[State, tuple[int, ...]], tuple[int, ...]] = {}

    def remaining(state: State, group: tuple[int, ...]) -> tuple[float, ...]:
        if len(group) == 1:
            return (known[group[0]].get(state, inf),)
        return best.get((state, group), (inf,) * len(group))

    def improve(state: State, group: tuple[int, ...]) -> tuple[float, ...]:
        """Try every joint choice for one tick and keep the best total."""
        options = [remaining(state, group)]
        for action_0 in range(5):
            for actions_1 in product(range(5), repeat=len(group)):
                after = [
                    worlds[w].move(state, (action_0, action_1))
                    for w, action_1 in zip(group, actions_1, strict=True)
                ]
                ticks: dict[int, float] = {}
                for seen in set(after):
                    same = tuple(w for w, s in zip(group, after, strict=True) if s == seen)
                    for w, left in zip(same, remaining(seen, same), strict=True):
                        done = state == worlds[w].goals
                        ticks[w] = 0 if done else 1 + left
                options.append(tuple(ticks[w] for w in group))
        return min(options, key=sum)

    everyone = tuple(range(len(worlds)))
    groups = [g for g in _subsets(everyone) if len(g) > 1]
    states = sorted(set().union(*(world.steps_to_finish() for world in worlds)))
    changed = True
    while changed:
        changed = False
        for group in groups:
            for state in states:
                better = improve(state, group)
                if sum(better) < sum(remaining(state, group)):
                    best[state, group] = better
                    changed = True
    result = remaining(first.start, everyone)
    if inf in result:
        raise ValueError("No plan finishes in every world")
    return [int(ticks) for ticks in result]


def _subsets(items: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Return all subsets, smallest first."""
    subsets: list[tuple[int, ...]] = [()]
    for item in items:
        subsets += [(*subset, item) for subset in subsets]
    return sorted(subsets, key=len)
