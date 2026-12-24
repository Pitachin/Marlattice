from collections import Counter
from collections.abc import Mapping
from copy import copy
from typing import Any

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray
from pettingzoo import ParallelEnv
from typing import TypedDict
"""
Layout means “a tuple containing the obstacles, the starting positions, and the goals, in that order.”
ParallelEnv[str, Observation, int] tells the reader that our agent IDs are strings, each agent receives an Observation, and its action is an integer.
"""

Cell = tuple[int, int]
Layout = tuple[set[Cell], dict[str, Cell], dict[str, Cell]]
Observation = dict[str, NDArray[np.float32]]
Infos = dict[str, dict[str, Any]]
StepResult = tuple[
    dict[str, Observation],
    dict[str, float],
    dict[str, bool],
    dict[str, bool],
    Infos,
]

MOVES = (
    (0, 0), (-1,0), (1, 0), (0, -1), (0, 1)
)

class RobotState(TypedDict):
    position: Cell
    goal: Cell

class WarehouseEnv(ParallelEnv[str, Observation, int]):
    """Move robots on a square grid until all arrive or time runs out."""
    grid_size: int
    max_steps: int
    reward_mode: str
    possible_agents: list[str]
    agents: list[str]
    num_agents: int
    max_num_agents: int
    _obstacles: set[Cell]
    _robots: dict[str, RobotState]
    _tick: int

    metadata = {'name': 'marlattice_warehouse_v0', 'render_modes': []}

    def __init__(
            self, grid_size: int = 10, num_agents: int = 3,
            max_steps: int = 200, reward_mode: str = 'individual',
        ) -> None:
        """Configure the warehouse and create each robot's spaces once."""

        if not isinstance(num_agents, int) or max_steps < 1:
            raise ValueError("<max_step> must be an integer of at least 1.")
        if not isinstance(grid_size, int) or not 2 <= num_agents <= 5:
            raise ValueError("<num_agents> must be an integer from 2 to 5.")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("<max_steps> must be a positive integer")
        if reward_mode not in ("individual", "team"):
            raise ValueError("<reward_mode> must be 'individual' or 'team'")

        self.grid_size = grid_size
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.possible_agents = [f"robot_{i}" for i in range(num_agents)]
        self.agents = []
        self._tick = 0
        self._obstacles = set()
        self._robots = {}
        self._actions = {agent_id: spaces.Discrete(5) for agent_id in self.possible_agents}
        self._observations = {}

        for agent in self.possible_agents:
            self._observations[agent] = spaces.Dict(
                {
                    'position': spaces.Box(0, 1, (2, ), np.float32),
                    'goal': spaces.Box(0, 1, (2, ), np.float32),
                    'obstacles': spaces.Box(0, 1, (grid_size, grid_size), np.float32),
                    'other_agents': spaces.Box(0, 1, (grid_size, grid_size), np.float32),
                    'reached_goal': spaces.Box(0, 1, (1,), np.float32)
                }
            )

    def action_space(self, agent: str) -> spaces.Discrete:
        """
        Returns the action space associated with the specified agent.
        """
        return self._actions[agent]

    def observation_space(self, agent: str) -> spaces.Dict:
        """Return the shapes, ranges, and types of this robot's observations."""
        return self._observations[agent]

    def reset(
            self,
            seed: int | None = None,
            options: dict[str, Any] | None = None,
        ) -> tuple[dict, dict]:
        """Resets the warehouse environment and begins a new episode."""

        if self.grid_size < 2:
            raise ValueError("grid_size must be at least 2")

        if options is not None and "scenario" in options:
            obstacles, starts, goals = self._load_scenario(options["scenario"])
        else:
            obstacles, starts, goals = self._default_scenario()

        self._obstacles = obstacles
        self._robots = {
            agent: {
                'position': starts[agent],
                'goal': goals[agent],
            }
            for agent in self.possible_agents
        }
        self._tick = 0
        self.agents = self.possible_agents.copy()

        observations = {
            agent: self._observe(agent) for agent in self.agents
        }

        infos = {
            agent: {} for agent in self.agents
        }

        return observations, infos


    ####### helper #######

    def _load_scenario(self, scenario) -> Layout:
        """Validate an explicit layout before changing the current episode."""
        if not isinstance(scenario, Mapping):
            raise ValueError("scenario must be a mapping")

        raw_obstacles = scenario.get("obstacles")

        if not isinstance(raw_obstacles, list):
            raise ValueError("obstacles must be a list")

        obstacles = {self._parse_cell(cell) for cell in raw_obstacles}
        starts = self._locations(scenario.get("starts"))
        goals = self._locations(scenario.get("goals"))

        if obstacles.intersection(starts.values()) or obstacles.intersection(goals.values()):
            raise ValueError("An obstacle covers a start or goal")

        if starts == goals:
            raise ValueError("At least one robot must start away from its goal")

        for agent in self.possible_agents:
            if not self._can_reach(starts[agent], goals[agent], obstacles):
                raise ValueError(f"{agent} cannot reach its goal")

        return obstacles, starts, goals

    def _default_scenario(self) -> Layout:
        """Give each robot two adjacent cells along a snake-shaped traversal."""
        size = self.grid_size
        if size * size < 2 * len(self.possible_agents):
            raise ValueError("The default layout needs two cells per robot")
        else:
            cells: list[Cell] = []
            for row in range(size):
                columns = range(size) if row % 2 == 0 else reversed(range(size))
                cells.extend((row, col) for col in columns)
            starts: dict[str, Cell] = {}
            goals: dict[str, Cell] = {}
            for i, agent in enumerate(self.possible_agents):
                starts[agent] = cells[2 * i]
                goals[agent] = cells[2 * i + 1]
            return set(), starts, goals

    def _inside(self, cell: Cell) -> bool:
        """Return whether the cell lies within the grid."""
        row, col = cell
        return 0 <= row < self.grid_size and 0 <= col < self.grid_size

    def _parse_cell(self, value: object) -> Cell:
        """Convert an input [row, col] to a validated coordinate tuple."""
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError("Each cell must be a [row, col] list")

        row, col = value

        if type(row) is not int or type(col) is not int:
            raise ValueError("Coordinates must be integers")

        cell = (row, col)

        if not self._inside(cell):
            raise ValueError(f"Cell outside the grid: {cell}")

        return cell

    def _locations(self, value: object) -> dict[str, Cell]:
        """Read one distinct cell for every robot in a start or goal mapping.
           value is a mapping from robot IDs to its location
        """
        if not isinstance(value, Mapping) or set(value) != set(self.possible_agents):
            raise ValueError("Starts and goals must contain exactly the robot IDs")

        locations = {a: self._parse_cell(value[a]) for a in self.possible_agents}

        if len(set(locations.values())) != len(locations):
            raise ValueError("Starts must be distinct, and goals must be distinct")

        return locations

    def _can_reach(self, start: Cell, goal: Cell, obstacles: set[Cell]) -> bool:
        # Using DFS to detect whether can reach the goal
        pending_route = [start]
        seen = {start}
        while pending_route:
            cell = pending_route.pop()
            if cell == goal:
                return True
            else:
                row, col = cell
                for move_row, move_col in MOVES[1:]:
                    next_move = (row + move_row, col + move_col)
                    if (
                        self._inside(next_move)
                        and next_move not in obstacles
                        and next_move not in seen
                    ):
                        pending_route.append(next_move)
                        seen.add(next_move)
        return False


    # observation and move steps
    def _observe(self, agent: str) -> Observation:
        """
        Build the robot's observation arrays
        """
        size = self.grid_size
        robot = self._robots[agent]
        obstacles = np.zeros((size, size), dtype=np.float32)
        other_robots = np.zeros((size, size), dtype=np.float32)

        for cell in self._obstacles:
            obstacles[cell] = 1

        for other_agent_id, other_state in self._robots.items():
            if other_agent_id != agent:
                other_robots[other_state["position"]] = 1
        scale = np.float32(size - 1)

        return {
            "position": np.array(robot["position"], dtype=np.float32) / scale,
            "goal": np.array(robot["goal"], dtype=np.float32) / scale,
            "obstacles": obstacles,
            "other_agents": other_robots,
            "reached_goal": np.array([robot["position"] == robot["goal"]], dtype=np.float32),
        }



    def step(self, actions: dict[str, int]) -> StepResult:
        """Resolve one joint action and return results for every acting robot."""
        if not self.agents:
            raise RuntimeError("Call reset() to start an episode")
        if not isinstance(actions, dict) or set(actions) != set(self.agents):
            raise ValueError("Supply one action for every active robot")
        for agent, action in actions.items():
            if not self.action_space(agent).contains(action):
                raise ValueError(f"Invalid action for {agent}: {action!r}")

        occupied = {robot["position"] for robot in self._robots.values()}
        targets: dict[str, Cell] = {}
        for agent in self.agents:
            robot = self._robots[agent]
            row, col = robot["position"]
            action = 0 if robot["position"] == robot["goal"] else int(actions[agent])
            dr, dc = MOVES[action]
            targets[agent] = (row + dr, col + dc)

        # Resolve every request against the same start-of-tick occupancy.
        requests = Counter(targets.values())

        rewards: dict[str, float] = {}
        infos: Infos = {}
        for agent in self.agents:
            robot = self._robots[agent]
            old = robot["position"]
            target = targets[agent]
            blocked = target != old and (
                not self._inside(target)
                or target in self._obstacles
                or target in occupied
                or requests[target] > 1
            )
            reward = 0.0 if old == robot["goal"] else -0.01
            if blocked:
                reward -= 0.10
            else:
                robot["position"] = target
                if old != robot["goal"] and target == robot["goal"]:
                    reward += 1.0
            rewards[agent] = reward
            infos[agent] = {"collision_attempt": blocked}

        # Switch mode to team rewards
        if self.reward_mode == "team":
            mean = sum(rewards.values()) / len(self.agents)
            rewards = dict.fromkeys(self.agents, mean)

        self._tick += 1
        success = all(r["position"] == r["goal"] for r in self._robots.values())
        timed_out = self._tick >= self.max_steps and not success
        # termination means all robots succeeded.
        # truncation means time ran out first.
        # The final observations and flags are built before clearing self.agents,
        # so the trainer can still read what happened on the last tick.
        observations = {a: self._observe(a) for a in self.agents}
        terminations = dict.fromkeys(self.agents, success)
        truncations = dict.fromkeys(self.agents, timed_out)
        if success or timed_out:
            self.agents = []

        return observations, rewards, terminations, truncations, infos



    def snapshot(self) -> dict[str, Any]:
        """Return an independent, JSON-serializable copy of the current board.
        A frontend can modify a snapshot without moving a robot in the simulation.
        It reads from _robots , which retains the final positions even after agents becomes empty
        """
        if not self._robots:
            raise RuntimeError("Call reset() before taking a snapshot")
        return {
        "tick": self._tick,
        "grid_size": self.grid_size,
        "obstacles": [list(cell) for cell in sorted(self._obstacles)],
        "robots": {a: {
                        "position": list(r["position"]),
                        "goal": list(r["goal"]),
                        "reached_goal": r["position"] == r["goal"],
                        }for a, r in self._robots.items()
            },
        }

    def render(self) -> None:
        """Run headlessly. The frontend obtains its display data from snapshot()."""
        return None

    def close(self) -> None:
        """Finish using this headless environment."""
        return None
