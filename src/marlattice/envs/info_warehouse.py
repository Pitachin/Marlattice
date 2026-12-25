"""Warehouse variant with random scenarios and switchable observations."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from gymnasium import spaces

from marlattice.envs.warehouse import Cell, Observation, StepResult, WarehouseEnv


class InfoWarehouseEnv(WarehouseEnv):
    """Draw a scenario on each reset and control what robots know of each other.

    Observations gain two ``(N, N)`` maps of the other robots: ``other_goals``
    and ``previous_agents`` (their cells one tick ago). A map stays all zeros
    when its switch is off, so every condition trains a network of the same size.
    """

    metadata = {"name": "marlattice_info_warehouse_v0", "render_modes": []}

    def __init__(
        self,
        scenarios: Sequence[Mapping[str, Any]],
        *,
        show_goals: bool = False,
        show_previous: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not scenarios:
            raise ValueError("<scenarios> must contain at least one scenario")
        for scenario in scenarios:
            self._load_scenario(scenario)
        self.scenarios = tuple(scenarios)
        self.show_goals = show_goals
        self.show_previous = show_previous
        self._rng = np.random.default_rng()
        self._previous: dict[str, Cell] = {}

        size = self.grid_size
        for agent in self.possible_agents:
            self._observations[agent] = spaces.Dict(
                {
                    **self._observations[agent].spaces,
                    "other_goals": spaces.Box(0, 1, (size, size), np.float32),
                    "previous_agents": spaces.Box(0, 1, (size, size), np.float32),
                }
            )

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict, dict]:
        """Start an episode on a random scenario, or on ``options["scenario"]``."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = dict(options or {})
        if "scenario" not in options:
            options["scenario"] = self.scenarios[self._rng.integers(len(self.scenarios))]
        previous, self._previous = self._previous, {}
        try:
            return super().reset(seed=seed, options=options)
        except ValueError:
            self._previous = previous
            raise

    def step(self, actions: dict[str, int]) -> StepResult:
        previous = self._previous
        self._previous = {agent: robot["position"] for agent, robot in self._robots.items()}
        try:
            return super().step(actions)
        except (RuntimeError, ValueError):
            self._previous = previous
            raise

    def _observe(self, agent: str) -> Observation:
        observation = super()._observe(agent)
        shape = (self.grid_size, self.grid_size)
        other_goals = np.zeros(shape, dtype=np.float32)
        previous_agents = np.zeros(shape, dtype=np.float32)
        for other, robot in self._robots.items():
            if other == agent:
                continue
            if self.show_goals:
                other_goals[robot["goal"]] = 1
            if self.show_previous and other in self._previous:
                previous_agents[self._previous[other]] = 1
        return {**observation, "other_goals": other_goals, "previous_agents": previous_agents}
