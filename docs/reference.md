# Python API Reference

**Version:** `0.1.0`

For the complete behavior of the environments, see [Environment API](environment-api.md). For the formulas behind `SharedPPO`, see [PPO, formula by formula](ppo.md).

## WarehouseEnv

```{eval-rst}
.. py:class:: marlattice.envs.warehouse.WarehouseEnv(grid_size=10, num_agents=3, max_steps=200, reward_mode="individual")

   Multi-agent grid warehouse environment complying with PettingZoo's ``ParallelEnv`` protocol.

   One ``step(actions)`` advances one discrete simulation tick. The game-like continuous simulation is orchestrated by a separate runner calling ``step`` repeatedly.

   .. py:attribute:: agents
      :type: list[str]

      Identifiers of agents currently active in the episode. Empty after the final transition.

   .. py:attribute:: possible_agents
      :type: list[str]

      Fixed set of agent identifiers supported by the environment instance.

   .. py:attribute:: num_agents
      :type: int

      Number of currently active agents (``len(agents)``).

   .. py:attribute:: max_num_agents
      :type: int

      Maximum supported agent count (``len(possible_agents)``).

   .. py:method:: reset(seed=None, options=None)

      Initialize a new episode, reset agent positions and goal status, and provide initial per-agent observations.

      :param int seed: Optional reproducibility seed.
      :param dict options: Pass ``{"scenario": scenario}`` to specify obstacles, starts and goals.
      :returns: ``(observations, infos)`` keyed by agent ID.
      :rtype: tuple[dict, dict]

   .. py:method:: step(actions)

      Advance the environment one simultaneous action tick, resolving all movement conflicts from the same preceding state.

      Completed robots stay at their goals and still require an action.
      Rejected moves consume a tick and set ``infos[agent]["collision_attempt"]`` to true.
      The final tick returns all agents before the active list is cleared.

      :raises RuntimeError: If there is no active episode.
      :raises ValueError: If an action is invalid or agent IDs do not match the active list.
      :param dict actions: A mapping from each active agent ID to an integer in ``Discrete(5)``.
      :returns: ``(observations, rewards, terminations, truncations, infos)``.
      :rtype: tuple[dict, dict, dict, dict, dict]

   .. py:method:: action_space(agent)

      Return an agent's discrete action space, ``Discrete(5)``.

      :param str agent: Agent ID.
      :rtype: gymnasium.spaces.Discrete

   .. py:method:: observation_space(agent)

      Return the full-map dictionary space. All fields use float32 arrays.

      :param str agent: Agent ID.
      :rtype: gymnasium.spaces.Dict

   .. py:method:: snapshot()

      Return an independent JSON-compatible copy of the board, including the final tick.
      Each robot has integer position and goal coordinates and a Boolean ``reached_goal``.

      :raises RuntimeError: If the environment has never been reset.
      :rtype: dict

   .. py:method:: render()

      Return ``None`` in this headless environment.

   .. py:method:: close()

      Release environment resources, if any.

   .. py:method:: state()

      Optional future extension for centralized-training algorithms. **Not required in v0.1.**
```

## InfoWarehouseEnv

```{eval-rst}
.. py:class:: marlattice.envs.info_warehouse.InfoWarehouseEnv(scenarios, *, show_goals=False, show_previous=False, **kwargs)

   A ``WarehouseEnv`` that draws a random scenario on each reset and can show each robot the goals and previous cells of the others. ``kwargs`` are passed to ``WarehouseEnv``.
```

## SharedPPO

```{eval-rst}
.. py:class:: marlattice.ppo.SharedPPO(env, *, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2, seed=None, reset_options=None, device="cpu")

   One actor and one critic that every robot uses with its own observation.

   .. py:method:: update(*, rollout_steps=128, epochs=4, minibatch_size=64)

      Collect new experience, learn from it, and return training metrics.

      :rtype: dict[str, float]

   .. py:method:: act(observation, *, deterministic=True)

      Choose an action for one robot. ``deterministic=True`` takes the most likely action.

      :rtype: int
```

## Maps, planning, and evaluation

```{eval-rst}
.. py:data:: marlattice.scenarios.SCENARIO_SETS
   :type: dict[str, dict[str, dict]]

   The hand-made maps ``corridor``, ``detour`` and ``open``, each with ``world_1`` and ``world_2``.

.. py:function:: marlattice.scenarios.random_scenarios(amount, seed, *, grid_size=5, num_agents=2, obstacles=4, max_steps=30)

   Return random maps that the planner can solve.

.. py:function:: marlattice.planner.plan_paths(scenario, grid_size, max_steps)

   Plan every robot with prioritized space-time A*. Return a path per robot, or ``None``.

.. py:function:: marlattice.solver.optimal_steps(scenario, grid_size)

   Return the fewest ticks until both robots arrive, or ``None`` if that is impossible. Two robots only.

.. py:function:: marlattice.solver.hidden_goal_steps(scenarios, grid_size)

   Return the ticks per world of the best plan when robot 0 cannot see the goal of robot 1.

.. py:function:: marlattice.solver.best_team_plan(scenario, grid_size, gamma=0.99)

   Return the highest discounted team reward and the states of that plan.

.. py:function:: marlattice.evaluation.play(env, policy, scenario)

   Play one episode and return its frames. A policy is a function from observations to actions.

.. py:function:: marlattice.evaluation.summarize(frames)

   Return the success, steps, arrival ticks, and collision attempts of one episode.
```

## Action encoding

| Value | Action | Change in `(row, col)` |
|---:|---|---|
| `0` | Stay | `(0, 0)` |
| `1` | Up | `(-1, 0)` |
| `2` | Down | `(+1, 0)` |
| `3` | Left | `(0, -1)` |
| `4` | Right | `(0, +1)` |

## Example

```python
from marlattice.envs.warehouse import WarehouseEnv

env = WarehouseEnv(grid_size=10, num_agents=3, max_steps=200)
observations, infos = env.reset(seed=42)
while env.agents:
    actions = {
        agent: env.action_space(agent).sample()
        for agent in env.agents
    }
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.close()
```
