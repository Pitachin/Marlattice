# Marlattice Documentation

**Simulate. Learn. Coordinate.**

Marlattice is a small platform for simulating several robots in a warehouse and testing how they can learn to coordinate. It has a grid environment with the PettingZoo Parallel API, a PPO implementation, a search-based planner, an exact solver, and a browser simulator.

> **Status:** Version 0.1 is implemented and covered by automated tests. The team has not yet approved all [design decisions](environment-api.md#design-decisions-pending-review), so rules and rewards may still change.

## Learn how it works

- [Study guide](guide.md): how the modules fit together, a reading order, and exercises.
- [PPO, formula by formula](ppo.md): the mathematics behind the learning algorithm, with a worked example.
- [Information experiment](experiment.md): the question, the maps, the results, and their limits.

## Look things up

- [Environment API specification](environment-api.md): full behavior, observation/action schema, rewards, collisions and tests.
- [Python API reference](reference.md): classes, functions and signatures.

```{toctree}
:maxdepth: 3
:caption: Documentation
:hidden:

guide
ppo
experiment
environment-api
reference
```

## Underlying standards

- [PettingZoo Parallel API](https://pettingzoo.farama.org/api/parallel/)
- [Gymnasium Spaces](https://gymnasium.farama.org/api/spaces/)
- [PettingZoo Environment Tests](https://pettingzoo.farama.org/content/environment_tests/)
