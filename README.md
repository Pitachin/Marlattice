# Marlattice

Marlattice simulates several robots in a grid warehouse and studies how they learn to coordinate. It contains:

- a **warehouse environment** with the PettingZoo Parallel API;
- **shared-policy PPO**, where all robots learn one policy;
- a **space-time A\* planner** and an **exact solver** to compare the learned policies with;
- a **browser simulator** that plays recorded games;
- a reproducible **experiment** on when it helps to know a teammate's goal.

New here? Start with the [study guide](docs/guide.md). It explains how the parts fit together and in which order to read them.

## Install

You need Python 3.11 or later. Run this from the repository root:

```bash
python -m pip install -e ".[test,experiments]"
python -m pytest
```

## Train and look at the result

```bash
python -m marlattice.train --map corridor --reward team --info memory --seeds 1
python3 -m http.server 8000 -d frontend
```

Open <http://localhost:8000/>, choose **Open a replay file…**, and pick `runs/corridor-team-memory-seed0/replay_world_1.json`.

## Reproduce the experiments

| Command | What it does | Time on a 10-core laptop |
|---|---|---|
| `python -m marlattice.train --seeds 20` | Trains 480 policies: 3 maps × 2 reward modes × 4 information modes × 20 seeds | About 35 minutes |
| `python -m marlattice.report` | Writes `results/`: scores, tables, and the figure | Seconds |
| `python -m marlattice.benchmark` | Compares PPO, random moves, and A\* on unseen maps | About 5 minutes |

Finished training runs in `runs/` are reused, so you can stop and continue. After changing the code, pass a new `--output` folder. The results and their limits are described in [the experiment page](docs/experiment.md).

## Documentation

Read the [documentation website](https://pitachin.github.io/Marlattice/) or the source pages:

- [Study guide](docs/guide.md)
- [PPO, formula by formula](docs/ppo.md)
- [Information experiment](docs/experiment.md)
- [Environment API](docs/environment-api.md) and [Python reference](docs/reference.md)
- [Simulator](frontend/README.md)

## Build the documentation locally

Run these commands from the repository root.

```bash
python -m pip install -r requirements-docs.txt
python -m sphinx -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in your browser. Sphinx builds the site from MyST Markdown and manually maintained Python API declarations, so it can build without installing Marlattice.
