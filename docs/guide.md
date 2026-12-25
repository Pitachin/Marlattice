# Study guide

This page shows how the parts fit together and suggests an order for reading them. Each module is one short file with one job.

## The big picture

```text
scenarios.py               the maps
   │
   ▼
envs/warehouse.py          the rules of the game
envs/info_warehouse.py     ... plus what robots know about each other
   │
   │     ppo.py            a policy that learns from experience
   │     planner.py        a policy that searches for a plan (A*)
   │     │
   ▼     ▼
evaluation.py              play one game and score it
   │
   ├──►  train.py          train many policies  ──►  report.py
   └──►  benchmark.py      compare PPO, A*, and random moves

solver.py                  the exact best result, to compare with
```

All files are in `src/marlattice/`. Nothing in `envs/` knows about learning, and `ppo.py` works with any environment that follows the same interface.

## Reading order

| Step | Read | Question it answers | Background |
|---:|---|---|---|
| 1 | `envs/warehouse.py`, [Environment API](environment-api.md) | What happens when all robots move at once? | Python classes and dictionaries |
| 2 | `scenarios.py` | What does each map test? | None |
| 3 | `evaluation.py` | How is one game played and scored? | Functions as values |
| 4 | `planner.py` | How do you solve this without learning? | BFS and A* |
| 5 | `solver.py` | What is the best possible result? | BFS over joint states, value iteration |
| 6 | `ppo.py`, [PPO, formula by formula](ppo.md) | How does a policy improve from experience? | Probability, derivatives, PyTorch basics |
| 7 | `envs/info_warehouse.py`, `train.py`, `benchmark.py` | How is the experiment set up? | Steps 1 to 6 |
| 8 | `report.py`, [Information experiment](experiment.md) | What did we measure, and how sure are we? | Mean, bootstrap intervals |

The tests are worked examples. When a function is unclear, find its test in `tests/` and change the numbers.

## Try it

Run these from the repository root:

```bash
python -m pip install -e ".[test,experiments]"
python -m pytest
python -m marlattice.train --map corridor --reward team \
    --info memory --seeds 1
```

The last command creates `runs/corridor-team-memory-seed0/`:

| File | Contents |
|---|---|
| `config.json` | Every setting, the Git commit, and a hash of the code |
| `metrics.jsonl` | One line of training metrics per update |
| `model.pt` | The trained weights and the optimizer state |
| `scores.json` | The test results in each world |
| `replay_world_1.json`, `replay_world_2.json` | One game each, for the simulator |

To **watch** a trained policy, start the simulator with `python3 -m http.server 8000 -d frontend`, open <http://localhost:8000/>, choose **Open a replay file…**, and pick one of the replay files.

## Exercises

Make each change on your own branch, predict the result first, and then run it.

1. **Environment.** Let a robot enter a cell that another robot is leaving. Which tests fail, and which of them *should* change?
2. **Maps.** Draw a new map in `scenarios.py`. Find its `optimal_steps` by hand, then check it with `solver.optimal_steps`.
3. **Planner.** Find a map where the planner needs one step more than the solver. Why does planning one robot at a time miss the best plan?
4. **PPO.** Remove the entropy bonus. Do more seeds fail in world 1 of the corridor?
5. **Experiment.** Mix the two reward modes: $r = (1 - \alpha)\, r_\text{own} + \alpha\, r_\text{team}$. From which $\alpha$ on does robot 0 let robot 1 pass? Work out a prediction from the rewards before you train.
