# Information experiment

**When does it help a robot to know its teammate's goal, and how many steps does it save?**

This page separates what was measured or proved from what is only a guess. Read [PPO, formula by formula](ppo.md) first if you want to know how the policies learn.

## The situation

Robot A (`robot_0`) starts in a side pocket. Its goal `a` lies in a corridor that robot B (`robot_1`) may need to pass. An arrived robot never moves again. Each episode is one of two **worlds** with equal probability, and they differ only in B's goal:

```text
corridor          detour            open

# # # # #         # # # # #         . . a . .
# # A # #         # # A # #         . . . . .
B 2 a . 1         B 2 a . 1         A . . . B
# # # # #         # . # . #         2 . . . .
# # # # #         # . . . #         . . 1 . .
```

- **World 1:** B goes to `1`. In the corridor and the detour it must pass `a`, so A should wait.
- **World 2:** B goes to `2`. A can enter at once.

At the start both worlds look the same to A, unless it can see B's goal.

| Map | If A enters too early in world 1 | Fewest steps (world 1, world 2) | Fewest steps when A cannot see the goal |
|---|---|---|---|
| `corridor` | B is blocked for good | 4, 1 | 4, 2 |
| `detour` | B needs 8 steps instead of 4 | 4, 1 | 4, 2 |
| `open` | Nothing, there is room to walk around | 4, 5 | 4, 5 |

The solver computes these numbers exactly, and the tests check them. The last column assumes that A remembers everything and that both robots agreed on a plan.

## What we vary

**Reward.** With `individual`, each robot gets its own reward. With `team`, both get the average.

**Information.** Every condition shows both current positions, A's own goal, and the obstacles. It adds:

| Condition | B's goal | B's position one tick ago |
|---|---|---|
| `hidden` | No | No |
| `memory` | No | Yes |
| `visible` | Yes | No |
| `visible_memory` | Yes | Yes |

**Why memory is a separate condition.** The policy sees only the current observation. When B stands next to `a`, A cannot tell whether B has just arrived there or has stopped for good. A policy without memory must give both cases the same action probabilities. Comparing `hidden` with `visible` would mix this problem with the missing goal. **The clean comparison is `memory` against `visible_memory`,** because the two differ only in the goal.

## What we measure

- **Success rate:** the share of episodes in which both robots arrive within 30 ticks.
- **Extra steps:** ticks until the last robot arrives, minus the fewest possible. Only successful episodes count, so it is not reported when fewer than 90% succeed.
- **A's arrival:** the tick at which A enters its goal. In world 1, early means that it did not let B pass. This works even when B never arrives.

Each policy is tested in 40 episodes per world with actions drawn from the policy. The random seed is the unit of evidence: 20 seeds per condition, with 95% bootstrap intervals over seeds.

## Is the reward consistent with the metric?

If the team reward preferred a slower plan, extra steps would not show a mistake. The table gives the discounted team reward ($\gamma = 0.99$) of simple plans, played in the real environment with the 30-tick limit used in training:

| Plan | Corridor | Detour |
|---|---:|---:|
| World 1, A waits for B | 0.9309 | 0.9309 |
| World 1, A enters at once | 0.3649 | 0.9224 |
| World 2, A waits until B has clearly stopped | 0.9702 | 0.9702 |
| World 2, A enters at once | 0.9900 | 0.9900 |

- **Goals known:** the plan with the highest team reward is also the fastest on every map. The tests check this with value iteration.
- **Individual reward:** in world 1, A gets $0.99$ for entering at once. Waiting three ticks gives $-0.01(1 + \gamma + \gamma^2) + 0.99\gamma^3 = 0.9309$. A selfish robot should therefore never wait, **even if it knows B's goal**.
- **Goals hidden, corridor:** averaged over both worlds, waiting earns 0.951 and entering at once 0.677. Waiting is clearly better.
- **Goals hidden, detour:** waiting earns 0.951 and entering at once 0.956. The reward slightly favors the gamble, although waiting takes fewer steps on average. Keep this in mind when you compare the two maps.
- **Signalling does not pay.** Without the goal, the fastest plan for world 2 takes 2 steps: B stands still for one tick to say "you can go". Its reward is 0.9701, against 0.9702 for the 3-step plan in which A simply waits and watches. The reward gives no reason to learn the signal.

## Results

480 policies were trained: 3 maps × 2 rewards × 4 information conditions × 20 seeds.

![Extra steps for every map, reward, and information condition](../results/extra_steps.png)

Gray text replaces the dots where fewer than 90% of the episodes succeed. The full tables are in `results/tables.md`, and the scores of every run are in `results/scores.csv`.

### Measured

**1. With the individual reward, A does not let B pass, whatever it knows.** In world 1 on `corridor` and `detour`, A enters its goal at tick 1.0 on average under all four information conditions. On `corridor`, fewer than 1% of the episodes succeed.

**2. With the team reward, A lets B pass, whatever it knows.** In world 1 on the same two maps, every seed of every condition waits: A enters at tick 3.9 or later on average, and at least 95% of the episodes succeed.

**3. With the team reward, knowing the goal saves about two steps, and only in world 2.** The table shows extra steps under `memory` minus extra steps under `visible_memory`, with 95% intervals:

| Map, team reward | World 1 | World 2 |
|---|---:|---:|
| `corridor` | -0.01 (-0.13 to 0.09) | **2.03 (2.00 to 2.07)** |
| `detour` | 0.01 (0.00 to 0.02) | **1.96 (1.89 to 2.01)** |
| `open` | 0.00 (-0.05 to 0.07) | -0.05 (-0.12 to 0.02) |

Without the goal, A waits until it sees that B has stopped. In world 1 it has to wait anyway, so the goal saves nothing there.

**4. Without memory, the saving looks three times larger.** Comparing `hidden` with `visible` gives 6.46 steps on `corridor` and 6.21 on `detour` in world 2. Most of that comes from the missing memory and not from the missing goal.

**5. On the open map, neither the reward nor the information matters much.** All episodes succeed, and every condition averages at most 0.15 extra steps.

### Computed exactly

- A selfish A gains nothing by waiting in world 1, even when it knows B's goal (see the reward section above). This agrees with result 1.
- **The goal is worth one step to a perfect team, but two steps to the trained policies.** In world 2, the solver needs 2 steps without the goal and 1 step with it. The trained `memory` policies need 3. They do not use the signal of standing still, and the reward gives them no reason to.

### Not shown by this experiment

These are guesses or open questions. Each needs its own test.

- **Why B often gets stuck on `detour` with the individual reward.** Almost every seed succeeds either always or never in world 1. The number of seeds that succeed is 10, 9, 9, and 6 of 20 for `hidden`, `memory`, `visible`, and `visible_memory`. One guess is that B rarely finds the 8-step way by chance during training. The differences between these four counts are too small to rank the conditions.
- **Why the team policies wait on `detour` without the goal,** although the gamble earns slightly more (0.956 against 0.951). One guess is that early in training B does not know the long way yet, so blocking it costs more than it would later.
- **Whether a small bonus for speed would teach the signal.** The reward was not varied beyond `individual` and `team`.
- **Whether any of this holds elsewhere:** larger maps, more robots, other learning algorithms, or networks with real memory.

### Limits

- Three small hand-made maps, two robots, and two worlds per map. Policies are tested on the same worlds they were trained on.
- A sees B's previous position only. This is the smallest memory that solves these maps, not a general one.
- The intervals describe the variation between training seeds. They say nothing about other maps.
- The maps and training settings were chosen after pilot runs that shared some seeds with the final runs. Three maps were rejected: a doorway map on which no policy succeeded in world 1, a detour so short that the team reward preferred not to wait, and a detour so long that B never learned it with the individual reward.
- The 90% rule for extra steps was 50% before the final runs. It was changed after seeing the results, because one condition had 50.1% success and appeared in the figure while similar ones with 45% did not. It affects only that cell (`detour`, `individual`, `hidden`, world 1). Its average was 4.71 extra steps, from the 11 seeds with at least one success.

## Benchmark on unseen maps

A separate check asks whether the PPO implementation can learn more than three fixed maps. It trains on 2000 random 5×5 maps (two robots, four obstacles, team reward, goals and memory visible) and is tested on 200 maps that it never saw. The table gives the lowest and highest value over three training seeds.

| Policy | Success | Episode length | Collisions per episode |
|---|---:|---:|---:|
| Random actions | 14.5–15.5% | 27.5–27.9 | 13.2–13.5 |
| PPO, maps from training | 81.5–83.0% | 13.3–14.4 | 6.8–7.2 |
| PPO, unseen maps | 72.5–77.0% | 15.1–15.7 | 8.9–9.3 |
| Space-time A* | 100% | 4.7 | 0 |

- **Measured:** PPO does far better than random actions, including on unseen maps, and far worse than the planner.
- **Limits:** three seeds, one map size, and one training length. PPO's actions are drawn from the policy, as in training. The planner sees the whole map and controls both robots, so it is a reference point and not a fair competitor.

The raw numbers are in `results/benchmark_seed0.json` to `benchmark_seed2.json`.

## Reproduce it

```bash
python -m marlattice.train --seeds 20
python -m marlattice.report
python -m marlattice.benchmark
```

Equal settings give equal results on the same machine and PyTorch version. Other versions can change single runs. Each run stores its settings, the Git commit, and a hash of the code that affects training.
