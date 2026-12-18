"""Record a replay file from the real WarehouseEnv for the simulator UI (#15).

Usage (from the repository root, with numpy, gymnasium and pettingzoo installed):

    python frontend/tools/record_replay.py --scenario demo
    python frontend/tools/record_replay.py --scenario default --robots 3
    python frontend/tools/record_replay.py --scenario demo --compare frontend/fixtures/replay_demo.json

The script is the runner from frontend/design/README.md: it drives the
environment only through its public API (reset(), step(), snapshot()) and
writes the frames it gets back as a JSON list. The UI then plays that file
without touching the environment. Policies only read the latest frame.

Scenarios:
  default  The environment's built-in layout (no obstacles). Every robot is
           one move from its goal, so the episode ends after one tick.
  demo     The 4-robot shelf layout from fixtures/make_replay.py, driven by
           the same scripted plans. It shows a shelf bump, a vertex conflict
           and an occupied-cell block. It needs an explicit scenario, which
           the current WarehouseEnv cannot load yet (see #18, _can_reach()).
"""

import argparse
import json
import os
import signal
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "frontend" / "fixtures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FIXTURES))

from make_replay import DEMO, LETTERS, PLANS, write  # noqa: E402
from validate_frames import validate_replay  # noqa: E402

DELTAS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
RESET_TIMEOUT_S = 3


def static_block(snapshot, rid, action):
    """True if `action` would hit the wall or a shelf, judged from a snapshot."""
    n, (r, c) = snapshot["grid_size"], snapshot["robots"][rid]["position"]
    dr, dc = DELTAS[action]
    target = [r + dr, c + dc]
    return not (0 <= target[0] < n and 0 <= target[1] < n) or target in snapshot["obstacles"]


class PlanPolicy:
    """Scripted plans with the retry rule used by make_replay.py.

    A move rejected because of another robot is retried; when several robots
    are rejected on the same tick, the lower-index robot retries first and the
    others wait one tick. A move into a shelf or the wall is not retried."""

    def __init__(self, plans):
        self.plans = {rid: [LETTERS[ch] for ch in plan] for rid, plan in plans.items()}
        self.cursor = {rid: 0 for rid in self.plans}
        self.waiting = set()
        self.from_plan = set()
        self.static = {}

    def act(self, frame):
        last = frame["last_step"]
        if last is not None:  # account for the previous tick
            ids = list(frame["snapshot"]["robots"])
            blocked = [r for r in ids if last["collision_attempt"][r] and not self.static[r]]
            for rid in self.from_plan:
                if rid not in blocked:
                    self.cursor[rid] += 1
            self.waiting = set(blocked[1:])
        snap, actions = frame["snapshot"], {}
        self.from_plan = set()
        for rid, robot in snap["robots"].items():
            plan = self.plans[rid]
            if robot["reached_goal"] or rid in self.waiting or self.cursor[rid] >= len(plan):
                actions[rid] = 0
            else:
                actions[rid] = plan[self.cursor[rid]]
                self.from_plan.add(rid)
        self.static = {rid: static_block(snap, rid, a) for rid, a in actions.items()}
        return actions


class GreedyPolicy:
    """Shortest-path move for every robot, ignoring the others."""

    def act(self, frame):
        snap = frame["snapshot"]
        n, blocked = snap["grid_size"], {tuple(c) for c in snap["obstacles"]}
        actions = {}
        for rid, robot in snap["robots"].items():
            if robot["reached_goal"]:
                actions[rid] = 0
                continue
            dist = bfs(n, blocked, tuple(robot["goal"]))
            r, c = robot["position"]
            options = [a for a in range(1, 5) if (r + DELTAS[a][0], c + DELTAS[a][1]) in dist]
            actions[rid] = min(options, key=lambda a: dist[(r + DELTAS[a][0], c + DELTAS[a][1])], default=0)
        return actions


def bfs(n, blocked, goal):
    dist, queue = {goal: 0}, deque([goal])
    while queue:
        r, c = queue.popleft()
        for dr, dc in DELTAS[1:]:
            nxt = (r + dr, c + dc)
            if 0 <= nxt[0] < n and 0 <= nxt[1] < n and nxt not in blocked and nxt not in dist:
                dist[nxt] = dist[(r, c)] + 1
                queue.append(nxt)
    return dist


def frame_of(env, status, last_step):
    return {"episode_status": status, "max_steps": env.max_steps,
            "snapshot": env.snapshot(), "last_step": last_step}


def reset_with_timeout(env, **kwargs):
    def give_up(*_):
        raise TimeoutError(
            f"reset() did not return within {RESET_TIMEOUT_S}s. WarehouseEnv._can_reach() "
            "loops forever on explicit scenarios (reported in #18). Use --scenario default "
            "until that is fixed.")
    previous = signal.signal(signal.SIGALRM, give_up)
    signal.alarm(RESET_TIMEOUT_S)
    try:
        env.reset(**kwargs)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def record(env, policy, **reset_kwargs):
    """Run one episode and return its frames: the reset frame, then one per step()."""
    reset_with_timeout(env, **reset_kwargs)
    frames = [frame_of(env, "running", None)]
    while env.agents:
        actions = policy.act(frames[-1])
        _, rewards, terminations, truncations, infos = env.step(actions)
        if all(terminations.values()):
            status = "terminated"
        elif all(truncations.values()):
            status = "truncated"
        else:
            status = "running"
        frames.append(frame_of(env, status, {
            "actions": actions,
            "rewards": rewards,
            "collision_attempt": {rid: infos[rid]["collision_attempt"] for rid in actions},
        }))
    return frames


def first_difference(a, b):
    """Index and description of the first frame where two replays differ."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            keys = [k for k in x if x.get(k) != y.get(k)]
            return i, f"frame {i} differs in {keys}"
    if len(a) != len(b):
        return min(len(a), len(b)), f"lengths differ: {len(a)} vs {len(b)} frames"
    return None, "identical"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", choices=["default", "demo"], default="demo")
    parser.add_argument("--robots", type=int, default=3, help="robot count for --scenario default (2-5)")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0, help="passed to reset(seed=...)")
    parser.add_argument("-o", "--output", type=Path, help="default: frontend/fixtures/replay_env_<scenario>.json")
    parser.add_argument("--compare", type=Path, help="report the first frame that differs from this replay")
    args = parser.parse_args(argv)

    from marlattice.envs.warehouse import WarehouseEnv

    if args.scenario == "default":
        env = WarehouseEnv(num_agents=args.robots, max_steps=args.max_steps)
        frames = record(env, GreedyPolicy(), seed=args.seed)
    else:
        scenario = {k: DEMO[k] for k in ("obstacles", "starts", "goals")}
        env = WarehouseEnv(grid_size=DEMO["grid_size"], num_agents=len(DEMO["starts"]),
                           max_steps=args.max_steps)
        try:
            frames = record(env, PlanPolicy(PLANS), seed=args.seed, options={"scenario": scenario})
        except TimeoutError as e:
            print(f"error: {e}", file=sys.stderr, flush=True)
            sys.stdout.flush()
            # The stuck search has filled memory with visited cells; skip the
            # slow interpreter teardown.
            os._exit(2)

    output = args.output or FIXTURES / f"replay_env_{args.scenario}.json"
    write(output, frames)
    blocked = sum(any(f["last_step"]["collision_attempt"].values()) for f in frames[1:])
    print(f"{output.name}: {len(frames) - 1} ticks, {frames[-1]['episode_status']}, "
          f"{blocked} ticks with a blocked move")

    errors = validate_replay(frames)
    for e in errors:
        print(f"  contract: {e}")
    status = 1 if errors else 0
    if args.compare:
        _, message = first_difference(frames, json.loads(args.compare.read_text()))
        print(f"  compare with {args.compare.name}: {message}")
        status |= message != "identical"
    return status


if __name__ == "__main__":
    sys.exit(main())
