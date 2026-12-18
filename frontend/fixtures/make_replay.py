"""Generate deterministic mock replay files for the simulator UI (issue #14).

Usage: python3 frontend/fixtures/make_replay.py

Writes replay_*.json next to this script. A replay file is a JSON list of
frames (see frontend/design/README.md, "Frame Format"): frame 0 is the reset
frame and each following frame is the result of exactly one step().

This is a frontend-only stand-in for the real WarehouseEnv (issue #2). It
follows the v0.1 transition rules in docs/environment-api.md (boundary,
obstacle, vertex conflict, occupied cell, individual rewards, termination
before truncation) so the UI can be built and tested before the seeded demo
from #18 exists. The UI must not depend on anything this script does beyond
the frame format.
"""

import json
from collections import deque
from pathlib import Path

HERE = Path(__file__).parent
DELTAS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]  # Stay, Up, Down, Left, Right

STEP_PENALTY = -0.01
GOAL_REWARD = 1.00
COLLISION_PENALTY = -0.10

SHELVES = [[r, c] for c in (2, 6) for r in range(2, 8)]


def distance_map(n, obstacles, goal):
    """BFS distance from every free cell to `goal`, ignoring robots."""
    dist = {goal: 0}
    queue = deque([goal])
    while queue:
        r, c = queue.popleft()
        for dr, dc in DELTAS[1:]:
            nxt = (r + dr, c + dc)
            if 0 <= nxt[0] < n and 0 <= nxt[1] < n and nxt not in obstacles and nxt not in dist:
                dist[nxt] = dist[(r, c)] + 1
                queue.append(nxt)
    return dist


class MockWarehouse:
    """Minimal deterministic simulator that produces UI frames."""

    def __init__(self, grid_size, obstacles, starts, goals, max_steps):
        self.n = grid_size
        self.obstacles = {tuple(c) for c in obstacles}
        self.obstacle_list = sorted(list(c) for c in obstacles)  # same order as env.snapshot()
        self.ids = list(starts)  # possible_agents order
        self.starts = {rid: tuple(starts[rid]) for rid in self.ids}
        self.goals = {rid: tuple(goals[rid]) for rid in self.ids}
        self.max_steps = max_steps
        self.dist = {rid: distance_map(grid_size, self.obstacles, self.goals[rid]) for rid in self.ids}

    def reset(self):
        self.tick = 0
        self.pos = dict(self.starts)
        self.done = {rid: self.pos[rid] == self.goals[rid] for rid in self.ids}
        self.status = "running"
        return self.frame(None)

    def frame(self, last_step):
        return {
            "episode_status": self.status,
            "max_steps": self.max_steps,
            "snapshot": {
                "tick": self.tick,
                "grid_size": self.n,
                "obstacles": self.obstacle_list,
                "robots": {
                    rid: {
                        "position": list(self.pos[rid]),
                        "goal": list(self.goals[rid]),
                        "reached_goal": self.done[rid],
                    }
                    for rid in self.ids
                },
            },
            "last_step": last_step,
        }

    def static_block(self, rid, action):
        """True if `action` would leave the grid or hit a shelf."""
        r, c = self.pos[rid][0] + DELTAS[action][0], self.pos[rid][1] + DELTAS[action][1]
        return not (0 <= r < self.n and 0 <= c < self.n) or (r, c) in self.obstacles

    def step(self, actions):
        assert self.status == "running", "step() after the episode ended"
        start = dict(self.pos)
        occupied = set(start.values())
        intended = {}
        collision = {rid: False for rid in self.ids}
        for rid in self.ids:
            action = 0 if self.done[rid] else actions[rid]
            dr, dc = DELTAS[action]
            r, c = start[rid][0] + dr, start[rid][1] + dc
            if action == 0:
                continue
            if not (0 <= r < self.n and 0 <= c < self.n) or (r, c) in self.obstacles or (r, c) in occupied:
                collision[rid] = True
            else:
                intended[rid] = (r, c)
        targets = [cell for cell in intended.values()]
        for rid, cell in list(intended.items()):
            if targets.count(cell) > 1:  # vertex conflict: reject all of them
                collision[rid] = True
                del intended[rid]

        rewards = {}
        for rid in self.ids:
            if self.done[rid]:
                rewards[rid] = 0.0
                continue
            reward = STEP_PENALTY
            if collision[rid]:
                reward += COLLISION_PENALTY
            if rid in intended:
                self.pos[rid] = intended[rid]
            if self.pos[rid] == self.goals[rid]:
                self.done[rid] = True
                reward += GOAL_REWARD
            rewards[rid] = round(reward, 2)

        self.tick += 1
        if all(self.done.values()):
            self.status = "terminated"
        elif self.tick >= self.max_steps:
            self.status = "truncated"
        last_step = {
            "actions": {rid: actions[rid] for rid in self.ids},
            "rewards": rewards,
            "collision_attempt": collision,
        }
        return self.frame(last_step), collision


LETTERS = {"S": 0, "U": 1, "D": 2, "L": 3, "R": 4}


def play(env, plans):
    """Replay scripted plans, a stand-in for a trained policy.

    Each robot works through its plan. A move rejected because of another robot
    is retried; when several robots are rejected on the same tick, the
    lower-index robot retries first and the others wait one tick. A move into a
    shelf or the wall is a mistake that is not retried."""
    plans = {rid: [LETTERS[ch] for ch in plan] for rid, plan in plans.items()}
    cursor = {rid: 0 for rid in env.ids}
    waiting = set()
    frames = [env.reset()]
    while env.status == "running":
        actions, from_plan = {}, set()
        for rid in env.ids:
            plan = plans[rid]
            if env.done[rid] or rid in waiting or cursor[rid] >= len(plan):
                actions[rid] = 0
            else:
                actions[rid] = plan[cursor[rid]]
                from_plan.add(rid)
        static = {rid: env.static_block(rid, a) for rid, a in actions.items()}
        frame, collision = env.step(actions)
        frames.append(frame)
        blocked_by_robot = [rid for rid in env.ids if collision[rid] and not static[rid]]
        for rid in env.ids:
            if rid in from_plan and rid not in blocked_by_robot:
                cursor[rid] += 1
        waiting = set(blocked_by_robot[1:])
    return frames


# 10x10 with two shelf columns. Robot 0 and robot 2 both try to enter (1, 4)
# on tick 4 (vertex conflict); robot 2 then hits robot 0 in that cell on
# tick 6 (occupied cell). Robot 1 bumps into a shelf on tick 1. Robot 3
# finishes on tick 3 and stays on its goal until the episode ends.
DEMO = dict(
    grid_size=10,
    obstacles=SHELVES,
    starts={"robot_0": [1, 0], "robot_1": [5, 7], "robot_2": [0, 4], "robot_3": [6, 0]},
    goals={"robot_0": [9, 8], "robot_1": [9, 7], "robot_2": [8, 4], "robot_3": [9, 0]},
)
PLANS = {
    "robot_0": "RRRRRRRR" + "DDDDDDDD",
    "robot_1": "L" + "DDDD",
    "robot_2": "SSS" + "DDDDDDDD",
    "robot_3": "DDD",
}

REPLAYS = {
    "replay_demo.json": dict(DEMO, max_steps=40),
    "replay_truncated.json": dict(DEMO, max_steps=8),
}


def write(path, frames):
    # One frame per line keeps diffs readable without bloating the file.
    body = ",\n".join("  " + json.dumps(f, separators=(",", ":")) for f in frames)
    path.write_text("[\n" + body + "\n]\n")


def main():
    for name, config in REPLAYS.items():
        frames = play(MockWarehouse(**config), PLANS)
        write(HERE / name, frames)
        blocked = sum(any(f["last_step"]["collision_attempt"].values()) for f in frames[1:])
        print(f"{name}: {len(frames) - 1} ticks, {frames[-1]['episode_status']}, "
              f"{blocked} ticks with a blocked move")


if __name__ == "__main__":
    main()
