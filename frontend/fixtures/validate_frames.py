"""Check frontend frame fixtures against the snapshot contract.

Usage: python frontend/fixtures/validate_frames.py [file.json ...]
With no arguments, validates every frame_*.json and replay_*.json next to
this script. A file holding a JSON list is checked as a replay: every frame
on its own, plus one tick per step and moves that match last_step.

Rules come from docs/environment-api.md ("Frontend Snapshot", reset() and
step() sections). Fields outside `snapshot` (max_steps, last_step) are the
frontend's proposed envelope, see frontend/design/README.md.
"""

import json
import sys
from pathlib import Path

STATUSES = {"running", "terminated", "truncated"}
ACTIONS = {0, 1, 2, 3, 4}


def is_cell(value, n):
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        and all(0 <= v < n for v in value)
    )


def validate(frame):
    errors = []
    err = errors.append

    if frame.get("episode_status") not in STATUSES:
        err(f"episode_status must be one of {sorted(STATUSES)}")
    max_steps = frame.get("max_steps")
    if not isinstance(max_steps, int) or max_steps < 1:
        err("max_steps must be an integer >= 1")

    snap = frame.get("snapshot")
    if not isinstance(snap, dict):
        return errors + ["snapshot must be an object"]
    if set(snap) != {"tick", "grid_size", "obstacles", "robots"}:
        err(f"snapshot keys must be tick, grid_size, obstacles, robots; got {sorted(snap)}")

    n = snap.get("grid_size")
    if not isinstance(n, int) or n < 2:
        return errors + ["grid_size must be an integer >= 2"]
    tick = snap.get("tick")
    if not isinstance(tick, int) or tick < 0:
        err("tick must be a non-negative integer")
    elif isinstance(max_steps, int) and tick > max_steps:
        err("tick exceeds max_steps")

    obstacles = snap.get("obstacles", [])
    for cell in obstacles:
        if not is_cell(cell, n):
            err(f"obstacle {cell} is not an in-grid [row, col] pair")
    obstacle_set = {tuple(c) for c in obstacles if is_cell(c, n)}

    robots = snap.get("robots")
    if not isinstance(robots, dict) or not robots:
        return errors + ["robots must be a non-empty object"]

    positions, goals = [], []
    for rid, robot in robots.items():
        if set(robot) != {"position", "goal", "reached_goal"}:
            err(f"{rid}: keys must be position, goal, reached_goal")
            continue
        pos, goal = robot["position"], robot["goal"]
        if not is_cell(pos, n) or not is_cell(goal, n):
            err(f"{rid}: position/goal must be in-grid [row, col] pairs")
            continue
        if tuple(pos) in obstacle_set:
            err(f"{rid}: position {pos} is on an obstacle")
        if tuple(goal) in obstacle_set:
            err(f"{rid}: goal {goal} is on an obstacle")
        if not isinstance(robot["reached_goal"], bool):
            err(f"{rid}: reached_goal must be a boolean")
        elif robot["reached_goal"] and pos != goal:
            err(f"{rid}: reached_goal is true but robot is not on its goal")
        positions.append(tuple(pos))
        goals.append(tuple(goal))

    if len(set(positions)) != len(positions):
        err("two robots share a position")
    if len(set(goals)) != len(goals):
        err("two robots share a goal")

    status = frame.get("episode_status")
    all_done = all(r.get("reached_goal") is True for r in robots.values())

    if status == "terminated" and not all_done:
        err("terminated requires every robot to have reached its goal")

    if status == "running":
        if all_done:
            err("running but every robot has reached its goal")
        if isinstance(tick, int) and isinstance(max_steps, int) and tick >= max_steps:
            err("running requires tick < max_steps")

    if status == "truncated":
        if tick != max_steps:
            err("truncated requires tick == max_steps")
        if all_done:
            err("truncated requires at least one unfinished robot")

    last = frame.get("last_step")
    if tick == 0 and last is not None:
        err("last_step must be null at tick 0")

    if last is not None:
        if not isinstance(last, dict):
            err("last_step must be an object")
        else:
            for key in ("actions", "rewards", "collision_attempt"):
                values = last.get(key)
                if not isinstance(values, dict):
                    err(f"last_step.{key} must be an object")
                    continue

                if set(values) != set(robots):
                    err(f"last_step.{key} must have exactly the robot IDs")

                if key == "actions":
                    for rid, action in values.items():
                        if type(action) is not int or action not in ACTIONS:
                            err(f"last_step.actions.{rid} must be in Discrete(5)")

                if key == "collision_attempt":
                    for rid, collision in values.items():
                        if not isinstance(collision, bool):
                            err(f"last_step.collision_attempt.{rid} must be a boolean")
    return errors



DELTAS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


def validate_replay(frames):
    """Check a replay file: a list of frames from one reset and its steps."""
    if not isinstance(frames, list) or not frames:
        return ["replay must be a non-empty list of frames"]
    errors = []
    for i, frame in enumerate(frames):
        errors += [f"frame {i}: {e}" for e in validate(frame)]
    if errors:
        return errors
    err = errors.append

    first = frames[0]
    if first["last_step"] is not None:
        err("frame 0 must be a reset frame (last_step null)")
    for i, frame in enumerate(frames):
        if frame["snapshot"]["tick"] != i:
            err(f"frame {i}: tick is {frame['snapshot']['tick']}, expected {i} (one tick per step)")
        if i < len(frames) - 1 and frame["episode_status"] != "running":
            err(f"frame {i}: only the last frame may end the episode")
        for key in ("grid_size", "obstacles"):
            if frame["snapshot"][key] != first["snapshot"][key]:
                err(f"frame {i}: {key} changed during the episode")
        if frame["max_steps"] != first["max_steps"]:
            err(f"frame {i}: max_steps changed during the episode")
        if list(frame["snapshot"]["robots"]) != list(first["snapshot"]["robots"]):
            err(f"frame {i}: robot IDs or their order changed")

    for i in range(1, len(frames)):
        prev, cur = frames[i - 1]["snapshot"]["robots"], frames[i]["snapshot"]["robots"]
        last = frames[i]["last_step"]
        for rid, robot in cur.items():
            if robot["goal"] != prev[rid]["goal"]:
                err(f"frame {i}: {rid} goal changed")
            if prev[rid]["reached_goal"] and not robot["reached_goal"]:
                err(f"frame {i}: {rid} reached_goal went back to false")
            dr, dc = DELTAS[last["actions"][rid]]
            if prev[rid]["reached_goal"] or last["collision_attempt"][rid]:
                expected = prev[rid]["position"]
            else:
                expected = [prev[rid]["position"][0] + dr, prev[rid]["position"][1] + dc]
            if robot["position"] != expected:
                err(f"frame {i}: {rid} at {robot['position']}, expected {expected} "
                    "from its action and collision_attempt")
    return errors


def main(paths):
    if not paths:
        here = Path(__file__).parent
        paths = sorted(here.glob("frame_*.json")) + sorted(here.glob("replay_*.json"))
    failed = False
    for path in map(Path, paths):
        data = json.loads(path.read_text())
        errors = validate_replay(data) if isinstance(data, list) else validate(data)
        kind = f"replay, {len(data)} frames" if isinstance(data, list) else "frame"
        print(f"{'FAIL' if errors else 'ok  '} {path.name} ({kind})")
        for e in errors:
            print(f"     - {e}")
        failed |= bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
