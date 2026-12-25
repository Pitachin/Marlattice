# Simulator UI

Browser view of the warehouse simulation (#3). It draws the grid, robots, goals and obstacles from frames that a runner sends, and offers Reset, Step, Run/Pause and a speed setting. The design and frame format are in [design/README.md](design/README.md).

![Tick 4 of the demo recorded from WarehouseEnv: robots 0 and 2 are blocked trying to enter the same cell](docs/simulator-tick4.jpg)

The view plays recorded episodes (replay files) through a `ReplayRunner` (#14). Replays are recorded from the real `WarehouseEnv` (#15) or come from a frontend mock kept for testing (see [Recording from WarehouseEnv](#recording-from-warehouseenv)).

## Run it

No build step or dependencies. From the repository root:

```bash
python3 -m http.server 8000 -d frontend
```

Then open <http://localhost:8000/>. The page loads `fixtures/replay_env_demo.json`, a 4-robot episode recorded from the real `WarehouseEnv`. Press **Reset** (`R`) to start, **Step** (`→`) to advance one tick, and **Run** (`Space`) to play. Pick another replay in **Data source**, or open your own replay file there. To open a bundled replay directly, name it in the URL, for example `?replay=replay_truncated.json`.

## Test it

```bash
npm test --prefix frontend
python3 frontend/fixtures/validate_frames.py
.venv/bin/python -m pytest frontend/tests   # needs the setup under "Recording from WarehouseEnv"
```

- The Node tests (Node 18 or later) check the events listed for each tick, and cover playback, including every bundled replay played from reset to its end: reset starts a clean episode at tick 0, each step advances exactly one tick, Run stops at the episode end, Step and Run are disabled once it ends, and editing a shown frame cannot change the runner's episode.
- The validator checks every `frame_*.json` and `replay_*.json` against the environment contract. For replays it also checks one tick per frame, and that each robot's move matches its action and `collision_attempt`.
- The pytest checks run the real `WarehouseEnv`. They check that the bundled `replay_env_*.json` files are up to date and reproducible, and that the environment matches the mock replays frame by frame.

## Recording from WarehouseEnv

`tools/record_replay.py` is the runner for #15. It drives `marlattice.envs.warehouse.WarehouseEnv` only through `reset()`, `step()` and `snapshot()`, writes every frame it gets back to a replay file, and checks the file against the contract. The page then plays that file, so the UI never touches the environment.

Set up once (Python 3.11 or later, from the repository root):

```bash
python3 -m venv .venv && .venv/bin/pip install numpy gymnasium "pettingzoo>=1.26" pytest
```

Record the demo again and play it:

```bash
.venv/bin/python frontend/tools/record_replay.py --scenario demo
python3 -m http.server 8000 -d frontend
```

| Scenario | Policy | Output | Episode |
|---|---|---|---|
| `demo` | The scripted plans from `make_replay.py` | `fixtures/replay_env_demo.json` | 4 robots and two shelf columns, 17 ticks, `terminated` |
| `default` | Shortest path for each robot | `fixtures/replay_env_default.json` | The environment's built-in layout. It has no shelves and every robot is one move from its goal, so the episode ends after 1 tick |

`--robots` sets the robot count for `default` (4 if you leave it out), `--max-steps` the time limit, and `-o` another output file. Without `-o`, the script overwrites the bundled replay, so use `-o` when you change the other options. `--compare FILE` reports the first frame that differs from another replay. The robots follow scripts, not a trained policy.

What to look for in the demo:

| Tick | Event |
|---|---|
| 1 | R1 is blocked by a shelf |
| 3 | R3 reaches its goal and stays there |
| 4 | R0 and R2 try to enter the same cell, and both are blocked |
| 5 | R1 reaches its goal |
| 6 | R2 is blocked by R0, which is still in that cell |
| 14 | R2 reaches its goal |
| 17 | R0 reaches its goal and the episode ends as `terminated` |

## Files

| Path | Purpose |
|---|---|
| `index.html` | The simulator page (markup and styles) |
| `js/runner.js` | `ReplayRunner` and the runner interface (`reset()`, `step()`) |
| `js/playback.js` | Playback state and which controls are enabled. No DOM, so Node can test it |
| `js/render.js` | Draws the grid, robots table, last-tick events and header from a frame |
| `js/main.js` | Connects the buttons, keyboard shortcuts and data source to the playback |
| `fixtures/replay_demo.json` | 4 robots, 17 ticks, ends `terminated`. Shelf bump on tick 1, vertex conflict on tick 4, occupied cell on tick 6 |
| `fixtures/replay_truncated.json` | Same scenario with `max_steps = 8`, ends `truncated` |
| `fixtures/make_replay.py` | Regenerates the two mock replays (`python3 frontend/fixtures/make_replay.py`) |
| `fixtures/replay_env_demo.json` | Recorded from the real `WarehouseEnv`, same scenario as `replay_demo.json` |
| `fixtures/replay_env_default.json` | Recorded from the real `WarehouseEnv`, default layout, 4 robots |
| `tools/record_replay.py` | Records a replay from the real `WarehouseEnv` (#15) |
| `fixtures/validate_frames.py` | Contract checks for frames and replays |
| `tests/playback.test.mjs` | Node tests for playback |
| `tests/test_record_replay.py` | Pytest checks of the recorder against the real `WarehouseEnv` |
| `design/` | Design doc and the #13 wireframe |

## Replay files

A replay is a JSON list of frames from one episode: frame 0 is the reset frame (`last_step: null`) and frame *i* is the result of the *i*-th `step()`. Each frame uses the format in [design/README.md](design/README.md#5-frame-format-proposed). The last frame is the only one whose `episode_status` is not `running`.

`make_replay.py` is a frontend-only mock of the v0.1 transition rules, so the UI can be tested without Python packages. It is not the environment. `tools/record_replay.py` writes the same list from the real environment, and the view loads either kind without changes.

## Read-only rule

The page never imports or calls the environment: it reads replay files only, and `record_replay.py` uses the environment's public API without touching its internals. Controls only send commands to the runner. Run is a series of `step()` calls at the chosen speed (4 ticks per second at 1×). The view only redraws from the frames it gets back. `ReplayRunner` keeps a frozen private copy of the replay and hands out copies, so the page cannot change the recorded episode.
