# Simulator UI

Browser view of the warehouse simulation (#3). It draws the grid, robots, goals and obstacles from frames that a runner sends, and offers Reset, Step, Run/Pause and a speed setting. The design and frame format are in [design/README.md](design/README.md).

![Simulator at tick 4 of the demo replay](docs/simulator-tick4.jpg)

The view plays recorded episodes (replay files) through a `ReplayRunner` (#14). Replays can come from a frontend mock or be recorded from the real `WarehouseEnv` (#15, see [Recording from WarehouseEnv](#recording-from-warehouseenv)).

## Run it

No build step or dependencies. From the repository root:

```bash
python3 -m http.server 8000 -d frontend
```

Then open <http://localhost:8000/>. The page loads `fixtures/replay_demo.json`. Press **Reset** (`R`) to start, **Step** (`→`) to advance one tick, and **Run** (`Space`) to play. Pick another replay in **Data source**, or open your own replay file there. `?replay=replay_truncated.json` in the URL picks the bundled truncated demo.

## Test it

```bash
node --test "frontend/tests/*.test.mjs"
python3 frontend/fixtures/validate_frames.py
```

- The Node tests (Node 18 or later) cover playback, including every bundled replay played from reset to its end: reset starts a clean episode at tick 0, each step advances exactly one tick, Run stops at the episode end, Step and Run are disabled once it ends, and editing a shown frame cannot change the runner's episode.
- The validator checks every `frame_*.json` and `replay_*.json` against the environment contract. For replays it also checks one tick per frame, and that each robot's move matches its action and `collision_attempt`.

## Recording from WarehouseEnv

`tools/record_replay.py` is the runner for #15. It drives `marlattice.envs.warehouse.WarehouseEnv` only through `reset()`, `step()` and `snapshot()`, writes every frame it gets back to a replay file, and checks the file against the contract. The page then plays that file, so the UI never touches the environment.

Set up once (Python 3.13, from the repository root):

```bash
python3 -m venv .venv && .venv/bin/pip install numpy gymnasium "pettingzoo>=1.26"
```

Record and play:

```bash
.venv/bin/python frontend/tools/record_replay.py --scenario default --robots 4
python3 -m http.server 8000 -d frontend
```

Then open <http://localhost:8000/?replay=replay_env_default.json>.

![Real WarehouseEnv replay, default layout](docs/simulator-env-default.jpg)

| Scenario | Policy | Output | Status |
|---|---|---|---|
| `default` | Shortest path for each robot | `fixtures/replay_env_default.json` | Works. The built-in layout has no shelves, and every robot is one move from its goal, so the episode ends after 1 tick |
| `demo` | The scripted plans from `make_replay.py` | `fixtures/replay_env_demo.json` | Blocked: `reset()` with an explicit scenario hangs in `WarehouseEnv._can_reach()` (reported in #18). The script gives up after 3 s with that message |

`--compare FILE` reports the first frame that differs from another replay. With the `_can_reach()` fix proposed in #18 applied locally, `--scenario demo --compare fixtures/replay_demo.json` reports `identical`, and so does `--max-steps 8` against `replay_truncated.json`. So the real environment and the mock agree frame by frame on movement, the shelf bump, the vertex conflict, the occupied-cell block, rewards, goal arrival, termination and truncation. Once the fix is merged, run:

```bash
.venv/bin/python frontend/tools/record_replay.py --scenario demo --compare frontend/fixtures/replay_demo.json
```

and add `replay_env_demo.json` to `BUNDLED` in `js/main.js`.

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
| `fixtures/make_replay.py` | Regenerates the two replays (`python3 frontend/fixtures/make_replay.py`) |
| `fixtures/replay_env_default.json` | Recorded from the real `WarehouseEnv`, default layout, 4 robots |
| `tools/record_replay.py` | Records a replay from the real `WarehouseEnv` (#15) |
| `fixtures/validate_frames.py` | Contract checks for frames and replays |
| `tests/playback.test.mjs` | Node tests for playback |
| `design/` | Design doc and the #13 wireframe |

## Replay files

A replay is a JSON list of frames from one episode: frame 0 is the reset frame (`last_step: null`) and frame *i* is the result of the *i*-th `step()`. Each frame uses the format in [design/README.md](design/README.md#5-frame-format-proposed). The last frame is the only one whose `episode_status` is not `running`.

`make_replay.py` is a frontend-only mock of the v0.1 transition rules, so the UI can be built before the real environment is ready. It is not the environment. `tools/record_replay.py` writes the same list from the real environment, and the view loads either kind without changes.

## Read-only rule

The page never imports or calls the environment: it reads replay files only, and `record_replay.py` uses the environment's public API without touching its internals. Controls only send commands to the runner. Run is a series of `step()` calls at the chosen speed (4 ticks per second at 1×). The view only redraws from the frames it gets back. `ReplayRunner` keeps a frozen private copy of the replay and hands out copies, so the page cannot change the recorded episode.
