# Simulator UI

Browser view of the warehouse simulation (#3). It draws the grid, robots, goals and obstacles from frames that a runner sends, and offers Reset, Step, Run/Pause and a speed setting. The design and frame format are in [design/README.md](design/README.md).

![Simulator at tick 4 of the demo replay](docs/simulator-tick4.jpg)

Today the view plays recorded episodes (replay files) through a `ReplayRunner` (#14). Connecting it to the real `WarehouseEnv` is #15.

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

- The Node tests (Node 18 or later) cover playback: reset starts a clean episode at tick 0, each step advances exactly one tick, Run stops at the episode end, Step and Run are disabled once it ends, and editing a shown frame cannot change the runner's episode.
- The validator checks every `frame_*.json` and `replay_*.json` against the environment contract. For replays it also checks one tick per frame, and that each robot's move matches its action and `collision_attempt`.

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
| `fixtures/validate_frames.py` | Contract checks for frames and replays |
| `tests/playback.test.mjs` | Node tests for playback |
| `design/` | Design doc and the #13 wireframe |

## Replay files

A replay is a JSON list of frames from one episode: frame 0 is the reset frame (`last_step: null`) and frame *i* is the result of the *i*-th `step()`. Each frame uses the format in [design/README.md](design/README.md#5-frame-format-proposed). The last frame is the only one whose `episode_status` is not `running`.

`make_replay.py` is a frontend-only mock of the v0.1 transition rules, so the UI can be built before the real environment is ready. It is not the environment. For #15, the runner should write the same list from `env.snapshot()` and `step()`, and the view can load that file without changes.

## Read-only rule

Controls only send commands to the runner. Run is a series of `step()` calls at the chosen speed (4 ticks per second at 1×). The view only redraws from the frames it gets back. `ReplayRunner` keeps a frozen private copy of the replay and hands out copies, so the page cannot change the recorded episode.
