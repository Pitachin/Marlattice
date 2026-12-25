// Wires the page to a runner. Controls send commands; the view redraws from
// whatever frame the runner returns.

import { ReplayRunner } from "./runner.js";
import { Playback } from "./playback.js";
import * as view from "./render.js";

const $ = id => document.getElementById(id);
const els = {
  badge: $("badge"), tick: $("tick"), maxSteps: $("maxSteps"), bar: $("bar"), done: $("done"),
  stage: $("stage"), robots: $("robots"), events: $("events"), legend: $("legend"),
  btnReset: $("btnReset"), btnStep: $("btnStep"), btnRun: $("btnRun"), speed: $("speed"),
  ctrlNote: $("ctrlNote"), source: $("source"), file: $("file"), sourceNote: $("sourceNote"),
};

// Mock replays come from fixtures/make_replay.py. replay_env_*.json files are
// recorded from the real WarehouseEnv by tools/record_replay.py.
const BUNDLED = {
  "replay_env_demo.json": "WarehouseEnv: shelf demo, 4 robots",
  "replay_env_default.json": "WarehouseEnv: default layout, 4 robots",
  "replay_demo.json": "Mock demo: 4 robots, shelves, collisions",
  "replay_truncated.json": "Mock demo cut at max_steps = 8",
};

function render(playback) {
  view.renderHeader(els, playback.frame);
  view.renderStage(els.stage, playback.frame, playback.error);
  view.renderTable(els.robots, playback.frame);
  view.renderEvents(els.events, playback.frame, playback.previous);
  view.renderControls(els, playback);
  els.speed.value = String(playback.speed);
}

const playback = new Playback(null, { onChange: render });

async function loadBundled(name) {
  try {
    const res = await fetch(`fixtures/${name}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    useReplay(await res.json(), name);
  } catch (e) {
    showSourceError(`Could not load fixtures/${name} (${e.message}). Serve the frontend folder: ` +
                    "python3 -m http.server 8000 -d frontend");
  }
}

function useReplay(frames, name) {
  let runner;
  try {
    runner = new ReplayRunner(frames, name);
  } catch (e) {
    showSourceError(`${name}: ${e.message}`);
    return;
  }
  playback.setRunner(runner);
  const ticks = runner.length - 1;
  els.sourceNote.textContent = `${name}: ${ticks} tick${ticks === 1 ? "" : "s"} recorded.`;
  els.sourceNote.classList.remove("error");
}

function showSourceError(message) {
  playback.setRunner(null);
  els.sourceNote.textContent = message;
  els.sourceNote.classList.add("error");
}

els.btnReset.addEventListener("click", () => playback.reset());
els.btnStep.addEventListener("click", () => playback.step());
els.btnRun.addEventListener("click", () => playback.toggle());
els.speed.addEventListener("change", () => playback.setSpeed(Number(els.speed.value)));

els.source.addEventListener("change", () => {
  if (els.source.value === "__file__") els.file.click();
  else loadBundled(els.source.value);
});
els.file.addEventListener("change", async () => {
  const file = els.file.files[0];
  if (!file) return;
  try {
    useReplay(JSON.parse(await file.text()), file.name);
  } catch (e) {
    showSourceError(`${file.name}: ${e.message}`);
  }
  els.file.value = "";
});

// Shortcuts: R reset, → step, Space run/pause. Skipped while typing in a
// form field, and the Space default is cancelled so a focused button is not
// also clicked.
const TYPING = new Set(["INPUT", "SELECT", "TEXTAREA"]);
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey || TYPING.has(e.target.tagName)) return;
  if (e.key === "r" || e.key === "R") playback.reset();
  else if (e.key === "ArrowRight") playback.step();
  else if (e.key === " ") playback.toggle();
  else return;
  e.preventDefault();
});
document.addEventListener("keyup", e => {
  if (e.key === " " && e.target.tagName === "BUTTON") e.preventDefault();
});

view.renderLegend(els.legend);
render(playback);
for (const [name, label] of Object.entries(BUNDLED))
  els.source.add(new Option(label, name), els.source.options[els.source.options.length - 1]);
const requested = new URLSearchParams(location.search).get("replay");
const initial = requested in BUNDLED ? requested : "replay_env_demo.json";
els.source.value = initial;
loadBundled(initial);
