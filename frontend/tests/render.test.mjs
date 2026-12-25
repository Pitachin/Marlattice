// Tests for the "Last tick" list. Run with: npm test --prefix frontend

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Playback } from "../js/playback.js";
import { ReplayRunner } from "../js/runner.js";
import { tickEvents } from "../js/render.js";

const demo = JSON.parse(readFileSync(new URL("../fixtures/replay_demo.json", import.meta.url)));

async function arrivals(frames) {
  const playback = new Playback(new ReplayRunner(frames));
  await playback.reset();
  const seen = [];
  while (playback.canStep) {
    await playback.step();
    for (const event of tickEvents(playback.frame, playback.previous))
      if (event.kind === "goal") seen.push([playback.frame.snapshot.tick, event.id]);
  }
  return seen;
}

const EXPECTED = [[3, "robot_3"], [5, "robot_1"], [14, "robot_2"], [17, "robot_0"]];

test("each arrival is reported once", async () => {
  assert.deepEqual(await arrivals(demo), EXPECTED);
});

test("team rewards do not repeat earlier arrivals", async () => {
  const team = structuredClone(demo);
  for (const { last_step: last } of team.slice(1)) {
    const rewards = Object.values(last.rewards);
    const mean = rewards.reduce((sum, reward) => sum + reward, 0) / rewards.length;
    for (const id of Object.keys(last.rewards)) last.rewards[id] = mean;
  }
  assert.deepEqual(await arrivals(team), EXPECTED);
});
