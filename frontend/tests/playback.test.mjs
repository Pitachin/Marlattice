// Run with: node --test frontend/tests/
// Covers the #14 acceptance checks: reset starts a clean episode at tick 0,
// one step advances exactly one tick, and the UI never edits runner state.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { ReplayRunner } from "../js/runner.js";
import { Playback } from "../js/playback.js";

const load = name => JSON.parse(readFileSync(new URL(`../fixtures/${name}`, import.meta.url)));
const DEMO = load("replay_demo.json");
const TRUNCATED = load("replay_truncated.json");

// Manual timer: run() schedules ticks here and the test fires them.
function fakeTimers() {
  const pending = new Map();
  let next = 1;
  return {
    setTimer: (fn, ms) => { pending.set(next, { fn, ms }); return next++; },
    clearTimer: id => pending.delete(id),
    get count() { return pending.size; },
    get delay() { return [...pending.values()][0]?.ms; },
    async fire() {
      const [id, { fn }] = pending.entries().next().value;
      pending.delete(id);
      await fn();
    },
  };
}

function setup(frames = DEMO) {
  const timers = fakeTimers();
  const runner = new ReplayRunner(frames);
  let renders = 0;
  const pb = new Playback(runner, { ...timers, onChange: () => renders++ });
  return { pb, runner, timers, renders: () => renders };
}

test("starts empty: only Reset is possible", async () => {
  const { pb } = setup();
  assert.equal(pb.frame, null);
  assert.equal(pb.canStep, false);
  assert.equal(pb.canRun, false);
  assert.equal(await pb.step(), false);
  assert.equal(pb.frame, null);
});

test("reset shows tick 0 with no last_step", async () => {
  const { pb } = setup();
  await pb.reset();
  assert.equal(pb.frame.snapshot.tick, 0);
  assert.equal(pb.frame.last_step, null);
  assert.equal(pb.frame.episode_status, "running");
  assert.deepEqual(pb.frame, DEMO[0]);
});

test("each step advances exactly one tick", async () => {
  const { pb } = setup();
  await pb.reset();
  for (let i = 1; i < DEMO.length; i++) {
    const before = pb.frame.snapshot.tick;
    assert.equal(await pb.step(), true);
    assert.equal(pb.frame.snapshot.tick, before + 1);
    assert.deepEqual(pb.frame, DEMO[i]);
  }
  assert.equal(pb.frame.episode_status, "terminated");
});

test("reset mid-episode starts a clean episode", async () => {
  const { pb } = setup();
  await pb.reset();
  for (let i = 0; i < 6; i++) await pb.step();
  assert.equal(pb.frame.snapshot.tick, 6);
  await pb.reset();
  assert.deepEqual(pb.frame, DEMO[0]);
  await pb.step();
  assert.deepEqual(pb.frame, DEMO[1], "the next step continues from tick 0, not tick 6");
});

test("step and run are disabled once the episode ends", async () => {
  const { pb, timers } = setup();
  await pb.reset();
  while (pb.canStep) await pb.step();
  assert.equal(pb.ended, true);
  assert.equal(pb.canRun, false);
  assert.equal(await pb.step(), false);
  pb.run();
  assert.equal(pb.playing, false);
  assert.equal(timers.count, 0);
  assert.equal(pb.frame.snapshot.tick, DEMO.length - 1);
});

test("run plays one tick per timer and stops at the end", async () => {
  const { pb, timers } = setup();
  await pb.reset();
  pb.run();
  assert.equal(pb.playing, true);
  assert.equal(pb.canStep, false, "Step is paused-only");
  assert.equal(timers.delay, 250, "1x is 4 ticks per second");
  let ticks = 0;
  while (timers.count) {
    await timers.fire();
    ticks++;
    assert.equal(pb.frame.snapshot.tick, ticks);
  }
  assert.equal(ticks, DEMO.length - 1);
  assert.equal(pb.playing, false);
  assert.equal(pb.frame.episode_status, "terminated");
});

test("pause stops playback, then Step works again", async () => {
  const { pb, timers } = setup();
  await pb.reset();
  pb.run();
  await timers.fire();
  await timers.fire();
  pb.pause();
  assert.equal(timers.count, 0);
  assert.equal(pb.frame.snapshot.tick, 2);
  assert.equal(await pb.step(), true);
  assert.equal(pb.frame.snapshot.tick, 3);
});

test("reset while running stops playback at tick 0", async () => {
  const { pb, timers } = setup();
  await pb.reset();
  pb.run();
  await timers.fire();
  await pb.reset();
  assert.equal(pb.playing, false);
  assert.equal(timers.count, 0);
  assert.equal(pb.frame.snapshot.tick, 0);
});

test("speed changes the timer interval", async () => {
  const { pb, timers } = setup();
  await pb.reset();
  pb.setSpeed(4);
  pb.run();
  assert.equal(timers.delay, 62.5);
  pb.setSpeed(0.5);
  assert.equal(timers.count, 1);
  assert.equal(timers.delay, 500);
  assert.throws(() => pb.setSpeed(3));
});

test("truncated replay ends at tick == max_steps", async () => {
  const { pb } = setup(TRUNCATED);
  await pb.reset();
  while (pb.canStep) await pb.step();
  assert.equal(pb.frame.episode_status, "truncated");
  assert.equal(pb.frame.snapshot.tick, pb.frame.max_steps);
});

test("editing a shown frame cannot change the runner's episode", async () => {
  const { pb, runner } = setup();
  await pb.reset();
  pb.frame.snapshot.robots.robot_0.position = [9, 9];
  pb.frame.snapshot.tick = 99;
  const again = await runner.reset();
  assert.deepEqual(again, DEMO[0]);
  await pb.step();
  assert.deepEqual(pb.frame, DEMO[1]);
});

test("ReplayRunner rejects commands the env would reject", async () => {
  const runner = new ReplayRunner(DEMO);
  await assert.rejects(runner.step(), /before the first reset/);
  await runner.reset();
  for (let i = 1; i < DEMO.length; i++) await runner.step();
  await assert.rejects(runner.step(), /after the episode ended/);
});

test("ReplayRunner refuses malformed replays", () => {
  assert.throws(() => new ReplayRunner([]), /non-empty/);
  assert.throws(() => new ReplayRunner([DEMO[0], DEMO[2]]), /tick 2; expected 1/);
  assert.throws(() => new ReplayRunner([DEMO[1]]), /tick 1; expected 0/);
});

test("a runner error is shown and stops playback", async () => {
  const timers = fakeTimers();
  const runner = { reset: async () => DEMO[0], step: async () => { throw new Error("runner offline"); } };
  const pb = new Playback(runner, timers);
  await pb.reset();
  pb.run();
  await timers.fire();
  assert.equal(pb.error, "runner offline");
  assert.equal(pb.playing, false);
  assert.equal(pb.frame.snapshot.tick, 0);
});

test("run works with the default (real) timers", async () => {
  const pb = new Playback(new ReplayRunner(DEMO));
  await pb.reset();
  pb.setSpeed(4);
  pb.run();
  await new Promise(resolve => setTimeout(resolve, 200));
  pb.pause();
  assert.ok(pb.frame.snapshot.tick >= 2, `expected a few ticks, got ${pb.frame.snapshot.tick}`);
});

test("every bundled replay plays from reset to its episode end", async () => {
  const { readdirSync } = await import("node:fs");
  const dir = new URL("../fixtures/", import.meta.url);
  const names = readdirSync(dir).filter(n => /^replay_.*\.json$/.test(n));
  assert.ok(names.includes("replay_env_demo.json"), "real-env demo replay is bundled");
  for (const name of names) {
    const frames = load(name);
    const { pb } = setup(frames);
    await pb.reset();
    let steps = 0;
    while (pb.canStep) {
      await pb.step();
      steps++;
      assert.equal(pb.frame.snapshot.tick, steps, `${name}: one tick per step`);
    }
    assert.equal(steps, frames.length - 1, `${name}: played every frame`);
    assert.notEqual(pb.frame.episode_status, "running", `${name}: ends the episode`);
  }
});
