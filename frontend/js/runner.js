// Runners own the simulation. The UI only sends them commands and draws the
// frames they return (see design/README.md, "Controls").
//
// Runner interface, shared by every runner the UI can drive:
//   async reset() -> frame   start a new episode, frame at tick 0
//   async step()  -> frame   advance exactly one tick
// Both reject with an Error when the command is not allowed. Run and pause
// are playback commands: the UI turns Run into a sequence of step() calls.
//
// ReplayRunner plays a recorded episode (a JSON list of frames) and is what
// issue #14 uses. Issue #15 adds a runner backed by the real WarehouseEnv
// with the same two methods.

export class ReplayRunner {
  #frames;
  #cursor = -1; // -1 until the first reset

  constructor(frames, name = "replay") {
    checkReplayShape(frames);
    this.name = name;
    // Keep a private frozen copy, so nothing outside can edit the recording.
    this.#frames = deepFreeze(structuredClone(frames));
  }

  get length() {
    return this.#frames.length;
  }

  async reset() {
    this.#cursor = 0;
    return structuredClone(this.#frames[0]);
  }

  async step() {
    if (this.#cursor < 0) throw new Error("step() before the first reset()");
    if (this.#frames[this.#cursor].episode_status !== "running")
      throw new Error("step() after the episode ended; reset first");
    if (this.#cursor + 1 >= this.#frames.length)
      throw new Error("replay ended before the episode did");
    this.#cursor += 1;
    return structuredClone(this.#frames[this.#cursor]);
  }
}

// Cheap structural checks so a wrong file fails on load, not mid-playback.
// frontend/fixtures/validate_frames.py does the full contract check.
export function checkReplayShape(frames) {
  if (!Array.isArray(frames) || frames.length === 0)
    throw new Error("A replay must be a non-empty JSON list of frames");
  frames.forEach((frame, i) => {
    const tick = frame?.snapshot?.tick;
    if (tick !== i) throw new Error(`Frame ${i} has tick ${tick}; expected ${i}`);
    if (!frame.snapshot.robots || typeof frame.snapshot.robots !== "object")
      throw new Error(`Frame ${i} has no snapshot.robots`);
  });
  if (frames[0].last_step !== null)
    throw new Error("Frame 0 must be a reset frame (last_step: null)");
}

function deepFreeze(value) {
  if (value && typeof value === "object") {
    Object.values(value).forEach(deepFreeze);
    Object.freeze(value);
  }
  return value;
}
