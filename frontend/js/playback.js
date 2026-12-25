// Playback state for the simulator view: which frame is shown, whether Run is
// active, and which controls are enabled. It has no DOM code so it can be
// tested with `node --test frontend/tests/`.
//
// Every change to the shown frame comes from a runner response. The UI never
// edits a frame or the simulation.

export const BASE_TICKS_PER_SECOND = 4;
export const SPEEDS = [0.5, 1, 2, 4];

export class Playback {
  frame = null; // last frame received from the runner, null before the first reset
  previous = null; // the frame before it, null at tick 0
  playing = false;
  speed = 1;
  error = null;

  #runner;
  #onChange;
  #setTimer;
  #clearTimer;
  #timer = null;
  #epoch = 0; // bumped by reset and runner changes; drops stale step results
  #inFlight = false;

  // setTimer/clearTimer are injectable for tests. The defaults are wrapped
  // because browsers throw "Illegal invocation" if setTimeout is called as a
  // method of another object.
  constructor(runner, {
    onChange = () => {},
    setTimer = (fn, ms) => setTimeout(fn, ms),
    clearTimer = id => clearTimeout(id),
  } = {}) {
    this.#runner = runner;
    this.#onChange = onChange;
    this.#setTimer = setTimer;
    this.#clearTimer = clearTimer;
  }

  get hasRunner() {
    return this.#runner != null;
  }

  get ended() {
    return this.frame !== null && this.frame.episode_status !== "running";
  }

  get canStep() {
    return this.frame !== null && !this.ended && !this.playing && !this.#inFlight;
  }

  get canRun() {
    return this.frame !== null && !this.ended;
  }

  get intervalMs() {
    return 1000 / (BASE_TICKS_PER_SECOND * this.speed);
  }

  // Swap the data source (for example another replay file). Back to empty.
  setRunner(runner) {
    this.#stopTimer();
    this.#epoch += 1;
    this.#runner = runner;
    this.#inFlight = false;
    this.frame = null;
    this.previous = null;
    this.playing = false;
    this.error = null;
    this.#emit();
  }

  async reset() {
    if (!this.hasRunner) return;
    this.#stopTimer();
    this.playing = false;
    const epoch = ++this.#epoch;
    this.#inFlight = false;
    try {
      const frame = await this.#runner.reset();
      if (epoch !== this.#epoch) return;
      this.frame = frame;
      this.previous = null;
      this.error = null;
    } catch (e) {
      if (epoch === this.#epoch) this.error = e.message;
    }
    this.#emit();
  }

  // Step is a paused-only command: exactly one tick per call.
  async step() {
    if (!this.canStep) return false;
    return this.#advance();
  }

  run() {
    if (!this.canRun || this.playing) return;
    this.playing = true;
    this.#emit();
    this.#schedule();
  }

  pause() {
    if (!this.playing) return;
    this.#stopTimer();
    this.playing = false;
    this.#emit();
  }

  toggle() {
    if (this.playing) this.pause();
    else this.run();
  }

  setSpeed(speed) {
    if (!SPEEDS.includes(speed)) throw new Error(`Unsupported speed ${speed}`);
    this.speed = speed;
    if (this.playing) {
      this.#stopTimer();
      this.#schedule();
    }
    this.#emit();
  }

  async #advance() {
    const epoch = this.#epoch;
    this.#inFlight = true;
    try {
      const frame = await this.#runner.step();
      if (epoch !== this.#epoch) return false;
      this.previous = this.frame;
      this.frame = frame;
      if (this.ended) this.playing = false;
      return true;
    } catch (e) {
      if (epoch !== this.#epoch) return false;
      this.error = e.message;
      this.playing = false;
      return false;
    } finally {
      if (epoch === this.#epoch) {
        this.#inFlight = false;
        this.#emit();
      }
    }
  }

  #schedule() {
    this.#timer = this.#setTimer(async () => {
      this.#timer = null;
      if (!this.playing) return;
      await this.#advance();
      if (this.playing) this.#schedule();
    }, this.intervalMs);
  }

  #stopTimer() {
    if (this.#timer !== null) this.#clearTimer(this.#timer);
    this.#timer = null;
  }

  #emit() {
    this.#onChange(this);
  }
}
