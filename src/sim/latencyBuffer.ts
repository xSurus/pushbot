/**
 * Fixed-capacity ring buffer for deterministic control-loop latency simulation.
 *
 * At 500 Hz physics rate (2 ms per step), a 0-60 ms delay corresponds to 0-30 steps.
 * Pushing each computed action vector and reading `delaySteps` behind introduces
 * exact, zero-allocation phase lag into the feedback loop.
 */
export class ActionLatencyBuffer {
  private readonly capacity: number;
  private readonly actionDim: number;
  private readonly slots: Float32Array[];
  private writeIdx = 0;
  private filled = 0;

  constructor(actionDim: number, maxDelaySteps: number = 40) {
    this.actionDim = actionDim;
    this.capacity = Math.max(2, maxDelaySteps + 2);
    this.slots = Array.from({ length: this.capacity }, () => new Float32Array(actionDim));
  }

  reset(initialAction?: Float32Array): void {
    this.writeIdx = 0;
    this.filled = 0;
    for (let i = 0; i < this.capacity; i++) {
      if (initialAction) {
        this.slots[i].set(initialAction);
      } else {
        this.slots[i].fill(0);
      }
    }
  }

  /** Copies the full ring-buffer state into another buffer of identical shape. */
  copyInto(target: ActionLatencyBuffer): void {
    if (target.capacity !== this.capacity || target.actionDim !== this.actionDim) {
      throw new Error('Cannot copy ActionLatencyBuffer with mismatched dimensions.');
    }
    target.writeIdx = this.writeIdx;
    target.filled = this.filled;
    for (let i = 0; i < this.capacity; i++) {
      target.slots[i].set(this.slots[i]);
    }
  }

  /**
   * Pushes a fresh action vector and returns the action delayed by `delaySteps`.
   * Returned Float32Array is a view into the internal ring slot (do not mutate).
   */
  pushAndRead(action: Float32Array, delaySteps: number): Float32Array {
    if (action.length !== this.actionDim) {
      throw new Error(`Expected action dim ${this.actionDim}, got ${action.length}`);
    }
    this.slots[this.writeIdx].set(action);
    const currentIdx = this.writeIdx;
    this.writeIdx = (this.writeIdx + 1) % this.capacity;
    if (this.filled < this.capacity) {
      this.filled += 1;
    }

    const clampedDelay = Math.max(
      0,
      Math.min(Math.round(delaySteps), Math.min(this.capacity - 1, this.filled - 1))
    );
    const readIdx = (currentIdx - clampedDelay + this.capacity) % this.capacity;
    return this.slots[readIdx];
  }
}
