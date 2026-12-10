import { describe, expect, it } from 'vitest';
import { ActionLatencyBuffer } from '../src/sim/latencyBuffer';
import { COUNTERFACTUAL_PRESETS } from '../src/types/sim';

describe('ActionLatencyBuffer', () => {
  it('returns the current action immediately when delaySteps is 0', () => {
    const buf = new ActionLatencyBuffer(3, 16);
    const a1 = new Float32Array([1, 2, 3]);
    const out1 = buf.pushAndRead(a1, 0);
    expect(Array.from(out1)).toEqual([1, 2, 3]);

    const a2 = new Float32Array([4, 5, 6]);
    const out2 = buf.pushAndRead(a2, 0);
    expect(Array.from(out2)).toEqual([4, 5, 6]);
  });

  it('delays actions by exact number of steps in FIFO ring order', () => {
    const buf = new ActionLatencyBuffer(2, 10);
    const seq = [
      new Float32Array([1, 10]),
      new Float32Array([2, 20]),
      new Float32Array([3, 30]),
      new Float32Array([4, 40]),
      new Float32Array([5, 50]),
    ];

    // Push with delay = 2 steps
    expect(Array.from(buf.pushAndRead(seq[0], 2))).toEqual([1, 10]); // only 1 item filled
    expect(Array.from(buf.pushAndRead(seq[1], 2))).toEqual([1, 10]); // 1 step back available
    expect(Array.from(buf.pushAndRead(seq[2], 2))).toEqual([1, 10]); // 2 steps back = seq[0]
    expect(Array.from(buf.pushAndRead(seq[3], 2))).toEqual([2, 20]); // 2 steps back = seq[1]
    expect(Array.from(buf.pushAndRead(seq[4], 2))).toEqual([3, 30]); // 2 steps back = seq[2]
  });

  it('clears history cleanly on reset', () => {
    const buf = new ActionLatencyBuffer(2, 8);
    buf.pushAndRead(new Float32Array([9, 9]), 2);
    buf.pushAndRead(new Float32Array([8, 8]), 2);
    buf.reset();
    const out = buf.pushAndRead(new Float32Array([1, 2]), 2);
    expect(Array.from(out)).toEqual([1, 2]);
  });

  it('matches latency_36ms and combined_gap preset delay to exact presetMs / 2 integer physics steps', () => {
    for (const presetId of ['latency_36ms', 'combined_gap'] as const) {
      const presetMs = COUNTERFACTUAL_PRESETS[presetId].controlLatencyMs;
      const expectedSteps = presetMs / 2;
      expect(Number.isInteger(expectedSteps)).toBe(true);
      expect(expectedSteps).toBe(18);

      const buf = new ActionLatencyBuffer(1, 64);
      for (let step = 0; step <= expectedSteps; step++) {
        const out = buf.pushAndRead(new Float32Array([step]), expectedSteps);
        if (step < expectedSteps) {
          expect(out[0]).toBe(0);
        } else {
          expect(out[0]).toBe(0);
        }
      }
      // One more push: should read step 1 (delayed by exactly expectedSteps = 18)
      const nextOut = buf.pushAndRead(new Float32Array([expectedSteps + 1]), expectedSteps);
      expect(nextOut[0]).toBe(1);
    }
  });
});
