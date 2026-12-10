import { describe, expect, it } from 'vitest';
import {
  aggregateConditionSweep,
  executeBasinSweep,
  type SweepConditionSpec,
} from '../src/sim/basinSweep';

const NOMINAL_SPEC: SweepConditionSpec = {
  id: 'nominal_deployment',
  label: 'Nominal Deployment (0 ms, mu 1.0)',
  shortLabel: 'Nominal',
  conditions: {
    controlLatencyMs: 0,
    floorFriction: 1.0,
    actuatorStrength: 1.0,
    sensorNoiseStd: 0,
  },
};

const PERTURBED_SPEC: SweepConditionSpec = {
  id: 'perturbed_deployment',
  label: 'Combined perturbation (36 ms, mu 0.45, 0.8x torque, noise 0.03)',
  shortLabel: 'Combined perturbation',
  conditions: {
    controlLatencyMs: 36,
    floorFriction: 0.45,
    actuatorStrength: 0.8,
    sensorNoiseStd: 0.03,
  },
};

describe('Basin Sweep Aggregation & Execution', () => {
  it('aggregates survival rate and mean impulse threshold accurately', () => {
    const impulses = [10, 20, 30, 40];
    const angles = [
      { angleDeg: 0, maxSurvivedImpulseNs: 30, survivedByMagnitude: [true, true, true, false] },
      { angleDeg: 90, maxSurvivedImpulseNs: 20, survivedByMagnitude: [true, true, false, false] },
      { angleDeg: 180, maxSurvivedImpulseNs: 40, survivedByMagnitude: [true, true, true, true] },
      { angleDeg: 270, maxSurvivedImpulseNs: 10, survivedByMagnitude: [true, false, false, false] },
    ];
    const summary = aggregateConditionSweep(NOMINAL_SPEC, angles, impulses);
    expect(summary.survivalRate).toBeCloseTo(10 / 16, 6);
    expect(summary.meanThresholdNs).toBeCloseTo(25, 6);
  });

  it('executes both deployment conditions, short-circuits monotonic failures, and reports progress', async () => {
    const progressEvents: number[] = [];
    const result = await executeBasinSweep(
      async ({ conditionId, impulseNs }) => {
        const threshold = conditionId === 'nominal_deployment' ? 40 : 20;
        return impulseNs <= threshold;
      },
      NOMINAL_SPEC,
      PERTURBED_SPEC,
      { numAngles: 6, impulsesNs: [10, 20, 30, 40, 50] },
      (p) => progressEvents.push(p.fraction)
    );

    expect(result.numAngles).toBe(6);
    expect(result.nominalDeployment.meanThresholdNs).toBeCloseTo(40, 6);
    expect(result.perturbedDeployment.meanThresholdNs).toBeCloseTo(20, 6);
    expect(result.nominalDeployment.survivalRate).toBeGreaterThan(
      result.perturbedDeployment.survivalRate
    );
    expect(progressEvents.length).toBe(12); // 2 conditions * 6 angles
    expect(progressEvents[progressEvents.length - 1]).toBeCloseTo(1, 6);
  });
});
