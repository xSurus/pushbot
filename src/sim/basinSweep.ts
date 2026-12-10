import type {
  BasinSweepAngleResult,
  BasinSweepConditionResult,
  BasinSweepProgress,
  BasinSweepResult,
} from '../types/sim';

export const DEFAULT_SWEEP_ANGLES = 16;
export const DEFAULT_SWEEP_IMPULSES_NS = [15, 25, 35, 48, 62];

export interface SweepConditions {
  controlLatencyMs: number;
  floorFriction: number;
  actuatorStrength: number;
  sensorNoiseStd: number;
}

export interface SweepConditionSpec {
  id: 'nominal_deployment' | 'perturbed_deployment';
  label: string;
  shortLabel: string;
  conditions: SweepConditions;
}

export interface SweepTrialInput {
  conditionId: 'nominal_deployment' | 'perturbed_deployment';
  conditions: SweepConditions;
  angleDeg: number;
  impulseNs: number;
}

export type SweepTrialRunner = (trial: SweepTrialInput) => Promise<boolean>;

/**
 * Aggregates raw per-angle survival booleans into summary metrics for a deployment condition.
 */
export function aggregateConditionSweep(
  spec: SweepConditionSpec,
  angles: BasinSweepAngleResult[],
  impulsesNs: number[]
): BasinSweepConditionResult {
  const totalTrials = angles.length * impulsesNs.length;
  let survivedCount = 0;
  let thresholdSum = 0;

  for (const angle of angles) {
    thresholdSum += angle.maxSurvivedImpulseNs;
    for (const ok of angle.survivedByMagnitude) {
      if (ok) survivedCount += 1;
    }
  }

  return {
    id: spec.id,
    label: spec.label,
    shortLabel: spec.shortLabel,
    conditions: { ...spec.conditions },
    angles,
    survivalRate: totalTrials > 0 ? survivedCount / totalTrials : 0,
    meanThresholdNs: angles.length > 0 ? thresholdSum / angles.length : 0,
  };
}

/**
 * Runs a deterministic multi-angle x multi-impulse push survival grid across
 * `numAngles` push directions and `impulsesNs` magnitudes comparing the Unitree G1
 * RL policy under nominal vs. perturbed deployment conditions.
 */
export async function executeBasinSweep(
  runTrial: SweepTrialRunner,
  nominalSpec: SweepConditionSpec,
  perturbedSpec: SweepConditionSpec,
  options?: {
    numAngles?: number;
    impulsesNs?: number[];
    phasesPerCell?: number;
    evalWindowSec?: number;
  },
  onProgress?: (progress: BasinSweepProgress) => void
): Promise<BasinSweepResult> {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const numAngles = Math.max(4, options?.numAngles ?? DEFAULT_SWEEP_ANGLES);
  const impulsesNs = [...(options?.impulsesNs ?? DEFAULT_SWEEP_IMPULSES_NS)].sort((a, b) => a - b);

  const specs: SweepConditionSpec[] = [nominalSpec, perturbedSpec];
  const totalTrials = specs.length * numAngles * impulsesNs.length;
  let completedTrials = 0;

  const resultsByCondition: Record<
    'nominal_deployment' | 'perturbed_deployment',
    BasinSweepAngleResult[]
  > = {
    nominal_deployment: [],
    perturbed_deployment: [],
  };

  for (const spec of specs) {
    for (let aIdx = 0; aIdx < numAngles; aIdx++) {
      const angleDeg = (aIdx * 360) / numAngles;
      const survivedByMagnitude: boolean[] = [];
      let maxSurvivedImpulseNs = 0;
      let alreadyFailed = false;

      for (const impulseNs of impulsesNs) {
        let survived = false;
        if (!alreadyFailed) {
          survived = await runTrial({
            conditionId: spec.id,
            conditions: spec.conditions,
            angleDeg,
            impulseNs,
          });
          if (survived) {
            maxSurvivedImpulseNs = impulseNs;
          } else {
            // Monotonic short-circuit along the same push ray
            alreadyFailed = true;
          }
        }
        survivedByMagnitude.push(survived);
        completedTrials += 1;
      }

      resultsByCondition[spec.id].push({
        angleDeg,
        maxSurvivedImpulseNs,
        survivedByMagnitude,
      });

      if (onProgress) {
        onProgress({
          completedTrials,
          totalTrials,
          currentLabel: spec.shortLabel,
          fraction: totalTrials > 0 ? completedTrials / totalTrials : 1,
        });
      }

      // Yield briefly to keep browser UI responsive during the gauntlet
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  return {
    numAngles,
    impulsesNs,
    nominalDeployment: aggregateConditionSweep(
      nominalSpec,
      resultsByCondition.nominal_deployment,
      impulsesNs
    ),
    perturbedDeployment: aggregateConditionSweep(
      perturbedSpec,
      resultsByCondition.perturbed_deployment,
      impulsesNs
    ),
    elapsedMs: t1 - t0,
    phasesPerCell: options?.phasesPerCell ?? 4,
    evalWindowSec: options?.evalWindowSec ?? 3.0,
  };
}
