/**
 * Shared simulation and UI interface contract for PushBot (Unitree G1).
 *
 * Coordinate convention for all public API snapshots and shove inputs:
 * - Three.js Y-up right-handed world coordinates:
 *   X = forward horizontal axis (robot faces +X)
 *   Y = vertical up axis (floor is at Y = 0)
 *   Z = lateral horizontal axis (robot right is +Z, robot left is -Z)
 * - Quaternions are [x, y, z, w] matching THREE.Quaternion.set(x, y, z, w).
 * - Internal MuJoCo Z-up coordinates are converted automatically at the boundary.
 */

export type PolicyId = 'g1_rl_locomotion';

export type PolicyTarget = 'primary' | 'ghost';

export interface CustomPolicyInfo {
  label: string;
  target: PolicyTarget;
  inputNames: string[];
  outputNames: string[];
  isRecurrent: boolean;
}

export type InferenceBackend = 'wasm';

export type CounterfactualPresetId =
  | 'off'
  | 'latency_36ms'
  | 'ice_floor'
  | 'weak_actuators'
  | 'sensor_noise'
  | 'combined_gap';

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type QuatXYZW = [number, number, number, number];

export type GeomType = 'plane' | 'sphere' | 'capsule' | 'box' | 'cylinder' | 'mesh';

export interface GeomSpec {
  id: number;
  name: string;
  bodyId: number;
  bodyName: string;
  type: GeomType;
  /** MuJoCo geom size parameters converted for Three.js construction:
   * - box: [halfX, halfY, halfZ] in Three.js local body frame
   * - capsule: [radius, halfLength, 0] (capsule axis along local Y in Three.js)
   * - cylinder: [radius, halfLength, 0]
   * - sphere: [radius, 0, 0]
   * - plane: [halfX, halfZ, 0]
   * - mesh: [1, 1, 1] (see meshFile and meshScale)
   */
  size: Vec3;
  /** Public URL to the STL mesh file when type === 'mesh', e.g. '/assets/g1/meshes/pelvis.STL'. */
  meshFile?: string;
  /** Scale vector for STL mesh when type === 'mesh'. */
  meshScale?: Vec3;
  /** Local position offset inside parent body in Three.js Y-up frame. */
  localPos: Vec3;
  /** Local orientation offset inside parent body as [x, y, z, w]. */
  localQuat: QuatXYZW;
  /** RGBA color in [0, 1]. */
  rgba: [number, number, number, number];
  /** True if this geom belongs to a throwable calibration test block. */
  isProjectile: boolean;
}

export interface BodyTransform {
  id: number;
  name: string;
  /** World position in Three.js Y-up coordinates (meters). */
  position: Vec3;
  /** World orientation in Three.js [x, y, z, w] convention. */
  quaternion: QuatXYZW;
  /** True for throwable calibration block bodies. */
  isProjectile: boolean;
  /** False when a pooled projectile is parked off-stage. */
  active: boolean;
}

export interface CapturePointState {
  /** Center of Mass ground projection [x, z] in Three.js world meters. */
  comXZ: Vec2;
  /** Center of Mass height (meters above floor). */
  comHeight: number;
  /** Center of Mass horizontal velocity [vx, vz] (m/s). */
  comVelXZ: Vec2;
  /** Linear Inverted Pendulum Capture Point [xi_x, xi_z] in Three.js world meters. */
  capturePointXZ: Vec2;
  /** Convex hull vertices of the foot support polygon in [x, z] meters (CCW order). */
  supportPolygonXZ: Vec2[];
  /** Signed distance from Capture Point to support polygon boundary (meters).
   * Positive = inside support polygon (stable), Negative = outside (falling/stepping needed).
   */
  stabilityMarginM: number;
  /** Natural LIPM pendulum frequency omega0 = sqrt(g / z_com) (rad/s). */
  omega0: number;
  /** Left and right foot ground contact flags. */
  leftFootContact: boolean;
  rightFootContact: boolean;
}

export interface FootGrfTelemetry {
  /** World-space foot contact origin in Three.js Y-up coords (meters). */
  origin: Vec3;
  /** 3D Ground-Reaction Force vector in Three.js Y-up coords (Newtons). */
  forceN: Vec3;
  /** Total GRF magnitude in Newtons. */
  magnitudeN: number;
  /** True when the foot is in active floor contact. */
  inContact: boolean;
}

export interface JointTorqueTelemetry {
  /** MuJoCo joint name, e.g. 'left_knee_joint'. */
  jointName: string;
  /** Associated robot body name for 3D Force X-Ray heat-mapping, e.g. 'left_knee_link'. */
  bodyName: string;
  /** Applied joint torque in N*m. */
  torqueNm: number;
  /** Actuator torque limit in N*m from g1_12dof.xml. */
  limitNm: number;
  /** Normalized utilization ratio |torqueNm| / limitNm in [0, 1]. */
  utilization: number;
}

export interface VelocityCommand {
  /** Forward velocity command in m/s (-0.6 to 1.0). */
  vx: number;
  /** Lateral velocity command in m/s (-0.4 to 0.4). */
  vy: number;
  /** Yaw angular velocity command in rad/s (-0.8 to 0.8). */
  vyaw: number;
}

export interface ShoveEvent {
  /** World-space origin of the applied shove (hit point or pelvis CoM) in Three.js coords. */
  origin: Vec3;
  /** Applied force vector in Newtons in Three.js coords. */
  forceN: Vec3;
  /** Impulse magnitude in N*s (forceMagnitude * durationSec). */
  impulseNs: number;
  /** Remaining duration of this shove pulse (seconds). */
  remainingSec: number;
  /** Total duration of this shove pulse (seconds). */
  durationSec: number;
  /** Target body or link name that received the shove (e.g. 'pelvis', 'left_shoulder_pitch_link'). */
  targetBodyName?: string;
}

export interface CounterfactualPreset {
  id: CounterfactualPresetId;
  label: string;
  shortLabel: string;
  description: string;
  controlLatencyMs: number;
  floorFriction: number;
  actuatorStrength: number;
  sensorNoiseStd: number;
}

export const COUNTERFACTUAL_PRESETS: Record<CounterfactualPresetId, CounterfactualPreset> = {
  off: {
    id: 'off',
    label: 'Off (Single World)',
    shortLabel: 'Off',
    description: 'Disable the counterfactual ghost twin.',
    controlLatencyMs: 0,
    floorFriction: 1.0,
    actuatorStrength: 1.0,
    sensorNoiseStd: 0.0,
  },
  latency_36ms: {
    id: 'latency_36ms',
    label: '+36 ms Control Latency',
    shortLabel: '+36 ms Delay',
    description:
      'Ghost runs the same RL policy with a 36 ms action delay (18 physics steps), compared against the primary at default conditions.',
    controlLatencyMs: 36,
    floorFriction: 1.0,
    actuatorStrength: 1.0,
    sensorNoiseStd: 0.0,
  },
  ice_floor: {
    id: 'ice_floor',
    label: '0.30x Ice Floor',
    shortLabel: '0.30x Ice',
    description:
      'Ghost steps on low-friction ice (mu = 0.30) under the same perturbation, compared against the primary at default conditions.',
    controlLatencyMs: 0,
    floorFriction: 0.3,
    actuatorStrength: 1.0,
    sensorNoiseStd: 0.0,
  },
  weak_actuators: {
    id: 'weak_actuators',
    label: '0.60x Weak Actuators',
    shortLabel: '0.60x Torque',
    description:
      'Ghost scales the whole PD joint torque and torque cap by 0.60x under the same shove, compared against the primary at default conditions.',
    controlLatencyMs: 0,
    floorFriction: 1.0,
    actuatorStrength: 0.6,
    sensorNoiseStd: 0.0,
  },
  sensor_noise: {
    id: 'sensor_noise',
    label: 'High IMU / Joint Noise',
    shortLabel: 'Sensor Noise',
    description:
      'Ghost receives noisy proprioceptive observations (sigma = 0.12), compared against the primary at default conditions.',
    controlLatencyMs: 0,
    floorFriction: 1.0,
    actuatorStrength: 1.0,
    sensorNoiseStd: 0.12,
  },
  combined_gap: {
    id: 'combined_gap',
    label: 'Combined perturbation (36 ms, mu 0.45, 0.8x torque, noise 0.03)',
    shortLabel: 'Combined perturbation',
    description:
      'Combined 36 ms action delay, 0.45 friction, 0.80x whole-PD torque scale, and 0.03 observation noise.',
    controlLatencyMs: 36,
    floorFriction: 0.45,
    actuatorStrength: 0.8,
    sensorNoiseStd: 0.03,
  },
};

export interface GhostSnapshot {
  /** True while the ghost twin is actively diverging after a perturbation. */
  active: boolean;
  /** Active counterfactual preset ID. */
  preset: CounterfactualPresetId;
  /** Human-readable preset label. */
  label: string;
  /** True when the counterfactual ghost crosses the fall threshold. */
  hasFallen: boolean;
  /** Simulation time (s) when the ghost first fell, or null if upright. */
  fallTimeSec: number | null;
  /** Torso tilt angle (deg) recorded at the moment the ghost fell, or null if upright. */
  fallTiltDeg: number | null;
  /** Ghost torso tilt angle from upright in degrees. */
  torsoTiltDeg: number;
  /** Active policy label for the ghost twin (built-in or custom ONNX). */
  policyLabel: string;
  /** True when a custom user-uploaded ONNX policy is active on the ghost twin. */
  isCustomPolicy: boolean;
  /** Ghost pelvis world position in Three.js coords. */
  torsoPosition: Vec3;
  /** Robot link transforms in the counterfactual world. */
  bodies: BodyTransform[];
  /** Counterfactual world Capture Point telemetry. */
  capturePoint: CapturePointState;
}

export interface SimParams {
  policyId: PolicyId;
  /** Control observation-to-action delay in milliseconds (0 to 60 ms). */
  controlLatencyMs: number;
  /** Floor sliding friction coefficient (0.2 to 1.5, default 1.0). */
  floorFriction: number;
  /** Actuator torque scale multiplier (0.5 to 1.0, default 1.0). */
  actuatorStrength: number;
  /** Proprioceptive Gaussian observation noise std (0.0 to 0.15, default 0.0). */
  sensorNoiseStd: number;
  /** Desired base velocity command [vx, vy, vyaw] fed to the RL policy. */
  velocityCommand: VelocityCommand;
  /** Active Counterfactual Ghost Twin perturbation preset. */
  counterfactualPreset: CounterfactualPresetId;
  /** Simulation playback pause flag. */
  paused: boolean;
}

export interface SimSnapshot {
  /** Simulation elapsed time in seconds. */
  simTime: number;
  /** Estimated real-time frame rate (Hz). */
  fps: number;
  /** Physics substep rate (Hz), 500 Hz (dt = 0.002 s). */
  physicsHz: number;
  /** Real-time factor (simulated seconds / wall seconds, clamped <= 1.0 when substeps saturate). */
  realTimeFactor: number;
  /** Policy inference rate (Hz), 50 Hz (decimation = 10). */
  policyHz: number;
  /** Last ONNX policy inference latency in milliseconds. */
  inferenceMs: number;
  /** Active ONNX Runtime backend. */
  backend: InferenceBackend;
  /** Active policy identifier. */
  policyId: PolicyId;
  /** Human-readable label for the active primary policy (built-in or custom ONNX). */
  primaryPolicyLabel: string;
  /** True when a custom user-uploaded ONNX policy is active on the primary robot. */
  isCustomPrimaryPolicy: boolean;
  /** True when pelvis height or tilt crosses the fall threshold. */
  hasFallen: boolean;
  /** Simulation time (s) when the primary robot first fell, or null if upright. */
  fallTimeSec: number | null;
  /** Torso tilt angle (deg) recorded at the moment the primary robot fell, or null if upright. */
  fallTiltDeg: number | null;
  /** Current torso tilt angle from upright in degrees. */
  torsoTiltDeg: number;
  /** Peak impulse survived since last reset (N*s). */
  maxImpulseSurvivedNs: number;
  /** Current world-space pelvis position in Three.js coords. */
  torsoPosition: Vec3;
  /** All dynamic body transforms (robot links + active/inactive calibration blocks). */
  bodies: BodyTransform[];
  /** Real-time LIPM Capture Point and foot support polygon telemetry. */
  capturePoint: CapturePointState;
  /** Real-time 3D Ground-Reaction Force on left foot. */
  grfLeft: FootGrfTelemetry;
  /** Real-time 3D Ground-Reaction Force on right foot. */
  grfRight: FootGrfTelemetry;
  /** Per-joint torque telemetry for all 12 actuated leg joints. */
  jointTorques: JointTorqueTelemetry[];
  /** Highest-utilization joint this frame, or null if zero. */
  peakJointTorque: JointTorqueTelemetry | null;
  /** Ring buffer (up to 60 samples) of 3D CoM positions in Three.js coords. */
  comTrail: Vec3[];
  /** Ring buffer (up to 60 samples) of Capture Point ground positions [xi_x, 0.015, xi_z]. */
  captureTrail: Vec3[];
  /** Active shove event if a pulse is currently being applied, else null. */
  activeShove: ShoveEvent | null;
  /** Dual-world counterfactual ghost twin snapshot, or null when preset === 'off'. */
  ghost: GhostSnapshot | null;
  /** Current simulation parameters. */
  params: SimParams;
}

export interface BasinSweepAngleResult {
  /** Push direction angle in degrees (0 = +X forward, 90 = +Z right, 180 = -X back, 270 = -Z left). */
  angleDeg: number;
  /** Highest impulse magnitude (N*s) survived without falling for this angle. */
  maxSurvivedImpulseNs: number;
  /** Per-magnitude boolean survival flags matching BasinSweepResult.impulsesNs. */
  survivedByMagnitude: boolean[];
}

export interface BasinSweepConditionResult {
  id: 'nominal_deployment' | 'perturbed_deployment';
  label: string;
  shortLabel: string;
  conditions: {
    controlLatencyMs: number;
    floorFriction: number;
    actuatorStrength: number;
    sensorNoiseStd: number;
  };
  /** Per-angle survival results ordered 0..360 deg. */
  angles: BasinSweepAngleResult[];
  /** Overall fraction of (angle, impulse) trials survived in [0, 1]. */
  survivalRate: number;
  /** Mean maximum impulse survived across all angles (N*s). */
  meanThresholdNs: number;
}

export interface BasinSweepResult {
  /** Number of push angles tested (e.g. 16 or 24). */
  numAngles: number;
  /** Impulse magnitudes tested at each angle (N*s), ascending. */
  impulsesNs: number[];
  /** G1 RL policy evaluated under nominal conditions (0 ms delay, mu = 1.0, 1.0x torque). */
  nominalDeployment: BasinSweepConditionResult;
  /** G1 RL policy evaluated under current perturbed deployment conditions. */
  perturbedDeployment: BasinSweepConditionResult;
  /** Wall-clock compute time of the sweep in milliseconds. */
  elapsedMs: number;
  /** Number of evenly spaced gait phases tested per (angle, impulse) cell (all must survive). */
  phasesPerCell: number;
  /** Post-push recovery evaluation window in seconds. */
  evalWindowSec: number;
}

export interface BasinSweepProgress {
  completedTrials: number;
  totalTrials: number;
  currentLabel: string;
  fraction: number;
}

export interface PolicyMetadata {
  id: PolicyId;
  label: string;
  shortLabel: string;
  description: string;
  provenance: string;
  license: string;
  architecture: string;
  onnxUrl: string;
}

export const POLICY_CATALOG: Record<PolicyId, PolicyMetadata> = {
  g1_rl_locomotion: {
    id: 'g1_rl_locomotion',
    label: 'Unitree G1 RL Locomotion (LSTM)',
    shortLabel: 'G1 RL (LSTM)',
    description:
      'Official pre-trained recurrent locomotion policy from unitree_rl_gym (47-dim proprioceptive obs -> LSTM-64 -> MLP-32 -> 12 leg joint actions at 50 Hz).',
    provenance: 'unitreerobotics/unitree_rl_gym (deploy/pre_train/g1/motion.pt)',
    license: 'BSD-3-Clause (Unitree Robotics)',
    architecture: 'Obs(47) -> LSTM(64) -> Linear(32) -> ELU -> Linear(12)',
    onnxUrl: `${import.meta.env.BASE_URL}assets/g1_rl_locomotion.onnx`,
  },
};

export interface IPushBotEngine {
  /** Initializes MuJoCo WASM, loads Unitree G1 XML + STL meshes, and loads the ONNX RL policy. */
  init(): Promise<void>;
  /** Returns static geometry definitions for building Three.js STL/primitive meshes. */
  getGeomSpecs(): GeomSpec[];
  /** Advances physics by dtSec (real-time clamped) and returns the latest SimSnapshot. */
  stepFrame(dtSec: number): Promise<SimSnapshot>;
  /** Returns the most recent SimSnapshot without advancing physics. */
  getSnapshot(): SimSnapshot;
  /** Resets robot pose, velocities, LSTM hidden state, projectiles, and ghost twin. */
  reset(): void;
  /** Applies a 3D shove pulse in Three.js world coordinates, optionally targeting a specific
   * body link and world-space hit point (generating physically realistic clamped torque r x F).
   * Also snapshots and perturbs the Counterfactual Ghost Twin when enabled.
   */
  applyShove(
    forceN: Vec3,
    durationSec?: number,
    targetBodyName?: string,
    hitPointWorld?: Vec3
  ): void;
  /** Loads a custom user-supplied .onnx policy checkpoint for either the primary robot or ghost twin.
   * Validates observation (47-dim) and action (12-dim) dimensions and throws a clear error if incompatible.
   */
  loadCustomPolicy(
    label: string,
    buffer: ArrayBuffer,
    target?: PolicyTarget
  ): Promise<CustomPolicyInfo>;
  /** Restores the built-in Unitree G1 RL locomotion policy for the specified target (default: 'both'). */
  resetToDefaultPolicy(target?: PolicyTarget | 'both'): void;
  /** Launches a physical 2.5 kg calibration block toward the robot's knees or torso. */
  throwCube(target?: 'torso' | 'knees', speedMs?: number): void;
  /** Updates desired locomotion velocity command [vx, vy, vyaw] in real time. */
  setVelocityCommand(vx: number, vy: number, vyaw: number): void;
  /** Updates live simulation parameters (latency, friction, actuator strength, noise, ghost preset, pause). */
  updateParams(partial: Partial<SimParams>): void;
  /** Runs a deterministic multi-angle x multi-impulse push survival grid comparison
   * between Nominal Deployment and Perturbed Deployment. Each cell tests 4 evenly spaced
   * gait phases (+0.0, +0.2, +0.4, +0.6 s) over a 3.0 s recovery window and requires all
   * 4 phases to survive; each ray stops at the first failure.
   */
  runBasinSweep(
    onProgress?: (progress: BasinSweepProgress) => void,
    options?: { numAngles?: number; impulsesNs?: number[] }
  ): Promise<BasinSweepResult>;
  /** Disposes MuJoCo WASM memory and ONNX sessions. */
  dispose(): void;
}
