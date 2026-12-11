import loadMujoco from 'mujoco-js';
import {
  COUNTERFACTUAL_PRESETS,
  type BasinSweepProgress,
  type BasinSweepResult,
  type BodyTransform,
  type CapturePointState,
  type CustomPolicyInfo,
  type FootGrfTelemetry,
  type GeomSpec,
  type GeomType,
  type GhostSnapshot,
  type IPushBotEngine,
  type JointTorqueTelemetry,
  type PolicyId,
  type PolicyTarget,
  type QuatXYZW,
  type ShoveEvent,
  type SimParams,
  type SimSnapshot,
  type Vec2,
  type Vec3,
} from '../types/sim';
import {
  executeBasinSweep,
  type SweepConditionSpec,
  type SweepConditions,
} from './basinSweep';
import { evaluateCapturePointState } from './capturePoint';
import { ActionLatencyBuffer } from './latencyBuffer';
import {
  cloneLstmState,
  createZeroLstmState,
  OnnxPolicyRunner,
  POLICY_ACT_DIM,
  POLICY_OBS_DIM,
  type LstmState,
} from './onnxPolicy';

// Official unitree_rl_gym g1.yaml physics & control timing
const PHYSICS_DT = 0.002; // 500 Hz physics substeps
const PHYSICS_HZ = Math.round(1 / PHYSICS_DT);
const POLICY_DECIMATION = 10; // 50 Hz RL policy inference
const POLICY_HZ = PHYSICS_HZ / POLICY_DECIMATION;

const GAIT_PERIOD_SEC = 0.8;
const INITIAL_PELVIS_Z = 0.793;
const FALL_HEIGHT_THRESHOLD = 0.42;
const FALL_TILT_DEG_THRESHOLD = 55;
const PASSIVE_FALL_KD = 1.5; // Gentle passive joint damping (Nm*s/rad) once fallen
const PASSIVE_FALL_TORQUE_CLAMP_NM = 8.0; // Safe low ceiling so fallen robot settles calmly
const MAX_SHOVE_LEVER_ARM_M = 0.55;
const MAX_SHOVE_TORQUE_NM = 110.0;
const TRAIL_MAX_POINTS = 60;

// Official Unitree G1 12-DoF leg actuator joint names & associated body names
const ACTUATOR_JOINTS: ReadonlyArray<{ joint: string; body: string; limitNm: number }> = [
  { joint: 'left_hip_pitch_joint', body: 'left_hip_pitch_link', limitNm: 88 },
  { joint: 'left_hip_roll_joint', body: 'left_hip_roll_link', limitNm: 139 },
  { joint: 'left_hip_yaw_joint', body: 'left_hip_yaw_link', limitNm: 88 },
  { joint: 'left_knee_joint', body: 'left_knee_link', limitNm: 139 },
  { joint: 'left_ankle_pitch_joint', body: 'left_ankle_pitch_link', limitNm: 50 },
  { joint: 'left_ankle_roll_joint', body: 'left_ankle_roll_link', limitNm: 50 },
  { joint: 'right_hip_pitch_joint', body: 'right_hip_pitch_link', limitNm: 88 },
  { joint: 'right_hip_roll_joint', body: 'right_hip_roll_link', limitNm: 139 },
  { joint: 'right_hip_yaw_joint', body: 'right_hip_yaw_link', limitNm: 88 },
  { joint: 'right_knee_joint', body: 'right_knee_link', limitNm: 139 },
  { joint: 'right_ankle_pitch_joint', body: 'right_ankle_pitch_link', limitNm: 50 },
  { joint: 'right_ankle_roll_joint', body: 'right_ankle_roll_link', limitNm: 50 },
];

// Official g1.yaml PD gains, default joint angles, and observation scales
const PD_KP = new Float32Array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40]);
const PD_KD = new Float32Array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2]);
const DEFAULT_ANGLES = new Float32Array([
  -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
  -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
]);

const ANG_VEL_SCALE = 0.25;
const DOF_POS_SCALE = 1.0;
const DOF_VEL_SCALE = 0.05;
const ACTION_SCALE = 0.25;
const CMD_SCALE: Vec3 = [2.0, 2.0, 0.25];

// 27 official Unitree G1 STL meshes referenced by g1_12dof.xml
export const G1_MESH_FILES: readonly string[] = [
  'pelvis.STL',
  'pelvis_contour_link.STL',
  'left_hip_pitch_link.STL',
  'left_hip_roll_link.STL',
  'left_hip_yaw_link.STL',
  'left_knee_link.STL',
  'left_ankle_pitch_link.STL',
  'left_ankle_roll_link.STL',
  'right_hip_pitch_link.STL',
  'right_hip_roll_link.STL',
  'right_hip_yaw_link.STL',
  'right_knee_link.STL',
  'right_ankle_pitch_link.STL',
  'right_ankle_roll_link.STL',
  'torso_link_23dof_rev_1_0.STL',
  'logo_link.STL',
  'head_link.STL',
  'left_shoulder_pitch_link.STL',
  'left_shoulder_roll_link.STL',
  'left_shoulder_yaw_link.STL',
  'left_elbow_link.STL',
  'left_wrist_roll_rubber_hand.STL',
  'right_shoulder_pitch_link.STL',
  'right_shoulder_roll_link.STL',
  'right_shoulder_yaw_link.STL',
  'right_elbow_link.STL',
  'right_wrist_roll_rubber_hand.STL',
];

const NUM_PROJECTILES = 4;

// G1 foot sole contact sphere corners in ankle_roll_link local frame (from g1_12dof.xml)
const FOOT_LOCAL_CORNERS_MJ: ReadonlyArray<Vec3> = [
  [-0.05, 0.025, -0.03],
  [-0.05, -0.025, -0.03],
  [0.12, 0.03, -0.03],
  [0.12, -0.03, -0.03],
];

// MuJoCo geom enum codes (mjtGeom)
const MJ_GEOM_PLANE = 0;
const MJ_GEOM_SPHERE = 2;
const MJ_GEOM_CAPSULE = 3;
const MJ_GEOM_CYLINDER = 5;
const MJ_GEOM_BOX = 6;
const MJ_GEOM_MESH = 7;

// --- Coordinate Transforms (MuJoCo Z-up <-> Three.js Y-up) ---

function mjPosToThree(mx: number, my: number, mz: number): Vec3 {
  return [mx, mz, -my];
}

function threeVecToMj(tx: number, ty: number, tz: number): Vec3 {
  return [tx, -tz, ty];
}

function mjQuatToThree(w: number, x: number, y: number, z: number): QuatXYZW {
  return [x, z, -y, w];
}

/**
 * Exact projected gravity orientation formula from unitree_rl_gym deploy_mujoco.py.
 * Expects MuJoCo quaternion [qw, qx, qy, qz].
 */
function getGravityOrientationMj(qw: number, qx: number, qy: number, qz: number): Vec3 {
  return [
    2 * (-qz * qx + qw * qy),
    -2 * (qz * qy + qw * qx),
    1 - 2 * (qw * qw + qz * qz),
  ];
}

function getYawFromMjQuat(qw: number, qx: number, qy: number, qz: number): number {
  return Math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
}

function quatConjMj(w: number, x: number, y: number, z: number): [number, number, number, number] {
  return [w, -x, -y, -z];
}

function quatMulMj(
  aw: number,
  ax: number,
  ay: number,
  az: number,
  bw: number,
  bx: number,
  by: number,
  bz: number
): [number, number, number, number] {
  return [
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ];
}

function rotateVecByMjQuat(
  w: number,
  qx: number,
  qy: number,
  qz: number,
  vx: number,
  vy: number,
  vz: number
): Vec3 {
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + w * tx + (qy * tz - qz * ty),
    vy + w * ty + (qz * tx - qx * tz),
    vz + w * tz + (qx * ty - qy * tx),
  ];
}

function readCString(bytes: Uint8Array, offset: number): string {
  if (offset < 0 || offset >= bytes.length) return '';
  let end = offset;
  while (end < bytes.length && bytes[end] !== 0) end += 1;
  return new TextDecoder().decode(bytes.subarray(offset, end));
}

/** Deterministic Box-Muller Gaussian PRNG for reproducible sensor noise. */
class SeededNormalRng {
  private state: number;
  constructor(seed: number = 1337) {
    this.state = seed >>> 0;
  }
  clone(): SeededNormalRng {
    const copy = new SeededNormalRng(0);
    copy.state = this.state;
    return copy;
  }
  nextUniform(): number {
    // Mulberry32
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  nextGaussian(): number {
    const u1 = Math.max(1e-7, this.nextUniform());
    const u2 = this.nextUniform();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
}

export interface PushBotEngineOptions {
  /** Optional preloaded scene_pushbot.xml text (useful in Node/Vitest). */
  sceneXml?: string;
  /** Optional preloaded g1_12dof.xml text (useful in Node/Vitest). */
  robotXml?: string;
  /** Optional preloaded STL mesh byte buffers keyed by filename, e.g. 'pelvis.STL'. */
  meshBuffers?: Record<string, Uint8Array>;
  /** Optional preloaded ONNX buffers (useful in Node/Vitest). */
  onnxBuffers?: Partial<Record<PolicyId, Uint8Array>>;
}

export interface SettledPhaseTelemetry {
  step: number;
  offsetSec: number;
  xM: number;
  yM: number;
  yawDeg: number;
}

export interface DirectionalPhaseProbeEntry {
  angleDeg: number;
  impulseNs: number;
  forceMjPhase0: Vec3;
  pelvisDeltaYPhase0M: number;
  survivedByPhase: boolean[];
  allSurvived: boolean;
}

export interface DirectionalPhaseProbeResult {
  settledPhases: SettledPhaseTelemetry[];
  entries: DirectionalPhaseProbeEntry[];
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type MujocoModule = any;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type MjModelHandle = any;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type MjDataHandle = any;

interface WorldState {
  data: MjDataHandle;
  lstmState: LstmState;
  latencyBuffer: ActionLatencyBuffer;
  lastAction: Float32Array;
  targetDofPos: Float32Array;
  substepCounter: number;
  activeShove: ShoveEvent | null;
  activeShoveBodyId: number;
  activeShoveForceMj: Vec3;
  activeShoveTorqueMj: Vec3;
  activeShoveHitOffsetMj: Vec3;
  hasFallen: boolean;
  fallTimeSec: number | null;
  fallTiltDeg: number | null;
  torsoTiltDeg: number;
  prevComMj: Vec3;
  comVelMj: Vec3;
  projectileActive: boolean[];
  nextProjectileSlot: number;
  jointTorques: JointTorqueTelemetry[];
  grfLeft: FootGrfTelemetry;
  grfRight: FootGrfTelemetry;
  rng: SeededNormalRng;
}

function createEmptyGrf(): FootGrfTelemetry {
  return {
    origin: [0, 0, 0],
    forceN: [0, 0, 0],
    magnitudeN: 0,
    inContact: false,
  };
}

export class PushBotEngine implements IPushBotEngine {
  private readonly options: PushBotEngineOptions;
  private mj: MujocoModule = null;
  private model: MjModelHandle = null;
  private primary!: WorldState;
  private ghost!: WorldState;
  private ghostActive = false;

  private readonly policyRunner = new OnnxPolicyRunner();
  private initialized = false;

  private bodyNames: string[] = [];
  private bodyNameToId = new Map<string, number>();
  private geomSpecs: GeomSpec[] = [];
  private pelvisBodyId = 1;
  private leftFootBodyId = -1;
  private rightFootBodyId = -1;
  private floorGeomId = 0;
  private robotBodyIds: number[] = [];
  private projectileBodyIds: number[] = [];
  private projectileQposAdrs: number[] = [];
  private projectileDofAdrs: number[] = [];
  private jointQposAdrs: number[] = [];
  private jointDofAdrs: number[] = [];

  private params: SimParams = {
    policyId: 'g1_rl_locomotion',
    controlLatencyMs: 0,
    floorFriction: 1.0,
    actuatorStrength: 1.0,
    sensorNoiseStd: 0.0,
    velocityCommand: { vx: 0.0, vy: 0.0, vyaw: 0.0 },
    counterfactualPreset: 'latency_36ms',
    paused: false,
  };

  private accumulatorSec = 0;
  private lastInferenceMs = 0;
  private smoothedFps = 60;
  private smoothedRealTimeFactor = 1.0;
  private pendingImpulseCheckNs = 0;
  private pendingImpulseTimerSec = 0;
  private maxImpulseSurvivedNs = 0;
  private comTrail: Vec3[] = [];
  private captureTrail: Vec3[] = [];
  private lastSnapshot: SimSnapshot | null = null;

  constructor(options: PushBotEngineOptions = {}) {
    this.options = options;
  }

  async init(): Promise<void> {
    if (this.initialized) return;

    const baseUrl = import.meta.env.BASE_URL;

    const loadSceneXml = this.options.sceneXml
      ? Promise.resolve(this.options.sceneXml)
      : fetch(`${baseUrl}assets/g1/scene_pushbot.xml`).then((r) => {
          if (!r.ok) throw new Error(`Failed to fetch scene_pushbot.xml: ${r.status}`);
          return r.text();
        });

    const loadRobotXml = this.options.robotXml
      ? Promise.resolve(this.options.robotXml)
      : fetch(`${baseUrl}assets/g1/g1_12dof.xml`).then((r) => {
          if (!r.ok) throw new Error(`Failed to fetch g1_12dof.xml: ${r.status}`);
          return r.text();
        });

    const loadMeshes = this.options.meshBuffers
      ? Promise.resolve(this.options.meshBuffers)
      : Promise.all(
          G1_MESH_FILES.map(async (file) => {
            const res = await fetch(`${baseUrl}assets/g1/meshes/${file}`);
            if (!res.ok) throw new Error(`Failed to fetch mesh ${file}: ${res.status}`);
            return [file, new Uint8Array(await res.arrayBuffer())] as const;
          })
        ).then((entries) => Object.fromEntries(entries));

    const [mj, sceneXml, robotXml, meshBuffers] = await Promise.all([
      loadMujoco(),
      loadSceneXml,
      loadRobotXml,
      loadMeshes,
      this.policyRunner.init(this.options.onnxBuffers),
    ]);

    this.mj = mj;

    try {
      mj.FS.mkdir('/working');
    } catch {
      // May already exist across hot reloads
    }
    try {
      mj.FS.mount(mj.MEMFS, { root: '.' }, '/working');
    } catch {
      // Already mounted
    }
    try {
      mj.FS.mkdir('/working/meshes');
    } catch {
      // Already exists
    }

    mj.FS.writeFile('/working/scene_pushbot.xml', sceneXml);
    mj.FS.writeFile('/working/g1_12dof.xml', robotXml);
    for (const [fileName, bytes] of Object.entries(meshBuffers)) {
      mj.FS.writeFile(`/working/meshes/${fileName}`, bytes);
    }

    this.model = mj.MjModel.loadFromXML('/working/scene_pushbot.xml');
    this.primary = this.createWorldState(101);
    this.ghost = this.createWorldState(202);

    this.indexModelMetadata();
    this.initialized = true;
    this.reset();
  }

  private createWorldState(seed: number): WorldState {
    return {
      data: new this.mj.MjData(this.model),
      lstmState: createZeroLstmState(),
      latencyBuffer: new ActionLatencyBuffer(POLICY_ACT_DIM, 36),
      lastAction: new Float32Array(POLICY_ACT_DIM),
      targetDofPos: new Float32Array(DEFAULT_ANGLES),
      substepCounter: 0,
      activeShove: null,
      activeShoveBodyId: this.pelvisBodyId,
      activeShoveForceMj: [0, 0, 0],
      activeShoveTorqueMj: [0, 0, 0],
      activeShoveHitOffsetMj: [0, 0, 0],
      hasFallen: false,
      fallTimeSec: null,
      fallTiltDeg: null,
      torsoTiltDeg: 0,
      prevComMj: [0, 0, INITIAL_PELVIS_Z],
      comVelMj: [0, 0, 0],
      projectileActive: Array(NUM_PROJECTILES).fill(false),
      nextProjectileSlot: 0,
      jointTorques: ACTUATOR_JOINTS.map((j) => ({
        jointName: j.joint,
        bodyName: j.body,
        torqueNm: 0,
        limitNm: j.limitNm,
        utilization: 0,
      })),
      grfLeft: createEmptyGrf(),
      grfRight: createEmptyGrf(),
      rng: new SeededNormalRng(seed),
    };
  }

  private indexModelMetadata(): void {
    const model = this.model;
    const nameBytes: Uint8Array = model.names;

    this.bodyNames = [];
    this.bodyNameToId.clear();
    this.robotBodyIds = [];
    this.projectileBodyIds = [];
    this.projectileQposAdrs = [];
    this.projectileDofAdrs = [];

    for (let b = 0; b < model.nbody; b++) {
      const name = readCString(nameBytes, model.name_bodyadr[b]);
      this.bodyNames.push(name);
      if (name) {
        this.bodyNameToId.set(name, b);
      }
      if (b === 0) continue;
      if (name.startsWith('projectile_')) {
        this.projectileBodyIds.push(b);
      } else {
        this.robotBodyIds.push(b);
        if (name === 'pelvis') this.pelvisBodyId = b;
        if (name === 'left_ankle_roll_link') this.leftFootBodyId = b;
        if (name === 'right_ankle_roll_link') this.rightFootBodyId = b;
      }
    }

    // Index actuator joints and projectile free joints
    const jointNameToId = new Map<string, number>();
    for (let j = 0; j < model.njnt; j++) {
      const jName = readCString(nameBytes, model.name_jntadr[j]);
      jointNameToId.set(jName, j);
    }

    this.jointQposAdrs = [];
    this.jointDofAdrs = [];
    for (const spec of ACTUATOR_JOINTS) {
      const jId = jointNameToId.get(spec.joint);
      if (jId === undefined) {
        throw new Error(`Missing expected Unitree G1 joint "${spec.joint}" in MJCF.`);
      }
      this.jointQposAdrs.push(model.jnt_qposadr[jId]);
      this.jointDofAdrs.push(model.jnt_dofadr[jId]);
    }

    for (let p = 0; p < NUM_PROJECTILES; p++) {
      const jId = jointNameToId.get(`projectile_${p}_joint`);
      if (jId !== undefined) {
        this.projectileQposAdrs.push(model.jnt_qposadr[jId]);
        this.projectileDofAdrs.push(model.jnt_dofadr[jId]);
      }
    }

    // Index mesh names so geom_dataid resolves directly to public STL URLs
    const meshNames: string[] = [];
    for (let m = 0; m < model.nmesh; m++) {
      meshNames.push(readCString(nameBytes, model.name_meshadr[m]));
    }

    // Build deduplicated visual GeomSpecs for Three.js scene
    this.geomSpecs = [];
    for (let g = 0; g < model.ngeom; g++) {
      const gName = readCString(nameBytes, model.name_geomadr[g]);
      const bodyId = model.geom_bodyid[g];
      const bodyName = this.bodyNames[bodyId] ?? '';
      const mjType = model.geom_type[g];
      const group = model.geom_group ? model.geom_group[g] : 0;

      if (gName === 'floor') {
        this.floorGeomId = g;
      }

      const sx = model.geom_size[g * 3];
      const sy = model.geom_size[g * 3 + 1];
      const sz = model.geom_size[g * 3 + 2];

      let type: GeomType;
      let size: Vec3;
      let meshFile: string | undefined;
      let meshScale: Vec3 | undefined;

      if (mjType === MJ_GEOM_MESH) {
        // g1_12dof.xml duplicates mesh geoms in group=0 (collision) and group=1 (visual).
        // Emit only group=1 visual meshes to prevent z-fighting and double draw calls.
        if (group !== 1) continue;
        type = 'mesh';
        size = [1, 1, 1];
        const meshId = model.geom_dataid[g];
        const meshName = meshNames[meshId] ?? '';
        meshFile = `${import.meta.env.BASE_URL}assets/g1/meshes/${meshName}.STL`;
        meshScale = [1, 1, 1];
      } else if (mjType === MJ_GEOM_PLANE) {
        type = 'plane';
        size = [sx || 20, sy || 20, sz || 0.05];
      } else if (mjType === MJ_GEOM_SPHERE) {
        // Hide the 8 tiny 5mm foot-sole contact spheres from visual rendering
        if (sx <= 0.01 && !bodyName.startsWith('projectile_')) continue;
        type = 'sphere';
        size = [sx, 0, 0];
      } else if (mjType === MJ_GEOM_CAPSULE) {
        type = 'capsule';
        size = [sx, sy, 0];
      } else if (mjType === MJ_GEOM_CYLINDER) {
        type = 'cylinder';
        size = [sx, sy, 0];
      } else if (mjType === MJ_GEOM_BOX) {
        type = 'box';
        size = [sx, sz, sy];
      } else {
        continue;
      }

      let px = model.geom_pos[g * 3];
      let py = model.geom_pos[g * 3 + 1];
      let pz = model.geom_pos[g * 3 + 2];

      let qw = model.geom_quat[g * 4];
      let qx = model.geom_quat[g * 4 + 1];
      let qy = model.geom_quat[g * 4 + 2];
      let qz = model.geom_quat[g * 4 + 3];

      // Undo MuJoCo's internal mesh centering & principal-axis alignment (mesh_pos, mesh_quat)
      // because Three.js STLLoader loads raw un-centered STL vertices directly:
      //   T_geom = T_xml * T_mesh  =>  q_xml = q_geom * conj(q_mesh), p_xml = p_geom - R(q_xml) * p_mesh
      if (mjType === MJ_GEOM_MESH && model.mesh_pos && model.mesh_quat) {
        const meshId = model.geom_dataid[g];
        const mpx = model.mesh_pos[meshId * 3];
        const mpy = model.mesh_pos[meshId * 3 + 1];
        const mpz = model.mesh_pos[meshId * 3 + 2];
        const [mcw, mcx, mcy, mcz] = quatConjMj(
          model.mesh_quat[meshId * 4],
          model.mesh_quat[meshId * 4 + 1],
          model.mesh_quat[meshId * 4 + 2],
          model.mesh_quat[meshId * 4 + 3]
        );
        const [xw, xx, xy, xz] = quatMulMj(qw, qx, qy, qz, mcw, mcx, mcy, mcz);
        const [rx, ry, rz] = rotateVecByMjQuat(xw, xx, xy, xz, mpx, mpy, mpz);
        qw = xw;
        qx = xx;
        qy = xy;
        qz = xz;
        px -= rx;
        py -= ry;
        pz -= rz;
      }

      const rgba: [number, number, number, number] = [
        model.geom_rgba[g * 4],
        model.geom_rgba[g * 4 + 1],
        model.geom_rgba[g * 4 + 2],
        model.geom_rgba[g * 4 + 3],
      ];

      this.geomSpecs.push({
        id: g,
        name: gName || `${bodyName}_geom_${g}`,
        bodyId,
        bodyName,
        type,
        size,
        meshFile,
        meshScale,
        localPos: mjPosToThree(px, py, pz),
        localQuat: mjQuatToThree(qw, qx, qy, qz),
        rgba,
        isProjectile: bodyName.startsWith('projectile_'),
      });
    }
  }

  getGeomSpecs(): GeomSpec[] {
    return this.geomSpecs;
  }

  private resetWorld(world: WorldState, seed: number): void {
    this.mj.mj_resetData(this.model, world.data);
    world.data.qpos[0] = 0;
    world.data.qpos[1] = 0;
    world.data.qpos[2] = INITIAL_PELVIS_Z;
    world.data.qpos[3] = 1;
    world.data.qpos[4] = 0;
    world.data.qpos[5] = 0;
    world.data.qpos[6] = 0;

    for (let i = 0; i < POLICY_ACT_DIM; i++) {
      world.data.qpos[this.jointQposAdrs[i]] = DEFAULT_ANGLES[i];
    }

    for (let p = 0; p < this.projectileQposAdrs.length; p++) {
      const adr = this.projectileQposAdrs[p];
      world.data.qpos[adr + 0] = p;
      world.data.qpos[adr + 1] = -30;
      world.data.qpos[adr + 2] = 2.0;
      world.data.qpos[adr + 3] = 1;
      world.data.qpos[adr + 4] = 0;
      world.data.qpos[adr + 5] = 0;
      world.data.qpos[adr + 6] = 0;
      const dAdr = this.projectileDofAdrs[p];
      for (let k = 0; k < 6; k++) world.data.qvel[dAdr + k] = 0;
      world.projectileActive[p] = false;
    }

    world.data.ctrl.fill(0);
    world.data.xfrc_applied.fill(0);

    world.nextProjectileSlot = 0;
    world.lstmState = createZeroLstmState();
    world.latencyBuffer.reset();
    world.lastAction.fill(0);
    world.targetDofPos.set(DEFAULT_ANGLES);
    world.substepCounter = 0;
    world.activeShove = null;
    world.activeShoveBodyId = this.pelvisBodyId;
    world.activeShoveForceMj = [0, 0, 0];
    world.activeShoveTorqueMj = [0, 0, 0];
    world.activeShoveHitOffsetMj = [0, 0, 0];
    world.hasFallen = false;
    world.fallTimeSec = null;
    world.fallTiltDeg = null;
    world.torsoTiltDeg = 0;
    world.rng = new SeededNormalRng(seed);

    this.mj.mj_forward(this.model, world.data);
    world.prevComMj = this.computeRobotComMj(world.data);
    world.comVelMj = [0, 0, 0];
    this.extractContactsAndTorques(world);
  }

  /** Snapshots the physics and recurrent policy state from primary into ghost. */
  private snapshotPrimaryToGhost(): void {
    const src = this.primary;
    const dst = this.ghost;
    dst.data.qpos.set(src.data.qpos);
    dst.data.qvel.set(src.data.qvel);
    if (src.data.qacc_warmstart && dst.data.qacc_warmstart) {
      dst.data.qacc_warmstart.set(src.data.qacc_warmstart);
    }
    dst.data.ctrl.set(src.data.ctrl);
    dst.data.xfrc_applied.fill(0);
    dst.data.time = src.data.time;
    this.mj.mj_forward(this.model, dst.data);

    dst.lstmState = cloneLstmState(src.lstmState);
    src.latencyBuffer.copyInto(dst.latencyBuffer);
    dst.lastAction.set(src.lastAction);
    dst.targetDofPos.set(src.targetDofPos);
    dst.substepCounter = src.substepCounter;
    dst.hasFallen = src.hasFallen;
    dst.fallTimeSec = src.fallTimeSec;
    dst.fallTiltDeg = src.fallTiltDeg;
    dst.torsoTiltDeg = src.torsoTiltDeg;
    dst.prevComMj = [...src.prevComMj];
    dst.comVelMj = [...src.comVelMj];
    dst.projectileActive = [...src.projectileActive];
    dst.nextProjectileSlot = src.nextProjectileSlot;
    dst.activeShove = null;
    dst.activeShoveBodyId = this.pelvisBodyId;
    dst.activeShoveForceMj = [0, 0, 0];
    dst.activeShoveTorqueMj = [0, 0, 0];
    dst.activeShoveHitOffsetMj = [0, 0, 0];
    dst.rng = new SeededNormalRng(202 + src.substepCounter);
  }

  reset(): void {
    if (!this.initialized) return;
    this.resetWorld(this.primary, 101);
    this.resetWorld(this.ghost, 202);
    this.ghostActive = false;

    this.accumulatorSec = 0;
    this.smoothedRealTimeFactor = 1.0;
    this.pendingImpulseCheckNs = 0;
    this.pendingImpulseTimerSec = 0;
    this.maxImpulseSurvivedNs = 0;
    this.comTrail = [];
    this.captureTrail = [];

    this.lastSnapshot = this.buildSnapshot();
  }

  updateParams(partial: Partial<SimParams>): void {
    const prevPreset = this.params.counterfactualPreset;
    this.params = {
      ...this.params,
      ...partial,
      velocityCommand: partial.velocityCommand
        ? { ...partial.velocityCommand }
        : this.params.velocityCommand,
    };
    if (!this.isGhostEnabled()) {
      this.ghostActive = false;
    } else if (partial.counterfactualPreset && partial.counterfactualPreset !== prevPreset) {
      this.ghostActive = false;
    }
    if (this.initialized) {
      this.lastSnapshot = this.buildSnapshot();
    }
  }

  setVelocityCommand(vx: number, vy: number, vyaw: number): void {
    this.params.velocityCommand = {
      vx: Math.max(-0.6, Math.min(1.0, vx)),
      vy: Math.max(-0.4, Math.min(0.4, vy)),
      vyaw: Math.max(-0.8, Math.min(0.8, vyaw)),
    };
  }

  /**
   * Resolves a user-clicked or programmatic body/mesh name to a valid MuJoCo robot body ID.
   * Leg links map directly to their MuJoCo body; upper-body meshes attached rigidly to pelvis
   * in g1_12dof.xml (torso, head, shoulders, arms) map cleanly to pelvis while preserving
   * their realistic lever arm for torque r x F.
   */
  private resolveShoveBodyId(targetBodyName?: string): number {
    if (!targetBodyName) return this.pelvisBodyId;
    const directId = this.bodyNameToId.get(targetBodyName);
    if (
      directId !== undefined &&
      directId > 0 &&
      !targetBodyName.startsWith('projectile_')
    ) {
      return directId;
    }
    return this.pelvisBodyId;
  }

  /**
   * Returns a default local-frame lever arm (MuJoCo Z-up meters) relative to pelvis CoM
   * for upper-body link names when hitPointWorld is not explicitly provided.
   */
  private getDefaultUpperBodyLeverMj(targetBodyName?: string): Vec3 | null {
    if (!targetBodyName) return null;
    const lower = targetBodyName.toLowerCase();
    if (lower.includes('head')) return [0, 0, 0.36];
    if (lower.includes('torso') || lower.includes('logo')) return [0, 0, 0.14];
    if (lower.includes('left_shoulder') || lower.includes('left_elbow') || lower.includes('left_wrist')) {
      return [0, 0.14, 0.16];
    }
    if (lower.includes('right_shoulder') || lower.includes('right_elbow') || lower.includes('right_wrist')) {
      return [0, -0.14, 0.16];
    }
    return null;
  }

  private clearShoveXfrc(world: WorldState): void {
    const base = world.activeShoveBodyId * 6;
    if (base >= 0 && base + 5 < world.data.xfrc_applied.length) {
      for (let k = 0; k < 6; k++) {
        world.data.xfrc_applied[base + k] = 0;
      }
    }
  }

  private applyShoveToWorld(
    world: WorldState,
    forceN: Vec3,
    durationSec: number,
    targetBodyName?: string,
    hitPointWorld?: Vec3
  ): number {
    this.clearShoveXfrc(world);

    const dur = Math.max(0.02, Math.min(0.4, durationSec));
    const mag = Math.hypot(forceN[0], forceN[1], forceN[2]);
    const impulseNs = mag * dur;
    const bodyId = this.resolveShoveBodyId(targetBodyName);
    const forceMj = threeVecToMj(forceN[0], forceN[1], forceN[2]);

    const bodyComMj: Vec3 = [
      world.data.xipos[bodyId * 3],
      world.data.xipos[bodyId * 3 + 1],
      world.data.xipos[bodyId * 3 + 2],
    ];

    // Compute lever arm r = hitPoint - bodyCom in MuJoCo world coords
    let rx = 0;
    let ry = 0;
    let rz = 0;

    if (hitPointWorld) {
      const hitMj = threeVecToMj(hitPointWorld[0], hitPointWorld[1], hitPointWorld[2]);
      rx = hitMj[0] - bodyComMj[0];
      ry = hitMj[1] - bodyComMj[1];
      rz = hitMj[2] - bodyComMj[2];
    } else if (bodyId === this.pelvisBodyId) {
      const localLever = this.getDefaultUpperBodyLeverMj(targetBodyName);
      if (localLever) {
        const qw = world.data.xquat[bodyId * 4];
        const qx = world.data.xquat[bodyId * 4 + 1];
        const qy = world.data.xquat[bodyId * 4 + 2];
        const qz = world.data.xquat[bodyId * 4 + 3];
        const rot = rotateVecByMjQuat(qw, qx, qy, qz, localLever[0], localLever[1], localLever[2]);
        rx = rot[0];
        ry = rot[1];
        rz = rot[2];
      }
    }

    // Clamp lever arm so far-off clicks never destabilize the solver
    const rLen = Math.hypot(rx, ry, rz);
    if (rLen > MAX_SHOVE_LEVER_ARM_M) {
      const scale = MAX_SHOVE_LEVER_ARM_M / rLen;
      rx *= scale;
      ry *= scale;
      rz *= scale;
    }

    // Torque tau = r x F (MuJoCo world frame), safely clamped
    let tx = ry * forceMj[2] - rz * forceMj[1];
    let ty = rz * forceMj[0] - rx * forceMj[2];
    let tz = rx * forceMj[1] - ry * forceMj[0];
    const tauMag = Math.hypot(tx, ty, tz);
    if (tauMag > MAX_SHOVE_TORQUE_NM) {
      const scale = MAX_SHOVE_TORQUE_NM / tauMag;
      tx *= scale;
      ty *= scale;
      tz *= scale;
    }

    const originThree = hitPointWorld
      ? ([...hitPointWorld] as Vec3)
      : mjPosToThree(bodyComMj[0] + rx, bodyComMj[1] + ry, bodyComMj[2] + rz);

    world.activeShoveBodyId = bodyId;
    world.activeShoveForceMj = forceMj;
    world.activeShoveTorqueMj = [tx, ty, tz];
    world.activeShoveHitOffsetMj = [rx, ry, rz];
    world.activeShove = {
      origin: originThree,
      forceN: [...forceN],
      impulseNs,
      remainingSec: dur,
      durationSec: dur,
      targetBodyName: targetBodyName ?? this.bodyNames[bodyId] ?? 'pelvis',
    };
    return impulseNs;
  }

  private isGhostEnabled(): boolean {
    return (
      this.params.counterfactualPreset !== 'off' ||
      this.policyRunner.hasCustomPolicy('ghost')
    );
  }

  applyShove(
    forceN: Vec3,
    durationSec: number = 0.12,
    targetBodyName?: string,
    hitPointWorld?: Vec3
  ): void {
    if (!this.initialized) return;

    // Trigger Counterfactual Ghost Twin snapshot right before applying the shove
    if (this.isGhostEnabled()) {
      this.snapshotPrimaryToGhost();
      this.ghostActive = true;
      this.applyShoveToWorld(this.ghost, forceN, durationSec, targetBodyName, hitPointWorld);
    }

    const impulseNs = this.applyShoveToWorld(
      this.primary,
      forceN,
      durationSec,
      targetBodyName,
      hitPointWorld
    );
    if (!this.primary.hasFallen && impulseNs > this.pendingImpulseCheckNs) {
      this.pendingImpulseCheckNs = impulseNs;
      this.pendingImpulseTimerSec = 1.6;
    }
  }

  async loadCustomPolicy(
    label: string,
    buffer: ArrayBuffer,
    target: PolicyTarget = 'primary'
  ): Promise<CustomPolicyInfo> {
    if (!this.initialized) {
      throw new Error('PushBotEngine.init() must be called before loadCustomPolicy().');
    }

    const info = await this.policyRunner.loadCustomPolicy(label, buffer, target);

    if (target === 'primary') {
      this.primary.lstmState = createZeroLstmState();
      this.primary.latencyBuffer.reset();
    } else {
      this.ghost.lstmState = createZeroLstmState();
      this.ghost.latencyBuffer.reset();
    }

    this.lastSnapshot = this.buildSnapshot();
    return info;
  }

  resetToDefaultPolicy(target: PolicyTarget | 'both' = 'both'): void {
    if (!this.initialized) return;
    this.policyRunner.resetCustomPolicy(target);
    if (target === 'primary' || target === 'both') {
      this.primary.lstmState = createZeroLstmState();
      this.primary.latencyBuffer.reset();
    }
    if (target === 'ghost' || target === 'both') {
      this.ghost.lstmState = createZeroLstmState();
      this.ghost.latencyBuffer.reset();
      if (this.params.counterfactualPreset === 'off') {
        this.ghostActive = false;
      }
    }
    this.lastSnapshot = this.buildSnapshot();
  }

  private spawnCubeInWorld(
    world: WorldState,
    slot: number,
    spawnMj: Vec3,
    velMj: Vec3
  ): void {
    const qAdr = this.projectileQposAdrs[slot];
    const dAdr = this.projectileDofAdrs[slot];
    if (qAdr === undefined || dAdr === undefined) return;

    world.data.qpos[qAdr + 0] = spawnMj[0];
    world.data.qpos[qAdr + 1] = spawnMj[1];
    world.data.qpos[qAdr + 2] = spawnMj[2];
    world.data.qpos[qAdr + 3] = 1;
    world.data.qpos[qAdr + 4] = 0;
    world.data.qpos[qAdr + 5] = 0;
    world.data.qpos[qAdr + 6] = 0;

    world.data.qvel[dAdr + 0] = velMj[0];
    world.data.qvel[dAdr + 1] = velMj[1];
    world.data.qvel[dAdr + 2] = velMj[2];
    world.data.qvel[dAdr + 3] = 2.0;
    world.data.qvel[dAdr + 4] = -1.5;
    world.data.qvel[dAdr + 5] = 1.2;

    world.projectileActive[slot] = true;
    this.mj.mj_forward(this.model, world.data);
  }

  throwCube(
    target: 'torso' | 'knees' = 'torso',
    speedMs: number = 6.8,
    spawnDist: number = 2.1,
    slotOverride?: number
  ): void {
    if (!this.initialized || this.projectileQposAdrs.length === 0) return;

    if (this.isGhostEnabled()) {
      this.snapshotPrimaryToGhost();
      this.ghostActive = true;
    }

    const slot =
      slotOverride !== undefined
        ? ((slotOverride % NUM_PROJECTILES) + NUM_PROJECTILES) % NUM_PROJECTILES
        : this.primary.nextProjectileSlot;
    this.primary.nextProjectileSlot = (slot + 1) % NUM_PROJECTILES;

    const pelvisMj: Vec3 = [
      this.primary.data.xpos[this.pelvisBodyId * 3],
      this.primary.data.xpos[this.pelvisBodyId * 3 + 1],
      this.primary.data.xpos[this.pelvisBodyId * 3 + 2],
    ];

    const azimuth = ((slot * 1.45 + 0.45) % (Math.PI * 2));
    const targetZ = target === 'knees' ? 0.36 : Math.max(0.72, pelvisMj[2] + 0.08);
    const spawnMj: Vec3 = [
      pelvisMj[0] + Math.cos(azimuth) * spawnDist,
      pelvisMj[1] + Math.sin(azimuth) * spawnDist,
      targetZ + 0.28,
    ];

    const dx = pelvisMj[0] - spawnMj[0];
    const dy = pelvisMj[1] - spawnMj[1];
    const dz = targetZ - spawnMj[2];
    const dist = Math.max(0.1, Math.hypot(dx, dy, dz));
    const flightTime = dist / Math.max(2.5, speedMs);
    const velMj: Vec3 = [
      dx / flightTime,
      dy / flightTime,
      dz / flightTime + 0.5 * 9.81 * flightTime,
    ];

    this.spawnCubeInWorld(this.primary, slot, spawnMj, velMj);
    if (this.ghostActive) {
      this.ghost.nextProjectileSlot = this.primary.nextProjectileSlot;
      this.spawnCubeInWorld(this.ghost, slot, spawnMj, velMj);
    }

    const approxImpulse = 2.5 * speedMs;
    if (!this.primary.hasFallen && approxImpulse > this.pendingImpulseCheckNs) {
      this.pendingImpulseCheckNs = approxImpulse;
      this.pendingImpulseTimerSec = 1.8;
    }
  }

  /**
   * Builds the exact 47-dim proprioceptive observation vector matching unitree_rl_gym g1.yaml.
   * Zero privileged velocity information is used.
   */
  private buildObservation(world: WorldState, sensorNoiseStd: number): Float32Array {
    const obs = new Float32Array(POLICY_OBS_DIM);
    const data = world.data;
    const noise = () => (sensorNoiseStd > 0 ? world.rng.nextGaussian() * sensorNoiseStd : 0);

    // 0..2: Base angular velocity (pelvis local frame) * 0.25
    obs[0] = (data.qvel[3] + noise()) * ANG_VEL_SCALE;
    obs[1] = (data.qvel[4] + noise()) * ANG_VEL_SCALE;
    obs[2] = (data.qvel[5] + noise()) * ANG_VEL_SCALE;

    // 3..5: Projected gravity vector in pelvis local frame
    const grav = getGravityOrientationMj(
      data.qpos[3],
      data.qpos[4],
      data.qpos[5],
      data.qpos[6]
    );
    obs[3] = grav[0] + noise() * 0.25;
    obs[4] = grav[1] + noise() * 0.25;
    obs[5] = grav[2] + noise() * 0.25;

    // 6..8: Velocity commands [vx, vy, vyaw] * cmd_scale
    obs[6] = this.params.velocityCommand.vx * CMD_SCALE[0];
    obs[7] = this.params.velocityCommand.vy * CMD_SCALE[1];
    obs[8] = this.params.velocityCommand.vyaw * CMD_SCALE[2];

    // 9..20: Joint position offsets (qj - default_angles) * 1.0
    for (let i = 0; i < POLICY_ACT_DIM; i++) {
      const q = data.qpos[this.jointQposAdrs[i]] + noise() * 0.1;
      obs[9 + i] = (q - DEFAULT_ANGLES[i]) * DOF_POS_SCALE;
    }

    // 21..32: Joint velocities * 0.05
    for (let i = 0; i < POLICY_ACT_DIM; i++) {
      const dq = data.qvel[this.jointDofAdrs[i]] + noise() * 0.5;
      obs[21 + i] = dq * DOF_VEL_SCALE;
    }

    // 33..44: Previous raw policy action
    for (let i = 0; i < POLICY_ACT_DIM; i++) {
      obs[33 + i] = world.lastAction[i];
    }

    // 45..46: Gait phase clock [sin, cos] (period = 0.8 s)
    const elapsedSec = world.substepCounter * PHYSICS_DT;
    const phase = (elapsedSec % GAIT_PERIOD_SEC) / GAIT_PERIOD_SEC;
    obs[45] = Math.sin(2 * Math.PI * phase);
    obs[46] = Math.cos(2 * Math.PI * phase);

    return obs;
  }

  private async stepWorldSubstep(
    world: WorldState,
    conditions: SweepConditions,
    recordInferenceMs: boolean,
    policyTarget: PolicyTarget = 'primary'
  ): Promise<void> {
    if (world.hasFallen) {
      // Disengage RL locomotion policy once fallen and apply gentle passive joint damping
      // so the fallen robot settles calmly on the studio floor with zero flailing or torque spikes.
      for (let i = 0; i < POLICY_ACT_DIM; i++) {
        const dq = world.data.qvel[this.jointDofAdrs[i]];
        const passiveTau = Number.isFinite(dq)
          ? Math.max(
              -PASSIVE_FALL_TORQUE_CLAMP_NM,
              Math.min(PASSIVE_FALL_TORQUE_CLAMP_NM, -PASSIVE_FALL_KD * dq)
            )
          : 0;
        world.data.ctrl[i] = passiveTau;
      }
    } else {
      // 50 Hz RL policy inference (every 10 physics substeps)
      if (world.substepCounter % POLICY_DECIMATION === 0) {
        const obs = this.buildObservation(world, conditions.sensorNoiseStd);
        const res = await this.policyRunner.inferForTarget(
          policyTarget,
          this.params.policyId,
          obs,
          world.lstmState
        );
        world.lastAction.set(res.action);
        world.lstmState = res.nextState;
        if (recordInferenceMs) {
          this.lastInferenceMs = res.inferenceMs;
        }
      }

      // Push raw action into 500 Hz latency ring buffer (2 ms resolution)
      const delaySteps = Math.round(conditions.controlLatencyMs / (PHYSICS_DT * 1000));
      const delayedAction = world.latencyBuffer.pushAndRead(world.lastAction, delaySteps);

      for (let i = 0; i < POLICY_ACT_DIM; i++) {
        world.targetDofPos[i] = delayedAction[i] * ACTION_SCALE + DEFAULT_ANGLES[i];
      }

      // Compute PD torques and apply actuator strength scaling
      const strength = conditions.actuatorStrength;
      for (let i = 0; i < POLICY_ACT_DIM; i++) {
        const q = world.data.qpos[this.jointQposAdrs[i]];
        const dq = world.data.qvel[this.jointDofAdrs[i]];
        const rawTau = ((world.targetDofPos[i] - q) * PD_KP[i] - dq * PD_KD[i]) * strength;
        const lim = ACTUATOR_JOINTS[i].limitNm * strength;
        const clampedTau = Number.isFinite(rawTau) ? Math.max(-lim, Math.min(lim, rawTau)) : 0;
        world.data.ctrl[i] = clampedTau;
      }
    }

    // Apply external shove force + clamped r x F torque to target body
    const xfrc = world.data.xfrc_applied;
    const targetBase = world.activeShoveBodyId * 6;
    if (world.activeShove) {
      xfrc[targetBase + 0] = world.activeShoveForceMj[0];
      xfrc[targetBase + 1] = world.activeShoveForceMj[1];
      xfrc[targetBase + 2] = world.activeShoveForceMj[2];
      xfrc[targetBase + 3] = world.activeShoveTorqueMj[0];
      xfrc[targetBase + 4] = world.activeShoveTorqueMj[1];
      xfrc[targetBase + 5] = world.activeShoveTorqueMj[2];
      world.activeShove.remainingSec -= PHYSICS_DT;
      const bodyComMjX = world.data.xipos[world.activeShoveBodyId * 3];
      const bodyComMjY = world.data.xipos[world.activeShoveBodyId * 3 + 1];
      const bodyComMjZ = world.data.xipos[world.activeShoveBodyId * 3 + 2];
      world.activeShove.origin = mjPosToThree(
        bodyComMjX + world.activeShoveHitOffsetMj[0],
        bodyComMjY + world.activeShoveHitOffsetMj[1],
        bodyComMjZ + world.activeShoveHitOffsetMj[2]
      );
      if (world.activeShove.remainingSec <= 0) {
        world.activeShove = null;
        world.activeShoveForceMj = [0, 0, 0];
        world.activeShoveTorqueMj = [0, 0, 0];
        world.activeShoveHitOffsetMj = [0, 0, 0];
        for (let k = 0; k < 6; k++) xfrc[targetBase + k] = 0;
      }
    } else if (targetBase >= 0 && targetBase + 5 < xfrc.length) {
      for (let k = 0; k < 6; k++) xfrc[targetBase + k] = 0;
    }

    // Apply this world's floor friction synchronously right before stepping
    this.model.geom_friction[this.floorGeomId * 3] = conditions.floorFriction;
    this.mj.mj_step(this.model, world.data);
    world.substepCounter += 1;

    // Finite-difference CoM velocity (guarded against non-finite spikes)
    const comMj = this.computeRobotComMj(world.data);
    const vx = (comMj[0] - world.prevComMj[0]) / PHYSICS_DT;
    const vy = (comMj[1] - world.prevComMj[1]) / PHYSICS_DT;
    const vz = (comMj[2] - world.prevComMj[2]) / PHYSICS_DT;
    world.comVelMj = [
      Number.isFinite(vx) ? Math.max(-15, Math.min(15, vx)) : 0,
      Number.isFinite(vy) ? Math.max(-15, Math.min(15, vy)) : 0,
      Number.isFinite(vz) ? Math.max(-15, Math.min(15, vz)) : 0,
    ];
    world.prevComMj = comMj;

    // Upright tilt & fall detection
    const pelvisZ = world.data.xpos[this.pelvisBodyId * 3 + 2];
    const qx = world.data.xquat[this.pelvisBodyId * 4 + 1];
    const qy = world.data.xquat[this.pelvisBodyId * 4 + 2];
    const upZ = 1 - 2 * (qx * qx + qy * qy);
    const rawTiltDeg = (Math.acos(Math.max(-1, Math.min(1, upZ))) * 180) / Math.PI;
    const tiltDeg = Number.isFinite(rawTiltDeg) ? rawTiltDeg : 90;
    world.torsoTiltDeg = tiltDeg;

    if (
      !world.hasFallen &&
      (!Number.isFinite(pelvisZ) ||
        pelvisZ < FALL_HEIGHT_THRESHOLD ||
        tiltDeg > FALL_TILT_DEG_THRESHOLD)
    ) {
      world.hasFallen = true;
      world.fallTimeSec = world.data.time;
      world.fallTiltDeg = tiltDeg;
    }
  }

  async stepFrame(dtSec: number): Promise<SimSnapshot> {
    if (!this.initialized) {
      throw new Error('PushBotEngine.init() must be called before stepFrame().');
    }

    const clampedDt = Math.max(0.001, Math.min(0.05, dtSec));
    const instFps = 1 / clampedDt;
    this.smoothedFps = this.smoothedFps * 0.9 + instFps * 0.1;

    if (this.params.paused) {
      this.lastSnapshot = this.buildSnapshot();
      return this.lastSnapshot;
    }

    this.accumulatorSec += clampedDt;
    const maxSubsteps = 12; // Up to 24 ms of physics per rendered frame
    let steps = 0;

    const primaryConditions: SweepConditions = {
      controlLatencyMs: this.params.controlLatencyMs,
      floorFriction: this.params.floorFriction,
      actuatorStrength: this.params.actuatorStrength,
      sensorNoiseStd: this.params.sensorNoiseStd,
    };

    const ghostPreset = COUNTERFACTUAL_PRESETS[this.params.counterfactualPreset];
    const ghostConditions: SweepConditions = {
      controlLatencyMs: ghostPreset.controlLatencyMs,
      floorFriction: ghostPreset.floorFriction,
      actuatorStrength: ghostPreset.actuatorStrength,
      sensorNoiseStd: ghostPreset.sensorNoiseStd,
    };

    while (this.accumulatorSec >= PHYSICS_DT && steps < maxSubsteps) {
      await this.stepWorldSubstep(this.primary, primaryConditions, true, 'primary');

      if (this.ghostActive && this.isGhostEnabled()) {
        await this.stepWorldSubstep(this.ghost, ghostConditions, false, 'ghost');
      }

      if (this.pendingImpulseTimerSec > 0) {
        if (this.primary.hasFallen) {
          this.pendingImpulseCheckNs = 0;
          this.pendingImpulseTimerSec = 0;
        } else {
          this.pendingImpulseTimerSec -= PHYSICS_DT;
          if (this.pendingImpulseTimerSec <= 0) {
            this.maxImpulseSurvivedNs = Math.max(
              this.maxImpulseSurvivedNs,
              this.pendingImpulseCheckNs
            );
            this.pendingImpulseCheckNs = 0;
          }
        }
      }

      this.accumulatorSec -= PHYSICS_DT;
      steps += 1;
    }

    const clamped = steps >= maxSubsteps && this.accumulatorSec >= PHYSICS_DT;
    this.accumulatorSec = Math.min(this.accumulatorSec, PHYSICS_DT * maxSubsteps);
    const instRtf = clamped ? Math.min(1.0, (steps * PHYSICS_DT) / clampedDt) : 1.0;
    this.smoothedRealTimeFactor = this.smoothedRealTimeFactor * 0.85 + instRtf * 0.15;

    // Extract per-frame GRFs and joint torques once per visual frame
    this.extractContactsAndTorques(this.primary);
    if (this.ghostActive) {
      this.extractContactsAndTorques(this.ghost);
    }

    const snapshot = this.buildSnapshot();

    // Update CoM and Capture Point trails
    const comThree = mjPosToThree(
      this.primary.prevComMj[0],
      this.primary.prevComMj[1],
      this.primary.prevComMj[2]
    );
    this.comTrail.push(comThree);
    if (this.comTrail.length > TRAIL_MAX_POINTS) this.comTrail.shift();

    this.captureTrail.push([
      snapshot.capturePoint.capturePointXZ[0],
      0.015,
      snapshot.capturePoint.capturePointXZ[1],
    ]);
    if (this.captureTrail.length > TRAIL_MAX_POINTS) this.captureTrail.shift();

    snapshot.comTrail = this.comTrail.slice();
    snapshot.captureTrail = this.captureTrail.slice();

    this.lastSnapshot = snapshot;
    return snapshot;
  }

  getSnapshot(): SimSnapshot {
    if (!this.lastSnapshot) {
      return this.buildSnapshot();
    }
    return this.lastSnapshot;
  }

  private extractContactsAndTorques(world: WorldState): void {
    // 1. Per-joint torques
    const strength =
      world === this.ghost
        ? COUNTERFACTUAL_PRESETS[this.params.counterfactualPreset].actuatorStrength
        : this.params.actuatorStrength;
    for (let i = 0; i < POLICY_ACT_DIM; i++) {
      const tau = world.data.ctrl[i] ?? 0;
      const limitNm = ACTUATOR_JOINTS[i].limitNm * Math.max(0.1, strength);
      world.jointTorques[i] = {
        jointName: ACTUATOR_JOINTS[i].joint,
        bodyName: ACTUATOR_JOINTS[i].body,
        torqueNm: tau,
        limitNm,
        utilization: Math.min(1, Math.abs(tau) / limitNm),
      };
    }

    // 2. Real 3D Ground-Reaction Forces on left and right feet from MuJoCo contacts
    const leftOrigin = this.getBodyPosThree(world.data, this.leftFootBodyId);
    const rightOrigin = this.getBodyPosThree(world.data, this.rightFootBodyId);
    leftOrigin[1] = 0.01;
    rightOrigin[1] = 0.01;

    let lFx = 0,
      lFy = 0,
      lFz = 0,
      lContact = false;
    let rFx = 0,
      rFy = 0,
      rFz = 0,
      rContact = false;

    const ncon = world.data.ncon ?? 0;
    const contacts = world.data.contact;
    try {
      for (let i = 0; i < ncon; i++) {
        const contact = contacts.get(i);
        try {
          const g1 = contact.geom1;
          const g2 = contact.geom2;
          if (g1 !== this.floorGeomId && g2 !== this.floorGeomId) continue;

          const otherGeom = g1 === this.floorGeomId ? g2 : g1;
          const otherBody = this.model.geom_bodyid[otherGeom];
          const isLeft = otherBody === this.leftFootBodyId;
          const isRight = otherBody === this.rightFootBodyId;
          if (!isLeft && !isRight) continue;

          const sign = g1 === this.floorGeomId ? 1 : -1;
          let fxMj = 0;
          let fyMj = 0;
          let fzMj = 0;

          const efcAdr: number = contact.efc_address ?? -1;
          const efcForce: Float64Array | undefined = world.data.efc_force;
          const dim: number = contact.dim ?? 3;
          const mu1: number = contact.friction?.[0] ?? this.params.floorFriction;
          const mu2: number = contact.friction?.[1] ?? mu1;

          if (efcForce && efcAdr >= 0) {
            let fn = 0;
            let ft1 = 0;
            let ft2 = 0;
            if (this.model.opt?.cone === 1 || dim === 1) {
              // Elliptic cone or frictionless contact
              fn = (efcForce[efcAdr] ?? 0) * sign;
              ft1 = dim >= 2 ? (efcForce[efcAdr + 1] ?? 0) * sign : 0;
              ft2 = dim >= 3 ? (efcForce[efcAdr + 2] ?? 0) * sign : 0;
            } else {
              // Default MuJoCo pyramidal friction cone (exact mj_contactForce equivalence)
              const f0 = efcForce[efcAdr] ?? 0;
              const f1 = efcForce[efcAdr + 1] ?? 0;
              const f2 = dim >= 3 ? (efcForce[efcAdr + 2] ?? 0) : 0;
              const f3 = dim >= 3 ? (efcForce[efcAdr + 3] ?? 0) : 0;
              fn = (f0 + f1 + f2 + f3) * sign;
              ft1 = mu1 * (f0 - f1) * sign;
              ft2 = mu2 * (f2 - f3) * sign;
            }
            const frame = contact.frame;
            if (frame && frame.length >= 9) {
              fxMj = fn * frame[0] + ft1 * frame[3] + ft2 * frame[6];
              fyMj = fn * frame[1] + ft1 * frame[4] + ft2 * frame[7];
              fzMj = fn * frame[2] + ft1 * frame[5] + ft2 * frame[8];
            } else {
              fzMj = Math.abs(fn);
            }
          }

          if (isLeft) {
            lContact = true;
            lFx += fxMj;
            lFy += fyMj;
            lFz += fzMj;
          } else {
            rContact = true;
            rFx += fxMj;
            rFy += fyMj;
            rFz += fzMj;
          }
        } finally {
          if (typeof contact?.delete === 'function') {
            contact.delete();
          }
        }
      }
    } finally {
      if (typeof contacts?.delete === 'function') {
        contacts.delete();
      }
    }

    const lForceThree = mjPosToThree(lFx, lFy, lFz);
    const rForceThree = mjPosToThree(rFx, rFy, rFz);

    world.grfLeft = {
      origin: leftOrigin,
      forceN: lForceThree,
      magnitudeN: Math.hypot(lForceThree[0], lForceThree[1], lForceThree[2]),
      inContact: lContact,
    };
    world.grfRight = {
      origin: rightOrigin,
      forceN: rForceThree,
      magnitudeN: Math.hypot(rForceThree[0], rForceThree[1], rForceThree[2]),
      inContact: rContact,
    };
  }

  private computeRobotComMj(data: MjDataHandle): Vec3 {
    let totalMass = 0;
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const bId of this.robotBodyIds) {
      const m = this.model.body_mass[bId];
      totalMass += m;
      cx += m * data.xipos[bId * 3];
      cy += m * data.xipos[bId * 3 + 1];
      cz += m * data.xipos[bId * 3 + 2];
    }
    if (totalMass <= 0) return [0, 0, INITIAL_PELVIS_Z];
    return [cx / totalMass, cy / totalMass, cz / totalMass];
  }

  private getBodyPosThree(data: MjDataHandle, bodyId: number): Vec3 {
    return mjPosToThree(
      data.xpos[bodyId * 3],
      data.xpos[bodyId * 3 + 1],
      data.xpos[bodyId * 3 + 2]
    );
  }

  private getFootCornersXZ(data: MjDataHandle, footBodyId: number): Vec2[] {
    if (footBodyId < 0) return [];
    const bx = data.xpos[footBodyId * 3];
    const by = data.xpos[footBodyId * 3 + 1];
    const bz = data.xpos[footBodyId * 3 + 2];
    const qw = data.xquat[footBodyId * 4];
    const qx = data.xquat[footBodyId * 4 + 1];
    const qy = data.xquat[footBodyId * 4 + 2];
    const qz = data.xquat[footBodyId * 4 + 3];

    return FOOT_LOCAL_CORNERS_MJ.map(([lx, ly, lz]) => {
      const [rx, ry, rz] = rotateVecByMjQuat(qw, qx, qy, qz, lx, ly, lz);
      const [tx, , tz] = mjPosToThree(bx + rx, by + ry, bz + rz);
      return [tx, tz] as Vec2;
    });
  }

  private buildWorldBodies(world: WorldState, includeProjectiles: boolean): BodyTransform[] {
    const bodies: BodyTransform[] = [];
    for (let b = 1; b < this.model.nbody; b++) {
      const name = this.bodyNames[b];
      const isProjectile = name.startsWith('projectile_');
      if (isProjectile && !includeProjectiles) continue;

      let active = true;
      if (isProjectile) {
        const slot = this.projectileBodyIds.indexOf(b);
        active = slot >= 0 ? world.projectileActive[slot] : false;
      }

      bodies.push({
        id: b,
        name,
        position: mjPosToThree(
          world.data.xpos[b * 3],
          world.data.xpos[b * 3 + 1],
          world.data.xpos[b * 3 + 2]
        ),
        quaternion: mjQuatToThree(
          world.data.xquat[b * 4],
          world.data.xquat[b * 4 + 1],
          world.data.xquat[b * 4 + 2],
          world.data.xquat[b * 4 + 3]
        ),
        isProjectile,
        active,
      });
    }
    return bodies;
  }

  private buildWorldCapturePoint(world: WorldState): CapturePointState {
    const comThree = mjPosToThree(world.prevComMj[0], world.prevComMj[1], world.prevComMj[2]);
    const velThree = mjPosToThree(world.comVelMj[0], world.comVelMj[1], world.comVelMj[2]);

    return evaluateCapturePointState({
      comXZ: [comThree[0], comThree[2]],
      comVelXZ: [velThree[0], velThree[2]],
      comHeight: comThree[1],
      leftFootCornersXZ: this.getFootCornersXZ(world.data, this.leftFootBodyId),
      rightFootCornersXZ: this.getFootCornersXZ(world.data, this.rightFootBodyId),
      leftFootContact: world.grfLeft.inContact,
      rightFootContact: world.grfRight.inContact,
    });
  }

  private buildSnapshot(): SimSnapshot {
    const bodies = this.buildWorldBodies(this.primary, true);
    const capturePoint = this.buildWorldCapturePoint(this.primary);
    const torsoPosition = this.getBodyPosThree(this.primary.data, this.pelvisBodyId);

    let peakJointTorque: JointTorqueTelemetry | null = null;
    for (const jt of this.primary.jointTorques) {
      if (!peakJointTorque || jt.utilization > peakJointTorque.utilization) {
        peakJointTorque = jt;
      }
    }

    const primaryPolicyInfo = this.policyRunner.getPolicyDisplayInfo('primary', this.params.policyId);
    const ghostPolicyInfo = this.policyRunner.getPolicyDisplayInfo('ghost', this.params.policyId);

    let ghost: GhostSnapshot | null = null;
    if (this.isGhostEnabled()) {
      const preset = COUNTERFACTUAL_PRESETS[this.params.counterfactualPreset];
      const ghostLabel =
        ghostPolicyInfo.isCustom && this.params.counterfactualPreset === 'off'
          ? `Custom Policy (${ghostPolicyInfo.label})`
          : ghostPolicyInfo.isCustom
            ? `${ghostPolicyInfo.label} (${preset.shortLabel})`
            : preset.label;
      ghost = {
        active: this.ghostActive,
        preset: preset.id,
        label: ghostLabel,
        hasFallen: this.ghost.hasFallen,
        fallTimeSec: this.ghost.fallTimeSec,
        fallTiltDeg: this.ghost.fallTiltDeg,
        torsoTiltDeg: this.ghost.torsoTiltDeg,
        policyLabel: ghostPolicyInfo.label,
        isCustomPolicy: ghostPolicyInfo.isCustom,
        torsoPosition: this.getBodyPosThree(this.ghost.data, this.pelvisBodyId),
        bodies: this.ghostActive ? this.buildWorldBodies(this.ghost, false) : [],
        capturePoint: this.buildWorldCapturePoint(this.ghost),
      };
    }

    return {
      simTime: this.primary.data.time,
      fps: this.smoothedFps,
      physicsHz: PHYSICS_HZ,
      realTimeFactor: this.smoothedRealTimeFactor,
      policyHz: POLICY_HZ,
      inferenceMs: this.lastInferenceMs,
      backend: this.policyRunner.getBackend(),
      policyId: this.params.policyId,
      primaryPolicyLabel: primaryPolicyInfo.label,
      isCustomPrimaryPolicy: primaryPolicyInfo.isCustom,
      hasFallen: this.primary.hasFallen,
      fallTimeSec: this.primary.fallTimeSec,
      fallTiltDeg: this.primary.fallTiltDeg,
      torsoTiltDeg: this.primary.torsoTiltDeg,
      maxImpulseSurvivedNs: this.maxImpulseSurvivedNs,
      torsoPosition,
      bodies,
      capturePoint,
      grfLeft: { ...this.primary.grfLeft },
      grfRight: { ...this.primary.grfRight },
      jointTorques: this.primary.jointTorques.map((j) => ({ ...j })),
      peakJointTorque: peakJointTorque ? { ...peakJointTorque } : null,
      comTrail: this.comTrail.slice(),
      captureTrail: this.captureTrail.slice(),
      activeShove: this.primary.activeShove ? { ...this.primary.activeShove } : null,
      ghost,
      params: {
        ...this.params,
        velocityCommand: { ...this.params.velocityCommand },
      },
    };
  }

  /**
   * Deterministic Push Survival Map Sweep:
   * Compares the Unitree G1 RL policy under:
   *  1) Nominal Deployment (0 ms delay, mu = 1.0, 1.0x torque, 0 noise)
   *  2) Perturbed Deployment (current slider settings, or if all nominal,
   *     the combined_gap preset: 36 ms delay, mu 0.45, 0.80x torque, 0.03 noise).
   * Each (angle, impulse) cell tests 4 evenly spaced push phases across one 0.8 s
   * gait cycle (+0.0, +0.2, +0.4, +0.6 s) over a 3.0 s recovery window and requires
   * all 4 phases to survive; each direction stops at the first failure.
   */
  async runBasinSweep(
    onProgress?: (progress: BasinSweepProgress) => void,
    options?: { numAngles?: number; impulsesNs?: number[] }
  ): Promise<BasinSweepResult> {
    if (!this.initialized) {
      throw new Error('PushBotEngine.init() must be called before runBasinSweep().');
    }

    const wasPaused = this.params.paused;
    this.params.paused = true;

    const nominalSpec: SweepConditionSpec = {
      id: 'nominal_deployment',
      label: 'Nominal Deployment (0 ms, mu 1.0)',
      shortLabel: 'Nominal',
      conditions: {
        controlLatencyMs: 0,
        floorFriction: 1.0,
        actuatorStrength: 1.0,
        sensorNoiseStd: 0.0,
      },
    };

    const userPerturbed =
      this.params.controlLatencyMs > 0 ||
      Math.abs(this.params.floorFriction - 1.0) > 0.02 ||
      Math.abs(this.params.actuatorStrength - 1.0) > 0.02 ||
      this.params.sensorNoiseStd > 0.001;

    const gapPreset = COUNTERFACTUAL_PRESETS.combined_gap;
    const perturbedSpec: SweepConditionSpec = userPerturbed
      ? {
          id: 'perturbed_deployment',
          label: `Current Conditions (${this.params.controlLatencyMs} ms, mu ${this.params.floorFriction.toFixed(2)})`,
          shortLabel: 'Current',
          conditions: {
            controlLatencyMs: this.params.controlLatencyMs,
            floorFriction: this.params.floorFriction,
            actuatorStrength: this.params.actuatorStrength,
            sensorNoiseStd: this.params.sensorNoiseStd,
          },
        }
      : {
          id: 'perturbed_deployment',
          label: gapPreset.label,
          shortLabel: gapPreset.shortLabel,
          conditions: {
            controlLatencyMs: gapPreset.controlLatencyMs,
            floorFriction: gapPreset.floorFriction,
            actuatorStrength: gapPreset.actuatorStrength,
            sensorNoiseStd: gapPreset.sensorNoiseStd,
          },
        };

    // Dedicated scratch world so the user's live primary robot is cleanly restored
    const trialWorld = this.createWorldState(999);
    const savedCmd = { ...this.params.velocityCommand };
    this.params.velocityCommand = { vx: 0, vy: 0, vyaw: 0 };

    // 4 evenly spaced push phases across one 0.8 s gait cycle (+0.0, +0.2, +0.4, +0.6 s)
    // starting after a 0.30 s base settle (150, 250, 350, 450 steps at 500 Hz).
    const phaseSettleSteps = [150, 250, 350, 450];
    const evalWindowSec = 3.0;
    const evalSteps = Math.round(evalWindowSec / PHYSICS_DT);

    interface SettledPhaseSnapshot {
      qpos: Float64Array;
      qvel: Float64Array;
      qaccWarmstart: Float64Array | null;
      ctrl: Float64Array;
      time: number;
      lstmState: LstmState;
      latencyBuffer: ActionLatencyBuffer;
      lastAction: Float32Array;
      targetDofPos: Float32Array;
      substepCounter: number;
      prevComMj: Vec3;
      comVelMj: Vec3;
      rng: SeededNormalRng;
      hasFallen: boolean;
    }

    const capturePhaseSnapshot = (w: WorldState): SettledPhaseSnapshot => {
      const buf = new ActionLatencyBuffer(POLICY_ACT_DIM, 36);
      w.latencyBuffer.copyInto(buf);
      return {
        qpos: new Float64Array(w.data.qpos),
        qvel: new Float64Array(w.data.qvel),
        qaccWarmstart: w.data.qacc_warmstart ? new Float64Array(w.data.qacc_warmstart) : null,
        ctrl: new Float64Array(w.data.ctrl),
        time: w.data.time,
        lstmState: cloneLstmState(w.lstmState),
        latencyBuffer: buf,
        lastAction: new Float32Array(w.lastAction),
        targetDofPos: new Float32Array(w.targetDofPos),
        substepCounter: w.substepCounter,
        prevComMj: [...w.prevComMj],
        comVelMj: [...w.comVelMj],
        rng: w.rng.clone(),
        hasFallen: w.hasFallen,
      };
    };

    const restorePhaseSnapshot = (w: WorldState, snap: SettledPhaseSnapshot): void => {
      w.data.qpos.set(snap.qpos);
      w.data.qvel.set(snap.qvel);
      if (snap.qaccWarmstart && w.data.qacc_warmstart) {
        w.data.qacc_warmstart.set(snap.qaccWarmstart);
      }
      w.data.ctrl.set(snap.ctrl);
      w.data.xfrc_applied.fill(0);
      w.data.time = snap.time;
      this.mj.mj_forward(this.model, w.data);

      w.lstmState = cloneLstmState(snap.lstmState);
      snap.latencyBuffer.copyInto(w.latencyBuffer);
      w.lastAction.set(snap.lastAction);
      w.targetDofPos.set(snap.targetDofPos);
      w.substepCounter = snap.substepCounter;
      w.prevComMj = [...snap.prevComMj];
      w.comVelMj = [...snap.comVelMj];
      w.rng = snap.rng.clone();
      w.activeShove = null;
      w.activeShoveBodyId = this.pelvisBodyId;
      w.activeShoveForceMj = [0, 0, 0];
      w.activeShoveTorqueMj = [0, 0, 0];
      w.activeShoveHitOffsetMj = [0, 0, 0];
      w.hasFallen = snap.hasFallen;
      w.fallTimeSec = null;
      w.fallTiltDeg = null;
      w.torsoTiltDeg = 0;
    };

    const settledCache = new Map<string, SettledPhaseSnapshot[]>();
    const getSettledPhases = async (
      conditionId: string,
      conditions: SweepConditions
    ): Promise<SettledPhaseSnapshot[]> => {
      const cached = settledCache.get(conditionId);
      if (cached) return cached;

      const phases: SettledPhaseSnapshot[] = [];
      this.resetWorld(trialWorld, 999);
      let currentStep = 0;
      for (const targetStep of phaseSettleSteps) {
        while (currentStep < targetStep) {
          await this.stepWorldSubstep(trialWorld, conditions, false);
          currentStep += 1;
        }
        phases.push(capturePhaseSnapshot(trialWorld));
      }
      settledCache.set(conditionId, phases);
      return phases;
    };

    try {
      const result = await executeBasinSweep(
        async ({ conditionId, conditions, angleDeg, impulseNs }) => {
          const phases = await getSettledPhases(conditionId, conditions);
          const rad = (angleDeg * Math.PI) / 180;
          const dur = 0.1;
          const forceMag = impulseNs / dur;

          for (const phaseSnap of phases) {
            if (phaseSnap.hasFallen) {
              return false;
            }
            restorePhaseSnapshot(trialWorld, phaseSnap);

            // Apply 0.10 s horizontal push pulse along angleDeg
            this.applyShoveToWorld(
              trialWorld,
              [Math.cos(rad) * forceMag, 0, Math.sin(rad) * forceMag],
              dur
            );

            // Evaluate recovery over 3.0 s (1500 steps at 500 Hz)
            for (let s = 0; s < evalSteps; s++) {
              await this.stepWorldSubstep(trialWorld, conditions, false);
              if (trialWorld.hasFallen) {
                return false;
              }
            }
          }
          return true;
        },
        nominalSpec,
        perturbedSpec,
        {
          ...options,
          phasesPerCell: phaseSettleSteps.length,
          evalWindowSec,
        },
        onProgress
      );

      return result;
    } finally {
      trialWorld.data.delete();
      this.params.velocityCommand = savedCmd;
      this.params.paused = wasPaused;
      this.model.geom_friction[this.floorGeomId * 3] = this.params.floorFriction;
      this.reset();
    }
  }

  /**
   * Diagnostic probe matching runBasinSweep settle phases (steps 150, 250, 350, 450)
   * and 3.0 s recovery evaluation, returning per-phase survival and settle yaw/xy telemetry.
   */
  async probeDirectionalPhases(
    anglesDeg: number[],
    impulsesNs: number[],
    conditions: SweepConditions = {
      controlLatencyMs: 0,
      floorFriction: 1.0,
      actuatorStrength: 1.0,
      sensorNoiseStd: 0.0,
    }
  ): Promise<DirectionalPhaseProbeResult> {
    if (!this.initialized) {
      throw new Error('PushBotEngine.init() must be called before probeDirectionalPhases().');
    }

    const wasPaused = this.params.paused;
    this.params.paused = true;
    const trialWorld = this.createWorldState(999);
    const savedCmd = { ...this.params.velocityCommand };
    this.params.velocityCommand = { vx: 0, vy: 0, vyaw: 0 };

    const phaseSettleSteps = [150, 250, 350, 450];
    const evalSteps = Math.round(3.0 / PHYSICS_DT);

    interface ProbeSnap {
      qpos: Float64Array;
      qvel: Float64Array;
      qaccWarmstart: Float64Array | null;
      ctrl: Float64Array;
      time: number;
      lstmState: LstmState;
      latencyBuffer: ActionLatencyBuffer;
      lastAction: Float32Array;
      targetDofPos: Float32Array;
      substepCounter: number;
      prevComMj: Vec3;
      comVelMj: Vec3;
      rng: SeededNormalRng;
      hasFallen: boolean;
      yawRad: number;
    }

    const capture = (w: WorldState): ProbeSnap => {
      const buf = new ActionLatencyBuffer(POLICY_ACT_DIM, 36);
      w.latencyBuffer.copyInto(buf);
      const yawRad = getYawFromMjQuat(
        w.data.qpos[3],
        w.data.qpos[4],
        w.data.qpos[5],
        w.data.qpos[6]
      );
      return {
        qpos: new Float64Array(w.data.qpos),
        qvel: new Float64Array(w.data.qvel),
        qaccWarmstart: w.data.qacc_warmstart ? new Float64Array(w.data.qacc_warmstart) : null,
        ctrl: new Float64Array(w.data.ctrl),
        time: w.data.time,
        lstmState: cloneLstmState(w.lstmState),
        latencyBuffer: buf,
        lastAction: new Float32Array(w.lastAction),
        targetDofPos: new Float32Array(w.targetDofPos),
        substepCounter: w.substepCounter,
        prevComMj: [...w.prevComMj],
        comVelMj: [...w.comVelMj],
        rng: w.rng.clone(),
        hasFallen: w.hasFallen,
        yawRad,
      };
    };

    const restore = (w: WorldState, snap: ProbeSnap): void => {
      w.data.qpos.set(snap.qpos);
      w.data.qvel.set(snap.qvel);
      if (snap.qaccWarmstart && w.data.qacc_warmstart) {
        w.data.qacc_warmstart.set(snap.qaccWarmstart);
      }
      w.data.ctrl.set(snap.ctrl);
      w.data.xfrc_applied.fill(0);
      w.data.time = snap.time;
      this.mj.mj_forward(this.model, w.data);
      w.lstmState = cloneLstmState(snap.lstmState);
      snap.latencyBuffer.copyInto(w.latencyBuffer);
      w.lastAction.set(snap.lastAction);
      w.targetDofPos.set(snap.targetDofPos);
      w.substepCounter = snap.substepCounter;
      w.prevComMj = [...snap.prevComMj];
      w.comVelMj = [...snap.comVelMj];
      w.rng = snap.rng.clone();
      w.activeShove = null;
      w.activeShoveBodyId = this.pelvisBodyId;
      w.activeShoveForceMj = [0, 0, 0];
      w.activeShoveTorqueMj = [0, 0, 0];
      w.activeShoveHitOffsetMj = [0, 0, 0];
      w.hasFallen = snap.hasFallen;
      w.fallTimeSec = null;
      w.fallTiltDeg = null;
      w.torsoTiltDeg = 0;
    };

    try {
      const snaps: ProbeSnap[] = [];
      const settledPhases: SettledPhaseTelemetry[] = [];
      this.resetWorld(trialWorld, 999);
      let currentStep = 0;
      for (let i = 0; i < phaseSettleSteps.length; i++) {
        const targetStep = phaseSettleSteps[i];
        while (currentStep < targetStep) {
          await this.stepWorldSubstep(trialWorld, conditions, false);
          currentStep += 1;
        }
        const snap = capture(trialWorld);
        snaps.push(snap);
        settledPhases.push({
          step: targetStep,
          offsetSec: (targetStep - 150) * PHYSICS_DT,
          xM: snap.qpos[0],
          yM: snap.qpos[1],
          yawDeg: (snap.yawRad * 180) / Math.PI,
        });
      }

      const entries: DirectionalPhaseProbeEntry[] = [];
      const dur = 0.1;
      const pulseSteps = Math.round(dur / PHYSICS_DT);

      for (const angleDeg of anglesDeg) {
        const rad = (angleDeg * Math.PI) / 180;
        for (const impulseNs of impulsesNs) {
          const forceMag = impulseNs / dur;
          const survivedByPhase: boolean[] = [];
          let forceMjPhase0: Vec3 = [0, 0, 0];
          let pelvisDeltaYPhase0M = 0;

          for (let pIdx = 0; pIdx < snaps.length; pIdx++) {
            const snap = snaps[pIdx];
            if (snap.hasFallen) {
              survivedByPhase.push(false);
              continue;
            }
            restore(trialWorld, snap);
            const yBefore = trialWorld.data.xpos[this.pelvisBodyId * 3 + 1];
            this.applyShoveToWorld(
              trialWorld,
              [Math.cos(rad) * forceMag, 0, Math.sin(rad) * forceMag],
              dur
            );
            if (pIdx === 0) {
              forceMjPhase0 = [...trialWorld.activeShoveForceMj];
            }

            let survived = true;
            for (let s = 0; s < evalSteps; s++) {
              await this.stepWorldSubstep(trialWorld, conditions, false);
              if (pIdx === 0 && s === pulseSteps - 1) {
                pelvisDeltaYPhase0M =
                  trialWorld.data.xpos[this.pelvisBodyId * 3 + 1] - yBefore;
              }
              if (trialWorld.hasFallen) {
                survived = false;
                break;
              }
            }
            survivedByPhase.push(survived);
          }

          entries.push({
            angleDeg,
            impulseNs,
            forceMjPhase0,
            pelvisDeltaYPhase0M,
            survivedByPhase,
            allSurvived: survivedByPhase.every(Boolean),
          });
        }
      }

      return { settledPhases, entries };
    } finally {
      trialWorld.data.delete();
      this.params.velocityCommand = savedCmd;
      this.params.paused = wasPaused;
      this.model.geom_friction[this.floorGeomId * 3] = this.params.floorFriction;
      this.reset();
    }
  }

  dispose(): void {
    if (this.primary?.data) {
      this.primary.data.delete();
    }
    if (this.ghost?.data) {
      this.ghost.data.delete();
    }
    if (this.model) {
      this.model.delete();
      this.model = null;
    }
    this.policyRunner.dispose();
    this.initialized = false;
  }
}

export function createPushBotEngine(options?: PushBotEngineOptions): PushBotEngine {
  return new PushBotEngine(options);
}

