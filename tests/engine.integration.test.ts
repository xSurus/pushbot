import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { G1_MESH_FILES, PushBotEngine } from '../src/sim/mujocoEngine';

const ASSETS_DIR = path.resolve(__dirname, '../public/assets');

function loadLocalAssets() {
  const g1Dir = path.join(ASSETS_DIR, 'g1');
  const sceneXml = fs.readFileSync(path.join(g1Dir, 'scene_pushbot.xml'), 'utf8');
  const robotXml = fs.readFileSync(path.join(g1Dir, 'g1_12dof.xml'), 'utf8');
  const meshBuffers: Record<string, Uint8Array> = {};
  for (const file of G1_MESH_FILES) {
    meshBuffers[file] = new Uint8Array(fs.readFileSync(path.join(g1Dir, 'meshes', file)));
  }
  const onnxBuf = new Uint8Array(fs.readFileSync(path.join(ASSETS_DIR, 'g1_rl_locomotion.onnx')));
  return {
    sceneXml,
    robotXml,
    meshBuffers,
    onnxBuffers: {
      g1_rl_locomotion: onnxBuf,
    },
  };
}

describe('Unitree G1 MuJoCo WASM + Real RL Policy Integration', () => {
  it('loads real G1 STL meshes, steps stably at 50 Hz RL / 500 Hz physics, and outputs GRFs & torques', async () => {
    const engine = new PushBotEngine(loadLocalAssets());
    await engine.init();

    const geoms = engine.getGeomSpecs();
    const meshGeoms = geoms.filter((g) => g.type === 'mesh');
    expect(meshGeoms.length).toBe(27);
    expect(meshGeoms.every((g) => g.meshFile?.includes('assets/g1/meshes/'))).toBe(true);

    // Verify MuJoCo mesh_pos/mesh_quat compensation restores exact XML STL local transforms
    const torsoGeom = meshGeoms.find((g) => g.meshFile?.endsWith('/torso_link_23dof_rev_1_0.STL'));
    expect(torsoGeom).toBeDefined();
    expect(torsoGeom!.localPos[0]).toBeCloseTo(0, 4);
    expect(torsoGeom!.localPos[1]).toBeCloseTo(0, 4);
    expect(torsoGeom!.localPos[2]).toBeCloseTo(0, 4);
    expect(torsoGeom!.localQuat[0]).toBeCloseTo(0, 4);
    expect(torsoGeom!.localQuat[1]).toBeCloseTo(0, 4);
    expect(torsoGeom!.localQuat[2]).toBeCloseTo(0, 4);
    expect(Math.abs(torsoGeom!.localQuat[3])).toBeCloseTo(1, 4);

    // Verify non-identity XML offset (left_shoulder_pitch_link: MuJoCo pos [-7.2e-6, 0.10022, 0.29178])
    const shoulderGeom = meshGeoms.find((g) => g.meshFile?.endsWith('/left_shoulder_pitch_link.STL'));
    expect(shoulderGeom).toBeDefined();
    expect(shoulderGeom!.localPos[0]).toBeCloseTo(-7.2e-6, 4);
    expect(shoulderGeom!.localPos[1]).toBeCloseTo(0.29178, 4);
    expect(shoulderGeom!.localPos[2]).toBeCloseTo(-0.10022, 4);

    engine.updateParams({
      controlLatencyMs: 0,
      floorFriction: 1.0,
      actuatorStrength: 1.0,
      sensorNoiseStd: 0,
      counterfactualPreset: 'off',
    });
    engine.setVelocityCommand(0.0, 0.0, 0.0);
    engine.reset();

    // Step 2.0 seconds (120 frames at 60 Hz)
    let snap = engine.getSnapshot();
    let maxTotalGrf = 0;
    for (let f = 0; f < 120; f++) {
      snap = await engine.stepFrame(1 / 60);
      maxTotalGrf = Math.max(maxTotalGrf, snap.grfLeft.magnitudeN + snap.grfRight.magnitudeN);
    }

    expect(snap.hasFallen).toBe(false);
    expect(snap.torsoTiltDeg).toBeLessThan(20);
    expect(snap.capturePoint.comHeight).toBeGreaterThan(0.55);
    expect(Number.isFinite(snap.capturePoint.stabilityMarginM)).toBe(true);
    expect(snap.jointTorques).toHaveLength(12);
    expect(snap.peakJointTorque).not.toBeNull();
    expect(maxTotalGrf).toBeGreaterThan(150); // ~35 kg G1 -> ~340 N standing weight
    expect(snap.comTrail.length).toBe(60);

    engine.dispose();
  }, 30000);

  it('tracks forward velocity command (vx = 0.5 m/s) with real dynamic stepping', async () => {
    const engine = new PushBotEngine(loadLocalAssets());
    await engine.init();
    engine.updateParams({ counterfactualPreset: 'off' });
    engine.setVelocityCommand(0.5, 0.0, 0.0);
    engine.reset();

    let snap = engine.getSnapshot();
    for (let f = 0; f < 150; f++) {
      snap = await engine.stepFrame(1 / 60);
    }

    expect(snap.hasFallen).toBe(false);
    expect(snap.torsoPosition[0]).toBeGreaterThan(0.35);

    engine.dispose();
  }, 30000);

  it('runs the Dual-World Counterfactual Ghost Twin in lockstep and diverges under combined perturbation', async () => {
    const engine = new PushBotEngine(loadLocalAssets());
    await engine.init();

    engine.updateParams({
      controlLatencyMs: 0,
      floorFriction: 1.0,
      actuatorStrength: 1.0,
      counterfactualPreset: 'combined_gap',
    });
    engine.reset();

    // Let robot settle briefly
    for (let f = 0; f < 25; f++) {
      await engine.stepFrame(1 / 60);
    }
    expect(engine.getSnapshot().ghost?.active).toBe(false);

    // Apply a strong shove: ghost should snapshot and diverge under 36 ms delay + 0.45 friction
    engine.applyShove([260, 0, 80], 0.12);
    let snap = engine.getSnapshot();
    for (let f = 0; f < 75; f++) {
      snap = await engine.stepFrame(1 / 60);
    }

    expect(snap.ghost).not.toBeNull();
    expect(snap.ghost?.active).toBe(true);
    expect(snap.ghost?.bodies.length).toBeGreaterThan(10);

    const dx = snap.torsoPosition[0] - (snap.ghost?.torsoPosition[0] ?? 0);
    const dy = snap.torsoPosition[1] - (snap.ghost?.torsoPosition[1] ?? 0);
    const dz = snap.torsoPosition[2] - (snap.ghost?.torsoPosition[2] ?? 0);
    const divergenceM = Math.hypot(dx, dy, dz);
    expect(divergenceM).toBeGreaterThan(0.02);

    // Also test throwCube activates a real physics projectile block
    engine.throwCube('torso', 6.5);
    snap = await engine.stepFrame(1 / 60);
    const activeCubes = snap.bodies.filter((b) => b.isProjectile && b.active);
    expect(activeCubes).toHaveLength(1);

    engine.dispose();
  }, 30000);

  it('executes a deterministic Nominal vs Perturbed Push Survival Map sweep', async () => {
    const engine = new PushBotEngine(loadLocalAssets());
    await engine.init();
    engine.updateParams({
      controlLatencyMs: 36,
      floorFriction: 0.45,
      actuatorStrength: 0.8,
    });
    engine.reset();

    const sweepA = await engine.runBasinSweep(undefined, {
      numAngles: 4,
      impulsesNs: [12, 24, 38],
    });
    const sweepB = await engine.runBasinSweep(undefined, {
      numAngles: 4,
      impulsesNs: [12, 24, 38],
    });

    expect(sweepA.numAngles).toBe(4);
    expect(sweepA.phasesPerCell).toBe(4);
    expect(sweepA.evalWindowSec).toBe(3.0);
    expect(sweepA.nominalDeployment.angles).toHaveLength(4);
    expect(sweepA.perturbedDeployment.angles).toHaveLength(4);
    expect(sweepA.nominalDeployment.survivalRate).toBeGreaterThanOrEqual(
      sweepA.perturbedDeployment.survivalRate
    );
    // Determinism: two consecutive sweeps must produce identical survival grids
    expect(sweepB.nominalDeployment.angles).toEqual(sweepA.nominalDeployment.angles);
    expect(sweepB.perturbedDeployment.angles).toEqual(sweepA.perturbedDeployment.angles);
    expect(sweepB.nominalDeployment.meanThresholdNs).toBe(sweepA.nominalDeployment.meanThresholdNs);
    expect(sweepB.perturbedDeployment.meanThresholdNs).toBe(
      sweepA.perturbedDeployment.meanThresholdNs
    );

    engine.dispose();
  }, 120000);

  it('disengages RL policy on fall, settles passively with zero torque spikes, locks fall telemetry, and recovers cleanly on reset()', async () => {
    const engine = new PushBotEngine(loadLocalAssets());
    await engine.init();

    engine.updateParams({
      controlLatencyMs: 0,
      floorFriction: 1.0,
      actuatorStrength: 1.0,
      sensorNoiseStd: 0,
      counterfactualPreset: 'off',
    });
    engine.reset();

    // Let robot settle briefly
    for (let f = 0; f < 15; f++) {
      await engine.stepFrame(1 / 60);
    }

    // Deliver a decisive knockdown shove
    engine.applyShove([650, 0, 120], 0.16, 'torso_link');

    let snap = engine.getSnapshot();
    for (let f = 0; f < 90 && !snap.hasFallen; f++) {
      snap = await engine.stepFrame(1 / 60);
    }

    expect(snap.hasFallen).toBe(true);
    expect(snap.fallTimeSec).not.toBeNull();
    expect(snap.fallTiltDeg).not.toBeNull();
    const lockedFallTime = snap.fallTimeSec!;
    const lockedFallTilt = snap.fallTiltDeg!;

    // Step another 1.5 seconds after falling and verify passive settling & zero torque spikes
    let maxPostFallTorqueNm = 0;
    for (let f = 0; f < 90; f++) {
      snap = await engine.stepFrame(1 / 60);
      expect(snap.hasFallen).toBe(true);
      expect(snap.fallTimeSec).toBe(lockedFallTime);
      expect(snap.fallTiltDeg).toBe(lockedFallTilt);
      for (const jt of snap.jointTorques) {
        expect(Number.isFinite(jt.torqueNm)).toBe(true);
        maxPostFallTorqueNm = Math.max(maxPostFallTorqueNm, Math.abs(jt.torqueNm));
      }
      expect(Number.isFinite(snap.capturePoint.stabilityMarginM)).toBe(true);
      expect(Number.isFinite(snap.torsoPosition[0])).toBe(true);
      expect(Number.isFinite(snap.torsoPosition[1])).toBe(true);
      expect(Number.isFinite(snap.torsoPosition[2])).toBe(true);
    }

    // Passive fall damping clamp is 8.0 Nm (vs 50-139 Nm active RL leg kicks)
    expect(maxPostFallTorqueNm).toBeLessThanOrEqual(8.01);

    // Clean reset() must restore upright walking with cleared fall state
    engine.reset();
    snap = engine.getSnapshot();
    expect(snap.hasFallen).toBe(false);
    expect(snap.fallTimeSec).toBeNull();
    expect(snap.fallTiltDeg).toBeNull();
    expect(snap.activeShove).toBeNull();

    engine.setVelocityCommand(0.3, 0, 0);
    for (let f = 0; f < 90; f++) {
      snap = await engine.stepFrame(1 / 60);
    }
    expect(snap.hasFallen).toBe(false);
    expect(snap.torsoTiltDeg).toBeLessThan(20);
    expect(snap.capturePoint.comHeight).toBeGreaterThan(0.55);

    engine.dispose();
  }, 30000);

  it('supports targeted-body shoves with hitPointWorld torque and mirrors to the Ghost Twin', async () => {
    const engine = new PushBotEngine(loadLocalAssets());
    await engine.init();

    engine.updateParams({
      controlLatencyMs: 0,
      floorFriction: 1.0,
      actuatorStrength: 1.0,
      counterfactualPreset: 'latency_36ms',
    });
    engine.reset();

    for (let f = 0; f < 15; f++) {
      await engine.stepFrame(1 / 60);
    }

    const basePos = engine.getSnapshot().torsoPosition;
    // Target upper left shoulder with explicit hitPointWorld
    const shoulderHit: [number, number, number] = [basePos[0], basePos[1] + 0.25, basePos[2] - 0.14];
    engine.applyShove([180, 0, 40], 0.1, 'left_shoulder_pitch_link', shoulderHit);

    let snap = await engine.stepFrame(1 / 60);
    expect(snap.activeShove).not.toBeNull();
    expect(snap.activeShove?.targetBodyName).toBe('left_shoulder_pitch_link');
    expect(snap.ghost?.active).toBe(true);

    // Step forward and confirm stability & finite state
    for (let f = 0; f < 30; f++) {
      snap = await engine.stepFrame(1 / 60);
      expect(Number.isFinite(snap.torsoPosition[0])).toBe(true);
      expect(Number.isFinite(snap.torsoPosition[1])).toBe(true);
    }

    // Also test direct leg body targeting
    engine.applyShove([120, 0, 0], 0.08, 'left_hip_pitch_link');
    snap = await engine.stepFrame(1 / 60);
    expect(snap.activeShove?.targetBodyName).toBe('left_hip_pitch_link');
    for (let f = 0; f < 20; f++) {
      snap = await engine.stepFrame(1 / 60);
      expect(Number.isFinite(snap.torsoTiltDeg)).toBe(true);
    }

    engine.dispose();
  }, 30000);

  it('loads and validates custom .onnx policies for primary and ghost targets and resets cleanly', async () => {
    const assets = loadLocalAssets();
    const engine = new PushBotEngine(assets);
    await engine.init();

    // Reject empty or invalid ONNX files with clear human-readable errors
    await expect(
      engine.loadCustomPolicy('empty.onnx', new ArrayBuffer(0), 'primary')
    ).rejects.toThrow(/empty/i);

    await expect(
      engine.loadCustomPolicy('corrupt.onnx', new Uint8Array([1, 2, 3, 4]).buffer, 'primary')
    ).rejects.toThrow(/Invalid ONNX file/i);

    // Load a valid G1 12-DoF ONNX policy into primary and ghost
    const validBuf = assets.onnxBuffers.g1_rl_locomotion.slice().buffer;
    const primaryInfo = await engine.loadCustomPolicy('SuperMimic walk1-v2', validBuf, 'primary');
    expect(primaryInfo.label).toBe('SuperMimic walk1-v2');
    expect(primaryInfo.target).toBe('primary');
    expect(primaryInfo.isRecurrent).toBe(true);

    const ghostInfo = await engine.loadCustomPolicy('DMO walk1-v2', validBuf, 'ghost');
    expect(ghostInfo.label).toBe('DMO walk1-v2');
    expect(ghostInfo.target).toBe('ghost');

    let snap = engine.getSnapshot();
    expect(snap.isCustomPrimaryPolicy).toBe(true);
    expect(snap.primaryPolicyLabel).toBe('SuperMimic walk1-v2');
    expect(snap.ghost?.isCustomPolicy).toBe(true);
    expect(snap.ghost?.policyLabel).toBe('DMO walk1-v2');

    // Step with custom policies active
    for (let f = 0; f < 30; f++) {
      snap = await engine.stepFrame(1 / 60);
    }
    expect(snap.hasFallen).toBe(false);

    // Reset back to built-in default policy
    engine.resetToDefaultPolicy('both');
    snap = engine.getSnapshot();
    expect(snap.isCustomPrimaryPolicy).toBe(false);
    expect(snap.ghost?.isCustomPolicy).toBe(false);

    engine.dispose();
  }, 30000);

  it('diagnoses settle yaw/xy drift and mirrors 90/270 and 45/315 pushes at 25 and 35 Ns across all 4 phases', async () => {
    const engine = new PushBotEngine(loadLocalAssets());
    await engine.init();

    const nominalProbe = await engine.probeDirectionalPhases(
      [90, 270, 45, 315],
      [25, 35],
      {
        controlLatencyMs: 0,
        floorFriction: 1.0,
        actuatorStrength: 1.0,
        sensorNoiseStd: 0.0,
      }
    );

    const gapProbe = await engine.probeDirectionalPhases(
      [90, 270, 45, 315],
      [25, 35],
      {
        controlLatencyMs: 36,
        floorFriction: 0.45,
        actuatorStrength: 0.8,
        sensorNoiseStd: 0.03,
      }
    );

    console.log('=== SETTLED PHASES (NOMINAL) ===');
    for (const p of nominalProbe.settledPhases) {
      console.log(
        `step=${p.step} (+${p.offsetSec.toFixed(1)}s): x=${p.xM.toFixed(4)}m, y=${p.yM.toFixed(4)}m, yaw=${p.yawDeg.toFixed(2)}deg`
      );
    }

    console.log('=== SETTLED PHASES (COMBINED_GAP) ===');
    for (const p of gapProbe.settledPhases) {
      console.log(
        `step=${p.step} (+${p.offsetSec.toFixed(1)}s): x=${p.xM.toFixed(4)}m, y=${p.yM.toFixed(4)}m, yaw=${p.yawDeg.toFixed(2)}deg`
      );
    }

    console.log('=== MIRROR TEST (NOMINAL) ===');
    for (const e of nominalProbe.entries) {
      console.log(
        `angle=${e.angleDeg}deg, impulse=${e.impulseNs}Ns, forceMj=[${e.forceMjPhase0.map((v) => v.toFixed(1)).join(', ')}], dY_0.1s=${e.pelvisDeltaYPhase0M.toFixed(4)}m, phases=[${e.survivedByPhase.map((b) => (b ? 'PASS' : 'FAIL')).join(', ')}], all=${e.allSurvived}`
      );
    }

    console.log('=== MIRROR TEST (COMBINED_GAP) ===');
    for (const e of gapProbe.entries) {
      console.log(
        `angle=${e.angleDeg}deg, impulse=${e.impulseNs}Ns, forceMj=[${e.forceMjPhase0.map((v) => v.toFixed(1)).join(', ')}], dY_0.1s=${e.pelvisDeltaYPhase0M.toFixed(4)}m, phases=[${e.survivedByPhase.map((b) => (b ? 'PASS' : 'FAIL')).join(', ')}], all=${e.allSurvived}`
      );
    }

    // Verify angleDeg = 90 pushes toward robot's right (MuJoCo -y)
    const entry90 = nominalProbe.entries.find((e) => e.angleDeg === 90 && e.impulseNs === 25)!;
    expect(entry90.forceMjPhase0[1]).toBeLessThan(-200);
    expect(entry90.pelvisDeltaYPhase0M).toBeLessThan(0);

    // Verify angleDeg = 270 pushes toward robot's left (MuJoCo +y)
    const entry270 = nominalProbe.entries.find((e) => e.angleDeg === 270 && e.impulseNs === 25)!;
    expect(entry270.forceMjPhase0[1]).toBeGreaterThan(200);
    expect(entry270.pelvisDeltaYPhase0M).toBeGreaterThan(0);

    expect(nominalProbe.settledPhases).toHaveLength(4);
    expect(nominalProbe.entries).toHaveLength(8);
    expect(nominalProbe.settledPhases.every((p) => Math.abs(p.yawDeg) < 5)).toBe(true);
    expect(gapProbe.settledPhases.every((p) => Math.abs(p.yawDeg) < 5)).toBe(true);

    engine.dispose();
  }, 120000);
});
