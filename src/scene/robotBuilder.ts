import * as THREE from 'three';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import type { GeomSpec, Vec3 } from '../types/sim';

export interface RobotMaterialSet {
  /** Matte off-white / light silver aerospace shell (torso, knee shrouds, pelvis contour). */
  offWhiteShell: THREE.MeshStandardMaterial;
  /** Matte dark charcoal/graphite aerospace polymer (pelvis core, hips, elbows, hands, head). */
  darkPolymer: THREE.MeshStandardMaterial;
  /** Brushed aluminum / titanium mechanical accents (logo, joints, hardware). */
  brushedTitanium: THREE.MeshStandardMaterial;
  /** Translucent amber/coral holographic material for the Counterfactual Ghost Twin. */
  ghostShell: THREE.MeshPhysicalMaterial;
  /** Slightly deeper translucent coral for ghost dark-polymer parts to preserve silhouette depth. */
  ghostDark: THREE.MeshPhysicalMaterial;
  /** Calibration test block matte ceramic shell. */
  blockShell: THREE.MeshStandardMaterial;
  /** Calibration test block dark graphite bands. */
  blockAccent: THREE.MeshStandardMaterial;
  /** Dynamic stability indicator material. */
  statusLed: THREE.MeshStandardMaterial;
}

const stlLoader = new STLLoader();
const geometryCache = new Map<string, Promise<THREE.BufferGeometry>>();

export interface StlLoadProgress {
  loadedBytes: number;
  totalBytes: number;
  completedFiles: number;
  totalFiles: number;
}

/**
 * Loads a Unitree G1 STL mesh once, rotates its vertices from MuJoCo
 * local Z-up into Three.js local Y-up (-90 deg around X), and caches the
 * BufferGeometry so both the solid robot and Ghost Twin share the same GPU buffers.
 */
export function loadStlGeometryCached(
  url: string,
  onProgress?: (loadedBytes: number, totalBytes: number) => void
): Promise<THREE.BufferGeometry> {
  const existing = geometryCache.get(url);
  if (existing) {
    return existing;
  }

  const promise = new Promise<THREE.BufferGeometry>((resolve, reject) => {
    stlLoader.load(
      url,
      (geometry) => {
        // Convert MuJoCo Z-up local mesh coordinates into Three.js Y-up coordinates
        geometry.rotateX(-Math.PI / 2);
        if (!geometry.attributes.normal) {
          geometry.computeVertexNormals();
        }
        geometry.computeBoundingSphere();
        resolve(geometry);
      },
      (event) => {
        if (onProgress) {
          const total = event.lengthComputable ? event.total : 0;
          onProgress(event.loaded, total);
        }
      },
      (err) => {
        geometryCache.delete(url);
        reject(err instanceof Error ? err : new Error(`Failed to load STL mesh: ${url}`));
      }
    );
  });

  geometryCache.set(url, promise);
  return promise;
}

export function createRobotMaterials(): RobotMaterialSet {
  const offWhiteShell = new THREE.MeshStandardMaterial({
    color: 0xadb6c4,
    roughness: 0.38,
    metalness: 0.28,
    envMapIntensity: 0.95,
  });

  const darkPolymer = new THREE.MeshStandardMaterial({
    color: 0x23272f,
    roughness: 0.44,
    metalness: 0.18,
    envMapIntensity: 0.9,
  });

  const brushedTitanium = new THREE.MeshStandardMaterial({
    color: 0x7c899c,
    roughness: 0.26,
    metalness: 0.78,
    envMapIntensity: 1.15,
  });

  const ghostShell = new THREE.MeshPhysicalMaterial({
    color: 0xf97316,
    emissive: 0xea580c,
    emissiveIntensity: 0.24,
    roughness: 0.24,
    metalness: 0.08,
    transmission: 0.0,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
    side: THREE.FrontSide,
  });

  const ghostDark = new THREE.MeshPhysicalMaterial({
    color: 0xdc4a38,
    emissive: 0xb91c1c,
    emissiveIntensity: 0.18,
    roughness: 0.3,
    metalness: 0.12,
    transparent: true,
    opacity: 0.28,
    depthWrite: false,
    side: THREE.FrontSide,
  });

  const blockShell = new THREE.MeshStandardMaterial({
    color: 0xf1f5f9,
    roughness: 0.34,
    metalness: 0.08,
  });

  const blockAccent = new THREE.MeshStandardMaterial({
    color: 0x334155,
    roughness: 0.45,
    metalness: 0.35,
  });

  const statusLed = new THREE.MeshStandardMaterial({
    color: 0x059669,
    emissive: 0x059669,
    emissiveIntensity: 0.9,
    roughness: 0.2,
    metalness: 0.1,
  });

  return {
    offWhiteShell,
    darkPolymer,
    brushedTitanium,
    ghostShell,
    ghostDark,
    blockShell,
    blockAccent,
    statusLed,
  };
}

/**
 * Selects an authentic Unitree G1 PBR material based on the mesh filename and body name.
 */
function pickG1Material(
  spec: GeomSpec,
  materials: RobotMaterialSet,
  isGhost: boolean
): THREE.Material {
  const key = `${spec.meshFile ?? ''} ${spec.bodyName} ${spec.name}`.toLowerCase();

  const isLightShell =
    key.includes('torso_link') ||
    key.includes('pelvis_contour') ||
    key.includes('knee_link') ||
    key.includes('shoulder_roll') ||
    key.includes('hip_yaw') ||
    key.includes('ankle_roll');

  const isTitaniumAccent =
    key.includes('logo_link') ||
    key.includes('hip_roll') ||
    key.includes('ankle_pitch') ||
    key.includes('elbow_link');

  if (isGhost) {
    return isLightShell ? materials.ghostShell : materials.ghostDark;
  }

  if (isTitaniumAccent) {
    return materials.brushedTitanium;
  }

  if (isLightShell) {
    return materials.offWhiteShell;
  }

  return materials.darkPolymer;
}

/**
 * Builds a clean, studio-grade calibration test block for thrown projectiles.
 */
export function buildCalibrationBlock(
  halfSize: Vec3,
  materials: RobotMaterialSet
): THREE.Group {
  const group = new THREE.Group();
  const sx = Math.max(halfSize[0] * 2, 0.08);
  const sy = Math.max(halfSize[1] * 2, 0.08);
  const sz = Math.max(halfSize[2] * 2, 0.08);

  const core = new THREE.Mesh(
    new THREE.BoxGeometry(sx, sy, sz),
    materials.blockShell
  );
  core.castShadow = true;
  core.receiveShadow = true;
  group.add(core);

  // Subtle recessed dark calibration band around center
  const band = new THREE.Mesh(
    new THREE.BoxGeometry(sx * 1.015, sy * 0.2, sz * 1.015),
    materials.blockAccent
  );
  band.castShadow = true;
  band.receiveShadow = true;
  group.add(band);

  return group;
}

function createPrimitiveGeometry(spec: GeomSpec): THREE.BufferGeometry | null {
  const [s0, s1, s2] = spec.size;
  switch (spec.type) {
    case 'box':
      return new THREE.BoxGeometry(s0 * 2, s1 * 2, s2 * 2);
    case 'capsule':
      return new THREE.CapsuleGeometry(s0, Math.max(s1 * 2, 0.001), 10, 20);
    case 'cylinder':
      return new THREE.CylinderGeometry(s0, s0, Math.max(s1 * 2, 0.001), 20);
    case 'sphere':
      return new THREE.SphereGeometry(s0, 20, 14);
    default:
      return null;
  }
}

/**
 * Builds a Three.js Group for a single MuJoCo body from its GeomSpecs, loading
 * real Unitree G1 STL meshes via the shared geometry cache.
 */
export async function buildBodyAssembly(
  bodySpecs: GeomSpec[],
  materials: RobotMaterialSet,
  isGhost: boolean
): Promise<THREE.Group> {
  const group = new THREE.Group();

  await Promise.all(
    bodySpecs.map(async (spec) => {
      if (spec.type === 'plane') return;

      if (spec.isProjectile) {
        if (isGhost) return;
        const block = buildCalibrationBlock(spec.size, materials);
        block.position.set(spec.localPos[0], spec.localPos[1], spec.localPos[2]);
        block.quaternion.set(
          spec.localQuat[0],
          spec.localQuat[1],
          spec.localQuat[2],
          spec.localQuat[3]
        );
        group.add(block);
        return;
      }

      let geometry: THREE.BufferGeometry | null = null;
      if (spec.type === 'mesh' && spec.meshFile) {
        try {
          geometry = await loadStlGeometryCached(spec.meshFile);
        } catch (err) {
          console.warn(`STL load failed for ${spec.meshFile}:`, err);
          return;
        }
      } else {
        geometry = createPrimitiveGeometry(spec);
      }

      if (!geometry) return;

      const material = pickG1Material(spec, materials, isGhost);
      const mesh = new THREE.Mesh(geometry, material);
      const meshStem = spec.meshFile
        ? spec.meshFile.split('/').pop()?.replace(/\.stl$/i, '')
        : undefined;
      mesh.userData.partName = meshStem || spec.bodyName;
      mesh.position.set(spec.localPos[0], spec.localPos[1], spec.localPos[2]);
      mesh.quaternion.set(
        spec.localQuat[0],
        spec.localQuat[1],
        spec.localQuat[2],
        spec.localQuat[3]
      );

      if (spec.meshScale) {
        // Mesh scale also follows Z-up -> Y-up axis swap (mx, mz, my)
        mesh.scale.set(
          Math.abs(spec.meshScale[0]) || 1,
          Math.abs(spec.meshScale[2]) || 1,
          Math.abs(spec.meshScale[1]) || 1
        );
      }

      mesh.castShadow = !isGhost;
      mesh.receiveShadow = !isGhost;
      if (isGhost) {
        mesh.renderOrder = 4;
      }
      group.add(mesh);
    })
  );

  return group;
}

export function disposeRobotMaterials(materials: RobotMaterialSet): void {
  materials.offWhiteShell.dispose();
  materials.darkPolymer.dispose();
  materials.brushedTitanium.dispose();
  materials.ghostShell.dispose();
  materials.ghostDark.dispose();
  materials.blockShell.dispose();
  materials.blockAccent.dispose();
  materials.statusLed.dispose();
}
