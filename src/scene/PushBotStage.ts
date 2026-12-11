import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type {
  CapturePointState,
  FootGrfTelemetry,
  GeomSpec,
  JointTorqueTelemetry,
  SimSnapshot,
  Vec3,
} from '../types/sim';
import {
  buildBodyAssembly,
  createRobotMaterials,
  disposeRobotMaterials,
  loadStlGeometryCached,
  type RobotMaterialSet,
  type StlLoadProgress,
} from './robotBuilder';

export interface ShoveDragPreview {
  active: boolean;
  screenX: number;
  screenY: number;
  forceMagnitudeN: number;
  impulseNs: number;
  bodyName: string;
  bodyLabel: string;
}

export interface StageCallbacks {
  onShoveRelease: (
    forceN: Vec3,
    durationSec: number,
    targetBodyName?: string,
    hitPointWorld?: Vec3
  ) => void;
  onShoveDragChange: (preview: ShoveDragPreview) => void;
  onTorsoHoverChange: (hovering: boolean) => void;
}

interface RobotHitResult {
  point: THREE.Vector3;
  bodyName: string;
}

function formatBodyPartLabel(bodyName: string): string {
  const n = bodyName.toLowerCase();
  if (n.includes('head')) return 'Head';
  if (n.includes('torso') || n.includes('logo') || n.includes('chest')) return 'Chest';
  if (n.includes('pelvis') || n.includes('waist')) return 'Pelvis';
  const side = n.includes('left') ? 'L ' : n.includes('right') ? 'R ' : '';
  if (n.includes('shoulder')) return `${side}Shoulder`;
  if (n.includes('elbow')) return `${side}Arm`;
  if (n.includes('wrist') || n.includes('hand') || n.includes('rubber')) return `${side}Hand`;
  if (n.includes('hip')) return `${side}Hip`;
  if (n.includes('knee')) return `${side}Knee`;
  if (n.includes('ankle') || n.includes('foot')) return `${side}Foot`;
  return 'Torso';
}

interface ShockwaveRing {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  age: number;
  duration: number;
}

interface GrfArrowRig {
  group: THREE.Group;
  shaft: THREE.Mesh;
  head: THREE.Mesh;
  footDisk: THREE.Mesh;
}

interface TorqueHaloEntry {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
}

interface RibbonRig {
  mesh: THREE.Mesh;
  positions: Float32Array;
  colors: Float32Array;
  geometry: THREE.BufferGeometry;
  maxPoints: number;
}

const SHOVE_PULSE_DURATION_SEC = 0.12;
const MAX_SHOVE_FORCE_N = 450;
const FORCE_PER_METER_DRAG = 260;
const ARROW_HEAD_LEN = 0.115;
const ARROW_MIN_LEN = 0.28;
const ARROW_MAX_LEN = 1.18;

const STUDIO_BG_HEX = 0xeef0f3;
const DEFAULT_CAM_POS: Vec3 = [2.35, 1.38, 2.25];
const DEFAULT_CAM_TARGET: Vec3 = [0, 0.72, 0];

const MAX_POLY_VERTS = 16;
const MAX_RIBBON_POINTS = 64;

const UP_AXIS = new THREE.Vector3(0, 1, 0);
const COLOR_SLATE = new THREE.Color(0x64748b);
const COLOR_AMBER = new THREE.Color(0xd97706);
const COLOR_ORANGE = new THREE.Color(0xea580c);
const COLOR_CRIMSON = new THREE.Color(0xdc2626);
const COLOR_COM_TRAIL_START = new THREE.Color(0x94a3b8);
const COLOR_COM_TRAIL_END = new THREE.Color(0x2563eb);
const COLOR_CP_TRAIL_START = new THREE.Color(0xfca5a5);
const COLOR_CP_TRAIL_END = new THREE.Color(0xdc4a38);

export class PushBotStage {
  private container: HTMLElement;
  private callbacks: StageCallbacks;

  private renderer: THREE.WebGLRenderer;
  private pmremGenerator: THREE.PMREMGenerator;
  private envRenderTarget: THREE.WebGLRenderTarget;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private keyLight: THREE.DirectionalLight;

  private robotMaterials: RobotMaterialSet;
  private bodyGroups = new Map<number, THREE.Group>();
  private bodyGroupsByName = new Map<string, THREE.Group>();
  private robotPickMeshes: THREE.Object3D[] = [];

  // Counterfactual Ghost Twin scene graph
  private ghostRoot = new THREE.Group();
  private ghostBodyGroups = new Map<number, THREE.Group>();
  private ghostFloorRing: THREE.Mesh;

  // Floor telemetry meshes (Support polygon, CoM, Capture Point)
  private supportPolyFill: THREE.Mesh;
  private supportPolyFillPos: Float32Array;
  private supportPolyLine: THREE.LineLoop;
  private supportPolyLinePos: Float32Array;
  private comRing: THREE.Mesh;
  private comDropLine: THREE.Line;
  private cpMarker: THREE.Mesh;
  private cpHalo: THREE.Mesh;
  private cpLinkLine: THREE.Line;

  // Force & Torque X-Ray overlay group
  private xrayRoot = new THREE.Group();
  private xrayEnabled = false;
  private grfLeftRig: GrfArrowRig;
  private grfRightRig: GrfArrowRig;
  private torqueHalos = new Map<string, TorqueHaloEntry>();
  private torqueHaloGeo: THREE.TorusGeometry;
  private comRibbon: RibbonRig;
  private cpRibbon: RibbonRig;

  // 3D Force Vector Arrow (for drag preview & active shove)
  private arrowGroup: THREE.Group;
  private arrowShaft: THREE.Mesh;
  private arrowHead: THREE.Mesh;
  private arrowContactRing: THREE.Mesh;
  private arrowContactDot: THREE.Mesh;
  private arrowMaterial: THREE.MeshStandardMaterial;
  private arrowRingMaterial: THREE.MeshBasicMaterial;
  private arrowDropLine: THREE.Line;
  private arrowFloorDot: THREE.Mesh;

  // Expanding impulse rings on shove release
  private shockwaves: ShockwaveRing[] = [];

  // Reusable scratch objects (zero per-frame allocations)
  private tmpVecA = new THREE.Vector3();
  private tmpVecB = new THREE.Vector3();
  private tmpVecC = new THREE.Vector3();
  private tmpVecD = new THREE.Vector3();
  private tmpColor = new THREE.Color();

  // Pointer & drag state
  private raycaster = new THREE.Raycaster();
  private pointerNdc = new THREE.Vector2();
  private dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.8);
  private dragOrigin = new THREE.Vector3(0, 0.8, 0);
  private dragBodyName = 'torso_link';
  private dragBodyLabel = 'Chest';
  private currentForceVec = new THREE.Vector3();
  private isDraggingShove = false;
  private isHoveringTorso = false;

  private latestTorsoPos = new THREE.Vector3(0, 0.78, 0);
  private floorMesh!: THREE.Mesh;
  private gridMesh!: THREE.Mesh;
  private gridShader!: THREE.ShaderMaterial;
  private cameraLocked = false;
  private resizeObserver: ResizeObserver;
  private disposed = false;

  constructor(container: HTMLElement, callbacks: StageCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(STUDIO_BG_HEX);
    this.scene.fog = new THREE.Fog(STUDIO_BG_HEX, 9.5, 25.0);

    // Studio IBL reflections for aerospace polymer, off-white shells, and brushed titanium
    this.pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envRenderTarget = this.pmremGenerator.fromScene(roomEnv, 0.04);
    roomEnv.dispose();
    this.scene.environment = this.envRenderTarget.texture;
    this.scene.environmentIntensity = 0.66;

    this.camera = new THREE.PerspectiveCamera(38, width / height, 0.05, 60);
    this.camera.position.set(...DEFAULT_CAM_POS);
    this.applyStudioViewOffset(width, height);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.maxPolarAngle = Math.PI * 0.486;
    this.controls.minDistance = 1.1;
    this.controls.maxDistance = 8.5;
    this.controls.target.set(...DEFAULT_CAM_TARGET);
    this.controls.update();

    this.robotMaterials = createRobotMaterials();
    this.keyLight = this.setupLighting();
    this.setupStudioFloor();

    // Ghost twin root + subtle coral floor marker ring
    this.ghostRoot.visible = false;
    this.scene.add(this.ghostRoot);

    this.ghostFloorRing = new THREE.Mesh(
      new THREE.RingGeometry(0.14, 0.165, 32),
      new THREE.MeshBasicMaterial({
        color: 0xea580c,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
      })
    );
    this.ghostFloorRing.rotation.x = -Math.PI / 2;
    this.ghostFloorRing.position.y = 0.004;
    this.ghostFloorRing.visible = false;
    this.scene.add(this.ghostFloorRing);

    // 3D Floor Telemetry overlays
    const telemetry = this.setupFloorTelemetry();
    this.supportPolyFill = telemetry.supportPolyFill;
    this.supportPolyFillPos = telemetry.supportPolyFillPos;
    this.supportPolyLine = telemetry.supportPolyLine;
    this.supportPolyLinePos = telemetry.supportPolyLinePos;
    this.comRing = telemetry.comRing;
    this.comDropLine = telemetry.comDropLine;
    this.cpMarker = telemetry.cpMarker;
    this.cpHalo = telemetry.cpHalo;
    this.cpLinkLine = telemetry.cpLinkLine;

    // Force & Torque X-Ray overlay
    this.xrayRoot.visible = false;
    this.scene.add(this.xrayRoot);
    this.grfLeftRig = this.createGrfArrowRig(0x0284c7);
    this.grfRightRig = this.createGrfArrowRig(0x059669);
    this.xrayRoot.add(this.grfLeftRig.group);
    this.xrayRoot.add(this.grfRightRig.group);
    this.torqueHaloGeo = new THREE.TorusGeometry(0.056, 0.0065, 10, 24);
    this.comRibbon = this.createRibbonRig(MAX_RIBBON_POINTS, 0.022);
    this.cpRibbon = this.createRibbonRig(MAX_RIBBON_POINTS, 0.016);
    this.xrayRoot.add(this.comRibbon.mesh);
    this.xrayRoot.add(this.cpRibbon.mesh);

    // 3D Force Vector Arrow
    const arrow = this.setupForceArrow();
    this.arrowGroup = arrow.group;
    this.arrowShaft = arrow.shaft;
    this.arrowHead = arrow.head;
    this.arrowContactRing = arrow.contactRing;
    this.arrowContactDot = arrow.contactDot;
    this.arrowMaterial = arrow.material;
    this.arrowRingMaterial = arrow.ringMaterial;
    this.arrowDropLine = arrow.dropLine;
    this.arrowFloorDot = arrow.floorDot;

    this.bindPointerEvents();

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  public setXrayEnabled(enabled: boolean): void {
    this.xrayEnabled = enabled;
    this.xrayRoot.visible = enabled;
  }

  private setupLighting(): THREE.DirectionalLight {
    const hemi = new THREE.HemisphereLight(0xffffff, 0xd7dde6, 0.94);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfffcf7, 2.05);
    key.position.set(3.8, 6.8, 4.2);
    key.castShadow = true;
    key.shadow.mapSize.width = 2048;
    key.shadow.mapSize.height = 2048;
    key.shadow.camera.near = 1.0;
    key.shadow.camera.far = 18;
    const d = 3.0;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.014;
    key.shadow.radius = 2.6;
    this.scene.add(key);
    this.scene.add(key.target);

    const rim = new THREE.DirectionalLight(0xe4eeff, 0.78);
    rim.position.set(-4.0, 3.6, -3.2);
    this.scene.add(rim);

    const fill = new THREE.DirectionalLight(0xfff4e6, 0.44);
    fill.position.set(2.4, 2.0, -3.0);
    this.scene.add(fill);

    return key;
  }

  private setupStudioFloor(): void {
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0xe9ecf0,
      roughness: 0.94,
      metalness: 0.0,
    });
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(64, 64), floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    this.floorMesh = floor;
    this.scene.add(floor);

    const gridShader = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        uColorMinor: { value: new THREE.Color(0xd5dbe3) },
        uColorMajor: { value: new THREE.Color(0xbac4d1) },
        uColorAxis: { value: new THREE.Color(0x94a3b8) },
        uCenter: { value: new THREE.Vector2(0, 0) },
      },
      vertexShader: `
        varying vec3 vWorldPos;
        void main() {
          vec4 worldPosition = modelMatrix * vec4(position, 1.0);
          vWorldPos = worldPosition.xyz;
          gl_Position = projectionMatrix * viewMatrix * worldPosition;
        }
      `,
      fragmentShader: `
        varying vec3 vWorldPos;
        uniform vec3 uColorMinor;
        uniform vec3 uColorMajor;
        uniform vec3 uColorAxis;
        uniform vec2 uCenter;

        float gridFactor(vec2 coord, float scale, float lineWidth) {
          vec2 p = coord / scale;
          vec2 grid = abs(fract(p - 0.5) - 0.5) / fwidth(p);
          float line = min(grid.x, grid.y);
          return 1.0 - min(line / lineWidth, 1.0);
        }

        void main() {
          vec2 xz = vWorldPos.xz;
          float dist = length(xz - uCenter);
          float fade = exp(-dist * dist * 0.018);

          float minor = gridFactor(xz, 0.25, 0.95) * 0.38;
          float major = gridFactor(xz, 1.0, 1.15) * 0.68;

          vec3 col = mix(uColorMinor, uColorMajor, clamp(major, 0.0, 1.0));
          float alpha = max(minor, major);

          float axisX = 1.0 - smoothstep(0.0, 0.012, abs(xz.y));
          float axisZ = 1.0 - smoothstep(0.0, 0.012, abs(xz.x));
          float axis = max(axisX, axisZ);
          if (axis > 0.01) {
            col = mix(col, uColorAxis, axis * 0.55);
            alpha = max(alpha, axis * 0.42);
          }

          gl_FragColor = vec4(col, alpha * fade);
        }
      `,
    });

    const gridPlane = new THREE.Mesh(new THREE.PlaneGeometry(48, 48), gridShader);
    gridPlane.rotation.x = -Math.PI / 2;
    gridPlane.position.y = 0.0015;
    this.gridShader = gridShader;
    this.gridMesh = gridPlane;
    this.scene.add(gridPlane);
  }

  private setupFloorTelemetry() {
    // Pre-allocated dynamic geometry for support polygon fill (zero per-frame allocations)
    const supportPolyFillPos = new Float32Array((MAX_POLY_VERTS - 2) * 3 * 3);
    const fillGeo = new THREE.BufferGeometry();
    fillGeo.setAttribute('position', new THREE.BufferAttribute(supportPolyFillPos, 3));
    fillGeo.setDrawRange(0, 0);

    const polyFillMat = new THREE.MeshBasicMaterial({
      color: 0x059669,
      transparent: true,
      opacity: 0.13,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const supportPolyFill = new THREE.Mesh(fillGeo, polyFillMat);
    supportPolyFill.position.y = 0.003;
    supportPolyFill.frustumCulled = false;
    this.scene.add(supportPolyFill);

    const supportPolyLinePos = new Float32Array(MAX_POLY_VERTS * 3);
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute('position', new THREE.BufferAttribute(supportPolyLinePos, 3));
    lineGeo.setDrawRange(0, 0);

    const polyLineMat = new THREE.LineBasicMaterial({
      color: 0x047857,
      transparent: true,
      opacity: 0.78,
    });
    const supportPolyLine = new THREE.LineLoop(lineGeo, polyLineMat);
    supportPolyLine.position.y = 0.0045;
    supportPolyLine.frustumCulled = false;
    this.scene.add(supportPolyLine);

    const comRing = new THREE.Mesh(
      new THREE.RingGeometry(0.018, 0.03, 28),
      new THREE.MeshBasicMaterial({
        color: 0x334155,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.85,
        depthWrite: false,
      })
    );
    comRing.rotation.x = -Math.PI / 2;
    comRing.position.y = 0.0055;
    this.scene.add(comRing);

    const dropGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.01, 0),
      new THREE.Vector3(0, 0.8, 0),
    ]);
    const comDropLine = new THREE.Line(
      dropGeo,
      new THREE.LineBasicMaterial({
        color: 0x475569,
        transparent: true,
        opacity: 0.36,
      })
    );
    this.scene.add(comDropLine);

    const cpMarker = new THREE.Mesh(
      new THREE.CircleGeometry(0.022, 24),
      new THREE.MeshBasicMaterial({
        color: 0x059669,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.94,
        depthWrite: false,
      })
    );
    cpMarker.rotation.x = -Math.PI / 2;
    cpMarker.position.y = 0.007;
    this.scene.add(cpMarker);

    const cpHalo = new THREE.Mesh(
      new THREE.RingGeometry(0.032, 0.044, 28),
      new THREE.MeshBasicMaterial({
        color: 0x059669,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.36,
        depthWrite: false,
      })
    );
    cpHalo.rotation.x = -Math.PI / 2;
    cpHalo.position.y = 0.0065;
    this.scene.add(cpHalo);

    const linkGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.006, 0),
      new THREE.Vector3(0, 0.006, 0),
    ]);
    const cpLinkLine = new THREE.Line(
      linkGeo,
      new THREE.LineBasicMaterial({
        color: 0x0f766e,
        transparent: true,
        opacity: 0.72,
      })
    );
    this.scene.add(cpLinkLine);

    return {
      supportPolyFill,
      supportPolyFillPos,
      supportPolyLine,
      supportPolyLinePos,
      comRing,
      comDropLine,
      cpMarker,
      cpHalo,
      cpLinkLine,
    };
  }

  private createGrfArrowRig(colorHex: number): GrfArrowRig {
    const group = new THREE.Group();
    group.visible = false;

    const mat = new THREE.MeshStandardMaterial({
      color: colorHex,
      emissive: colorHex,
      emissiveIntensity: 0.16,
      roughness: 0.32,
      metalness: 0.1,
    });

    const shaftGeo = new THREE.CylinderGeometry(0.009, 0.009, 1, 14);
    shaftGeo.translate(0, 0.5, 0);
    const shaft = new THREE.Mesh(shaftGeo, mat);

    const headGeo = new THREE.ConeGeometry(0.022, 0.068, 16);
    headGeo.translate(0, 0.034, 0);
    const head = new THREE.Mesh(headGeo, mat);

    const diskMat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.32,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const footDisk = new THREE.Mesh(new THREE.RingGeometry(0.028, 0.052, 24), diskMat);
    footDisk.rotation.x = -Math.PI / 2;

    group.add(shaft);
    group.add(head);
    group.add(footDisk);

    return { group, shaft, head, footDisk };
  }

  private createRibbonRig(maxPoints: number, _halfWidth: number): RibbonRig {
    // Triangle strip of (maxPoints - 1) quads = (maxPoints - 1) * 2 triangles * 3 verts
    const maxVerts = (maxPoints - 1) * 6;
    const positions = new Float32Array(maxVerts * 3);
    const colors = new Float32Array(maxVerts * 4);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 4));
    geometry.setDrawRange(0, 0);

    const material = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      side: THREE.DoubleSide,
      depthWrite: false,
    });

    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.renderOrder = 2;

    return { mesh, positions, colors, geometry, maxPoints };
  }

  private setupForceArrow() {
    const group = new THREE.Group();
    group.visible = false;

    const material = new THREE.MeshStandardMaterial({
      color: 0xea580c,
      emissive: 0xc2410c,
      emissiveIntensity: 0.12,
      roughness: 0.28,
      metalness: 0.08,
    });

    const ringMaterial = new THREE.MeshBasicMaterial({
      color: 0xea580c,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.82,
      depthWrite: false,
    });

    // Contact anchor ring + crisp inner dot flush near the clicked surface point
    const contactRing = new THREE.Mesh(
      new THREE.RingGeometry(0.024, 0.038, 32),
      ringMaterial
    );
    contactRing.rotation.x = -Math.PI / 2;
    contactRing.position.set(0, 0.008, 0);

    const contactDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.013, 18, 14),
      material
    );
    contactDot.position.set(0, 0.006, 0);

    // Sleek, proportional cylindrical shaft + sharp smooth cone arrowhead
    const shaftGeo = new THREE.CylinderGeometry(0.01, 0.01, 1, 24);
    shaftGeo.translate(0, 0.5, 0);
    const shaft = new THREE.Mesh(shaftGeo, material);
    shaft.castShadow = true;

    const headGeo = new THREE.ConeGeometry(0.03, ARROW_HEAD_LEN, 28);
    headGeo.translate(0, ARROW_HEAD_LEN * 0.5, 0);
    const head = new THREE.Mesh(headGeo, material);
    head.castShadow = true;

    group.add(contactRing);
    group.add(contactDot);
    group.add(shaft);
    group.add(head);
    this.scene.add(group);

    // Subtle vertical dashed drop-line from arrowhead tip to studio floor for instant 3D depth
    const dropGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.005, 0),
      new THREE.Vector3(0, 0.8, 0),
    ]);
    const dropMat = new THREE.LineDashedMaterial({
      color: 0x64748b,
      dashSize: 0.035,
      gapSize: 0.025,
      transparent: true,
      opacity: 0.55,
    });
    const dropLine = new THREE.Line(dropGeo, dropMat);
    dropLine.computeLineDistances();
    dropLine.visible = false;
    this.scene.add(dropLine);

    const floorDot = new THREE.Mesh(
      new THREE.CircleGeometry(0.016, 20),
      new THREE.MeshBasicMaterial({
        color: 0x64748b,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
      })
    );
    floorDot.rotation.x = -Math.PI / 2;
    floorDot.position.y = 0.0055;
    floorDot.visible = false;
    this.scene.add(floorDot);

    return { group, shaft, head, contactRing, contactDot, material, ringMaterial, dropLine, floorDot };
  }

  /**
   * Loads Unitree G1 STL meshes and constructs both the solid robot
   * and the translucent Counterfactual Ghost Twin sharing the same GPU geometries.
   */
  public async buildSceneFromSpecs(
    specs: GeomSpec[],
    onProgress?: (progress: StlLoadProgress) => void
  ): Promise<void> {
    for (const grp of this.bodyGroups.values()) {
      this.scene.remove(grp);
    }
    for (const grp of this.ghostBodyGroups.values()) {
      this.ghostRoot.remove(grp);
    }
    this.bodyGroups.clear();
    this.bodyGroupsByName.clear();
    this.ghostBodyGroups.clear();
    this.robotPickMeshes = [];

    // Preload unique STL meshes once with aggregate byte and file progress tracking
    const uniqueMeshUrls = Array.from(
      new Set(
        specs
          .filter((s) => s.type === 'mesh' && Boolean(s.meshFile))
          .map((s) => s.meshFile as string)
      )
    );
    if (uniqueMeshUrls.length > 0) {
      const fileBytes = new Map<string, { loaded: number; total: number }>();
      let completedFiles = 0;
      const emitProgress = () => {
        if (!onProgress) return;
        let loadedBytes = 0;
        let totalBytes = 0;
        for (const entry of fileBytes.values()) {
          loadedBytes += entry.loaded;
          totalBytes += entry.total;
        }
        onProgress({
          loadedBytes,
          totalBytes,
          completedFiles,
          totalFiles: uniqueMeshUrls.length,
        });
      };

      emitProgress();
      await Promise.all(
        uniqueMeshUrls.map(async (url) => {
          fileBytes.set(url, { loaded: 0, total: 0 });
          try {
            await loadStlGeometryCached(url, (loaded, total) => {
              const prev = fileBytes.get(url);
              fileBytes.set(url, {
                loaded,
                total: total > 0 ? total : prev?.total ?? 0,
              });
              emitProgress();
            });
          } catch {
            // Individual mesh fallback handled inside buildBodyAssembly
          } finally {
            completedFiles += 1;
            emitProgress();
          }
        })
      );
    }

    const specsByBody = new Map<number, GeomSpec[]>();
    for (const spec of specs) {
      if (spec.type === 'plane') continue;
      const list = specsByBody.get(spec.bodyId);
      if (list) {
        list.push(spec);
      } else {
        specsByBody.set(spec.bodyId, [spec]);
      }
    }

    await Promise.all(
      Array.from(specsByBody.entries()).map(async ([bodyId, bodySpecs]) => {
        const first = bodySpecs[0];
        const bodyName = first.bodyName;

        // Primary solid body
        const group = new THREE.Group();
        group.name = bodyName;
        const assembly = await buildBodyAssembly(bodySpecs, this.robotMaterials, false);
        group.add(assembly);
        this.scene.add(group);
        this.bodyGroups.set(bodyId, group);
        this.bodyGroupsByName.set(bodyName, group);

        if (!first.isProjectile) {
          assembly.traverse((obj) => {
            if (obj instanceof THREE.Mesh) {
              const partName =
                typeof obj.userData.partName === 'string' && obj.userData.partName
                  ? obj.userData.partName
                  : bodyName;
              obj.userData.bodyName = partName;
              this.robotPickMeshes.push(obj);
            }
          });

          // Counterfactual Ghost Twin body reusing cached STL BufferGeometry
          const ghostGroup = new THREE.Group();
          ghostGroup.name = `ghost_${bodyName}`;
          const ghostAssembly = await buildBodyAssembly(bodySpecs, this.robotMaterials, true);
          ghostGroup.add(ghostAssembly);
          this.ghostRoot.add(ghostGroup);
          this.ghostBodyGroups.set(bodyId, ghostGroup);
        }
      })
    );
  }

  public updateFromSnapshot(snapshot: SimSnapshot, dtSec: number): void {
    if (this.disposed) return;

    // 1. Sync solid G1 body transforms from MuJoCo
    for (let i = 0; i < snapshot.bodies.length; i++) {
      const body = snapshot.bodies[i];
      const group = this.bodyGroups.get(body.id);
      if (!group) continue;
      group.visible = body.active;
      if (body.active) {
        group.position.set(body.position[0], body.position[1], body.position[2]);
        group.quaternion.set(
          body.quaternion[0],
          body.quaternion[1],
          body.quaternion[2],
          body.quaternion[3]
        );
      }
    }

    // 2. Sync Counterfactual Ghost Twin transforms
    const ghost = snapshot.ghost;
    if (ghost && ghost.active) {
      this.ghostRoot.visible = true;
      for (let i = 0; i < ghost.bodies.length; i++) {
        const gBody = ghost.bodies[i];
        const gGroup = this.ghostBodyGroups.get(gBody.id);
        if (!gGroup) continue;
        gGroup.visible = gBody.active;
        if (gBody.active) {
          gGroup.position.set(gBody.position[0], gBody.position[1], gBody.position[2]);
          gGroup.quaternion.set(
            gBody.quaternion[0],
            gBody.quaternion[1],
            gBody.quaternion[2],
            gBody.quaternion[3]
          );
        }
      }
      this.ghostFloorRing.visible = true;
      this.ghostFloorRing.position.set(
        ghost.capturePoint.comXZ[0],
        0.004,
        ghost.capturePoint.comXZ[1]
      );
    } else {
      this.ghostRoot.visible = false;
      this.ghostFloorRing.visible = false;
    }

    // 3. Track pelvis/torso position for shadow frustum centering and camera follow
    const [tx, ty, tz] = snapshot.torsoPosition;
    this.latestTorsoPos.set(tx, ty, tz);

    this.keyLight.target.position.set(tx, 0, tz);
    this.keyLight.position.set(tx + 3.8, 6.8, tz + 4.2);

    if (!this.cameraLocked) {
      const targetLerp = Math.min(1, dtSec * 3.5);
      const prevX = this.controls.target.x;
      const prevZ = this.controls.target.z;
      const nextX = THREE.MathUtils.lerp(prevX, tx, targetLerp);
      const nextZ = THREE.MathUtils.lerp(prevZ, tz, targetLerp);
      const dx = nextX - prevX;
      const dz = nextZ - prevZ;
      this.controls.target.x = nextX;
      this.controls.target.z = nextZ;
      this.camera.position.x += dx;
      this.camera.position.z += dz;
    }

    // Re-center floor and grid on the robot snapped to a 1.0 m grid-cell multiple
    const snapX = Math.round(tx);
    const snapZ = Math.round(tz);
    this.floorMesh.position.set(snapX, 0, snapZ);
    this.gridMesh.position.set(snapX, 0.0015, snapZ);
    this.gridShader.uniforms.uCenter.value.set(tx, tz);

    // 4. Update 3D floor telemetry (Support polygon, CoM, Capture Point)
    this.updateFloorTelemetry(snapshot.capturePoint, snapshot.hasFallen);

    // 5. Update Force & Torque X-Ray overlay if enabled
    if (this.xrayEnabled) {
      this.updateGrfArrow(this.grfLeftRig, snapshot.grfLeft);
      this.updateGrfArrow(this.grfRightRig, snapshot.grfRight);
      this.updateTorqueHalos(snapshot.jointTorques);
      this.updateRibbon(
        this.comRibbon,
        snapshot.comTrail,
        0.018,
        COLOR_COM_TRAIL_START,
        COLOR_COM_TRAIL_END,
        0.72
      );
      this.updateRibbon(
        this.cpRibbon,
        snapshot.captureTrail,
        0.014,
        COLOR_CP_TRAIL_START,
        COLOR_CP_TRAIL_END,
        0.78
      );
    }

    // 6. Update 3D force arrow if dragging OR if an active shove pulse is firing
    if (!this.isDraggingShove) {
      if (snapshot.activeShove && snapshot.activeShove.remainingSec > 0) {
        this.tmpVecA.set(
          snapshot.activeShove.origin[0],
          snapshot.activeShove.origin[1],
          snapshot.activeShove.origin[2]
        );
        this.tmpVecB.set(
          snapshot.activeShove.forceN[0],
          snapshot.activeShove.forceN[1],
          snapshot.activeShove.forceN[2]
        );
        this.renderForceArrow(this.tmpVecA, this.tmpVecB);
      } else {
        this.hideForceArrow();
      }
    }

    // 7. Update expanding shockwaves
    this.updateShockwaves(dtSec);

    if (!this.cameraLocked) {
      this.controls.update();
    }
    this.renderer.render(this.scene, this.camera);
  }

  public setFixedCamera(pos: Vec3, target: Vec3): void {
    this.cameraLocked = true;
    this.controls.enableDamping = false;
    this.controls.enabled = false;
    this.camera.clearViewOffset();
    this.camera.position.set(pos[0], pos[1], pos[2]);
    this.controls.target.set(target[0], target[1], target[2]);
    this.camera.lookAt(target[0], target[1], target[2]);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld(true);
    this.renderer.render(this.scene, this.camera);
  }

  public projectWorldPoint(pos: Vec3): Vec3 {
    this.tmpVecA.set(pos[0], pos[1], pos[2]).project(this.camera);
    return [this.tmpVecA.x, this.tmpVecA.y, this.tmpVecA.z];
  }

  private updateGrfArrow(rig: GrfArrowRig, grf: FootGrfTelemetry): void {
    if (!grf.inContact || grf.magnitudeN < 12) {
      rig.group.visible = false;
      return;
    }

    rig.group.visible = true;
    rig.group.position.set(grf.origin[0], Math.max(grf.origin[1], 0.008), grf.origin[2]);

    this.tmpVecA.set(grf.forceN[0], grf.forceN[1], grf.forceN[2]);
    const mag = this.tmpVecA.length();
    if (mag < 1e-3) {
      rig.group.visible = false;
      return;
    }

    this.tmpVecA.divideScalar(mag);
    const totalLen = THREE.MathUtils.clamp(mag * 0.001 + 0.06, 0.08, 0.52);
    const shaftLen = Math.max(0.025, totalLen - 0.068);

    // Orient shaft & head along force vector, keep footDisk flat on floor
    rig.shaft.quaternion.setFromUnitVectors(UP_AXIS, this.tmpVecA);
    rig.shaft.scale.set(1, shaftLen, 1);

    rig.head.quaternion.copy(rig.shaft.quaternion);
    rig.head.position.copy(this.tmpVecA).multiplyScalar(shaftLen);

    const diskScale = THREE.MathUtils.clamp(0.75 + (mag / 400) * 0.65, 0.75, 1.55);
    rig.footDisk.scale.setScalar(diskScale);
  }

  private updateTorqueHalos(torques: JointTorqueTelemetry[]): void {
    for (let i = 0; i < torques.length; i++) {
      const jt = torques[i];
      const bodyGrp = this.bodyGroupsByName.get(jt.bodyName);
      if (!bodyGrp || !bodyGrp.visible) continue;

      let entry = this.torqueHalos.get(jt.jointName);
      if (!entry) {
        const mat = new THREE.MeshBasicMaterial({
          color: 0x64748b,
          transparent: true,
          opacity: 0.4,
          depthWrite: false,
        });
        const mesh = new THREE.Mesh(this.torqueHaloGeo, mat);
        mesh.renderOrder = 3;
        this.xrayRoot.add(mesh);
        entry = { mesh, material: mat };
        this.torqueHalos.set(jt.jointName, entry);
      }

      const u = THREE.MathUtils.clamp(jt.utilization, 0, 1);
      entry.mesh.visible = u > 0.04;
      if (!entry.mesh.visible) continue;

      entry.mesh.position.copy(bodyGrp.position);
      entry.mesh.lookAt(this.camera.position);

      const scale = 0.72 + u * 0.72;
      entry.mesh.scale.setScalar(scale);

      if (u < 0.5) {
        this.tmpColor.lerpColors(COLOR_SLATE, COLOR_AMBER, u / 0.5);
      } else {
        this.tmpColor.lerpColors(COLOR_AMBER, COLOR_CRIMSON, (u - 0.5) / 0.5);
      }
      entry.material.color.copy(this.tmpColor);
      entry.material.opacity = 0.22 + u * 0.68;
    }
  }

  private updateRibbon(
    rig: RibbonRig,
    points: Vec3[],
    halfWidth: number,
    startColor: THREE.Color,
    endColor: THREE.Color,
    maxAlpha: number
  ): void {
    const count = Math.min(points.length, rig.maxPoints);
    if (count < 2) {
      rig.geometry.setDrawRange(0, 0);
      return;
    }

    const pos = rig.positions;
    const col = rig.colors;
    let vIdx = 0;
    let cIdx = 0;

    for (let i = 0; i < count - 1; i++) {
      const p0 = points[i];
      const p1 = points[i + 1];

      const t0 = i / (count - 1);
      const t1 = (i + 1) / (count - 1);

      // Compute perpendicular horizontal normal in XZ plane for flat ribbon width
      const dx = p1[0] - p0[0];
      const dz = p1[2] - p0[2];
      const segLen = Math.hypot(dx, dz);
      let nx = 0;
      let nz = 1;
      if (segLen > 1e-4) {
        nx = -dz / segLen;
        nz = dx / segLen;
      }

      const w0 = halfWidth * (0.25 + 0.75 * t0);
      const w1 = halfWidth * (0.25 + 0.75 * t1);

      const ax = p0[0] + nx * w0;
      const ay = p0[1];
      const az = p0[2] + nz * w0;

      const bx = p0[0] - nx * w0;
      const by = p0[1];
      const bz = p0[2] - nz * w0;

      const cx = p1[0] + nx * w1;
      const cy = p1[1];
      const cz = p1[2] + nz * w1;

      const ex = p1[0] - nx * w1;
      const ey = p1[1];
      const ez = p1[2] - nz * w1;

      // Tri 1: A, B, C
      pos[vIdx++] = ax;
      pos[vIdx++] = ay;
      pos[vIdx++] = az;
      pos[vIdx++] = bx;
      pos[vIdx++] = by;
      pos[vIdx++] = bz;
      pos[vIdx++] = cx;
      pos[vIdx++] = cy;
      pos[vIdx++] = cz;

      // Tri 2: B, E, C
      pos[vIdx++] = bx;
      pos[vIdx++] = by;
      pos[vIdx++] = bz;
      pos[vIdx++] = ex;
      pos[vIdx++] = ey;
      pos[vIdx++] = ez;
      pos[vIdx++] = cx;
      pos[vIdx++] = cy;
      pos[vIdx++] = cz;

      const r0 = THREE.MathUtils.lerp(startColor.r, endColor.r, t0);
      const g0 = THREE.MathUtils.lerp(startColor.g, endColor.g, t0);
      const b0 = THREE.MathUtils.lerp(startColor.b, endColor.b, t0);
      const a0 = t0 * t0 * maxAlpha;

      const r1 = THREE.MathUtils.lerp(startColor.r, endColor.r, t1);
      const g1 = THREE.MathUtils.lerp(startColor.g, endColor.g, t1);
      const b1 = THREE.MathUtils.lerp(startColor.b, endColor.b, t1);
      const a1 = t1 * t1 * maxAlpha;

      // Colors for A, B, C, B, E, C
      col[cIdx++] = r0;
      col[cIdx++] = g0;
      col[cIdx++] = b0;
      col[cIdx++] = a0;
      col[cIdx++] = r0;
      col[cIdx++] = g0;
      col[cIdx++] = b0;
      col[cIdx++] = a0;
      col[cIdx++] = r1;
      col[cIdx++] = g1;
      col[cIdx++] = b1;
      col[cIdx++] = a1;

      col[cIdx++] = r0;
      col[cIdx++] = g0;
      col[cIdx++] = b0;
      col[cIdx++] = a0;
      col[cIdx++] = r1;
      col[cIdx++] = g1;
      col[cIdx++] = b1;
      col[cIdx++] = a1;
      col[cIdx++] = r1;
      col[cIdx++] = g1;
      col[cIdx++] = b1;
      col[cIdx++] = a1;
    }

    (rig.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (rig.geometry.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    rig.geometry.setDrawRange(0, (count - 1) * 6);
  }

  private updateFloorTelemetry(cp: CapturePointState, hasFallen = false): void {
    if (hasFallen) {
      this.supportPolyFill.visible = false;
      this.supportPolyLine.visible = false;
      this.comRing.visible = false;
      this.comDropLine.visible = false;
      this.cpMarker.visible = false;
      this.cpHalo.visible = false;
      this.cpLinkLine.visible = false;
      return;
    }

    this.comRing.visible = true;
    this.comDropLine.visible = true;
    this.cpMarker.visible = true;
    this.cpHalo.visible = true;
    this.cpLinkLine.visible = true;

    const [cx, cz] = cp.comXZ;
    const [xix, xiz] = cp.capturePointXZ;
    const isStable = cp.stabilityMarginM >= 0;
    const isWarning = cp.stabilityMarginM >= -0.04 && cp.stabilityMarginM < 0.025;

    const statusColor = !isStable ? 0xdc2626 : isWarning ? 0xd97706 : 0x059669;
    const lineColor = !isStable ? 0xb91c1c : isWarning ? 0xb45309 : 0x047857;

    this.comRing.position.set(cx, 0.0055, cz);
    const dropPos = this.comDropLine.geometry.attributes.position as THREE.BufferAttribute;
    dropPos.setXYZ(0, cx, 0.0055, cz);
    dropPos.setXYZ(1, cx, Math.max(cp.comHeight, 0.05), cz);
    dropPos.needsUpdate = true;

    this.cpMarker.position.set(xix, 0.007, xiz);
    this.cpHalo.position.set(xix, 0.0065, xiz);
    (this.cpMarker.material as THREE.MeshBasicMaterial).color.setHex(statusColor);
    (this.cpHalo.material as THREE.MeshBasicMaterial).color.setHex(statusColor);

    const linkPos = this.cpLinkLine.geometry.attributes.position as THREE.BufferAttribute;
    linkPos.setXYZ(0, cx, 0.006, cz);
    linkPos.setXYZ(1, xix, 0.006, xiz);
    linkPos.needsUpdate = true;

    const poly = cp.supportPolygonXZ;
    const n = Math.min(poly.length, MAX_POLY_VERTS);
    if (n >= 3) {
      this.supportPolyFill.visible = true;
      this.supportPolyLine.visible = true;

      for (let i = 0; i < n; i++) {
        this.supportPolyLinePos[i * 3] = poly[i][0];
        this.supportPolyLinePos[i * 3 + 1] = 0;
        this.supportPolyLinePos[i * 3 + 2] = poly[i][1];
      }
      (this.supportPolyLine.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      this.supportPolyLine.geometry.setDrawRange(0, n);

      let triIdx = 0;
      const x0 = poly[0][0];
      const z0 = poly[0][1];
      for (let i = 1; i < n - 1; i++) {
        this.supportPolyFillPos[triIdx++] = x0;
        this.supportPolyFillPos[triIdx++] = 0;
        this.supportPolyFillPos[triIdx++] = z0;

        this.supportPolyFillPos[triIdx++] = poly[i][0];
        this.supportPolyFillPos[triIdx++] = 0;
        this.supportPolyFillPos[triIdx++] = poly[i][1];

        this.supportPolyFillPos[triIdx++] = poly[i + 1][0];
        this.supportPolyFillPos[triIdx++] = 0;
        this.supportPolyFillPos[triIdx++] = poly[i + 1][1];
      }
      (this.supportPolyFill.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      this.supportPolyFill.geometry.setDrawRange(0, (n - 2) * 3);

      (this.supportPolyFill.material as THREE.MeshBasicMaterial).color.setHex(statusColor);
      (this.supportPolyLine.material as THREE.LineBasicMaterial).color.setHex(lineColor);
    } else {
      this.supportPolyFill.visible = false;
      this.supportPolyLine.visible = false;
    }
  }

  private hideForceArrow(): void {
    this.arrowGroup.visible = false;
    this.arrowDropLine.visible = false;
    this.arrowFloorDot.visible = false;
  }

  private renderForceArrow(origin: THREE.Vector3, forceN: THREE.Vector3): void {
    const mag = forceN.length();
    if (mag < 12) {
      this.hideForceArrow();
      return;
    }

    this.tmpVecC.copy(forceN).divideScalar(mag);
    const totalLen = THREE.MathUtils.clamp(
      ARROW_MIN_LEN + (mag / MAX_SHOVE_FORCE_N) * (ARROW_MAX_LEN - ARROW_MIN_LEN),
      ARROW_MIN_LEN,
      ARROW_MAX_LEN
    );
    const shaftStart = 0.01;
    const shaftLen = Math.max(0.14, totalLen - ARROW_HEAD_LEN - shaftStart);

    this.arrowGroup.visible = true;
    this.arrowGroup.position.copy(origin);
    this.arrowGroup.quaternion.setFromUnitVectors(UP_AXIS, this.tmpVecC);

    this.arrowContactRing.visible = true;
    this.arrowContactDot.visible = true;
    this.arrowShaft.position.set(0, shaftStart, 0);
    this.arrowShaft.scale.set(1, shaftLen, 1);
    this.arrowHead.position.set(0, shaftStart + shaftLen, 0);

    const t = THREE.MathUtils.clamp(mag / MAX_SHOVE_FORCE_N, 0, 1);
    if (t < 0.55) {
      this.tmpColor.lerpColors(COLOR_AMBER, COLOR_ORANGE, t / 0.55);
    } else {
      this.tmpColor.lerpColors(COLOR_ORANGE, COLOR_CRIMSON, (t - 0.55) / 0.45);
    }
    this.arrowMaterial.color.copy(this.tmpColor);
    this.arrowMaterial.emissive.copy(this.tmpColor);
    this.arrowRingMaterial.color.copy(this.tmpColor);

    // Update subtle vertical dashed drop-line from arrowhead tip down to studio floor
    const tipX = origin.x + this.tmpVecC.x * totalLen;
    const tipY = origin.y + this.tmpVecC.y * totalLen;
    const tipZ = origin.z + this.tmpVecC.z * totalLen;

    if (tipY > 0.04) {
      const dropPos = this.arrowDropLine.geometry.attributes.position as THREE.BufferAttribute;
      dropPos.setXYZ(0, tipX, 0.005, tipZ);
      dropPos.setXYZ(1, tipX, tipY, tipZ);
      dropPos.needsUpdate = true;
      this.arrowDropLine.computeLineDistances();
      this.arrowDropLine.visible = true;

      this.arrowFloorDot.position.set(tipX, 0.0055, tipZ);
      this.arrowFloorDot.visible = true;
    } else {
      this.arrowDropLine.visible = false;
      this.arrowFloorDot.visible = false;
    }
  }

  public spawnShockwave(origin: Vec3, highIntensity = false): void {
    const geo = new THREE.RingGeometry(0.055, 0.082, 36);
    const mat = new THREE.MeshBasicMaterial({
      color: highIntensity ? 0xdc2626 : 0xea580c,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.62,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(origin[0], origin[1], origin[2]);
    mesh.lookAt(this.camera.position);
    this.scene.add(mesh);

    this.shockwaves.push({
      mesh,
      material: mat,
      age: 0,
      duration: 0.36,
    });
  }

  private updateShockwaves(dtSec: number): void {
    for (let i = this.shockwaves.length - 1; i >= 0; i--) {
      const sw = this.shockwaves[i];
      sw.age += dtSec;
      const t = sw.age / sw.duration;
      if (t >= 1) {
        this.scene.remove(sw.mesh);
        sw.mesh.geometry.dispose();
        sw.material.dispose();
        this.shockwaves.splice(i, 1);
        continue;
      }
      const scale = 1 + t * 4.4;
      sw.mesh.scale.setScalar(scale);
      sw.mesh.lookAt(this.camera.position);
      sw.material.opacity = (1 - t) * (1 - t) * 0.62;
    }
  }

  private updatePointerNdc(event: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  }

  private hitTestRobot(event: PointerEvent): RobotHitResult | null {
    this.updatePointerNdc(event);
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const meshHits = this.raycaster.intersectObjects(this.robotPickMeshes, false);
    if (meshHits.length === 0) return null;

    const closest = meshHits[0];
    const bodyName =
      typeof closest.object.userData.bodyName === 'string'
        ? closest.object.userData.bodyName
        : 'torso_link';
    return {
      point: closest.point.clone(),
      bodyName,
    };
  }

  private bindPointerEvents(): void {
    const dom = this.renderer.domElement;

    const onPointerDown = (event: PointerEvent) => {
      if (event.button !== 0) return;
      const hit = this.hitTestRobot(event);
      if (!hit) return;

      this.isDraggingShove = true;
      this.controls.enabled = false;
      this.dragOrigin.copy(hit.point);
      this.dragBodyName = hit.bodyName;
      this.dragBodyLabel = formatBodyPartLabel(hit.bodyName);
      this.dragPlane.set(UP_AXIS, -this.dragOrigin.y);
      this.currentForceVec.set(0, 0, 0);
      dom.setPointerCapture(event.pointerId);
    };

    const onPointerMove = (event: PointerEvent) => {
      if (!this.isDraggingShove) {
        const hovering = this.hitTestRobot(event) !== null;
        if (hovering !== this.isHoveringTorso) {
          this.isHoveringTorso = hovering;
          this.callbacks.onTorsoHoverChange(hovering);
        }
        return;
      }

      this.updatePointerNdc(event);
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      if (!this.raycaster.ray.intersectPlane(this.dragPlane, this.tmpVecD)) return;

      this.tmpVecD.sub(this.dragOrigin);
      this.tmpVecD.y = 0;
      const dist = this.tmpVecD.length();
      const forceMag = Math.min(dist * FORCE_PER_METER_DRAG, MAX_SHOVE_FORCE_N);

      if (dist > 0.02) {
        this.currentForceVec.copy(this.tmpVecD).divideScalar(dist).multiplyScalar(forceMag);
      } else {
        this.currentForceVec.set(0, 0, 0);
      }

      this.renderForceArrow(this.dragOrigin, this.currentForceVec);

      const tipWorld = this.tmpVecD.copy(this.dragOrigin);
      if (forceMag >= 12) {
        const visualLen = THREE.MathUtils.clamp(
          ARROW_MIN_LEN + (forceMag / MAX_SHOVE_FORCE_N) * (ARROW_MAX_LEN - ARROW_MIN_LEN),
          ARROW_MIN_LEN,
          ARROW_MAX_LEN
        );
        tipWorld.addScaledVector(
          this.tmpVecC.copy(this.currentForceVec).divideScalar(forceMag),
          visualLen
        );
      }
      tipWorld.project(this.camera);

      const rect = dom.getBoundingClientRect();
      const screenX = ((tipWorld.x + 1) * 0.5) * rect.width;
      const screenY = ((-tipWorld.y + 1) * 0.5) * rect.height;

      this.callbacks.onShoveDragChange({
        active: true,
        screenX,
        screenY,
        forceMagnitudeN: forceMag,
        impulseNs: forceMag * SHOVE_PULSE_DURATION_SEC,
        bodyName: this.dragBodyName,
        bodyLabel: this.dragBodyLabel,
      });
    };

    const finishDrag = (event: PointerEvent) => {
      if (!this.isDraggingShove) return;
      this.isDraggingShove = false;
      this.controls.enabled = true;
      if (dom.hasPointerCapture(event.pointerId)) {
        dom.releasePointerCapture(event.pointerId);
      }

      const mag = this.currentForceVec.length();
      if (mag >= 15) {
        const forceTuple: Vec3 = [
          this.currentForceVec.x,
          this.currentForceVec.y,
          this.currentForceVec.z,
        ];
        const hitPointTuple: Vec3 = [
          this.dragOrigin.x,
          this.dragOrigin.y,
          this.dragOrigin.z,
        ];
        this.callbacks.onShoveRelease(
          forceTuple,
          SHOVE_PULSE_DURATION_SEC,
          this.dragBodyName,
          hitPointTuple
        );
        this.spawnShockwave(hitPointTuple, mag >= 220);
      }

      this.hideForceArrow();
      this.callbacks.onShoveDragChange({
        active: false,
        screenX: 0,
        screenY: 0,
        forceMagnitudeN: 0,
        impulseNs: 0,
        bodyName: 'torso_link',
        bodyLabel: 'Chest',
      });
    };

    dom.addEventListener('pointerdown', onPointerDown);
    dom.addEventListener('pointermove', onPointerMove);
    dom.addEventListener('pointerup', finishDrag);
    dom.addEventListener('pointercancel', finishDrag);
  }

  private applyStudioViewOffset(width: number, height: number): void {
    if (!this.cameraLocked && width >= 960) {
      this.camera.setViewOffset(width, height, Math.round(width * 0.085), 0, width, height);
    } else if (!this.cameraLocked && width <= 600) {
      this.camera.setViewOffset(width, height, 0, Math.round(height * 0.14), width, height);
    } else {
      this.camera.clearViewOffset();
    }
  }

  private handleResize(): void {
    if (this.disposed) return;
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = width / height;
    this.applyStudioViewOffset(width, height);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  public dispose(): void {
    this.disposed = true;
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.envRenderTarget.dispose();
    this.pmremGenerator.dispose();
    this.torqueHaloGeo.dispose();
    for (const entry of this.torqueHalos.values()) {
      entry.material.dispose();
    }
    this.torqueHalos.clear();
    disposeRobotMaterials(this.robotMaterials);
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
