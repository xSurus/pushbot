import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createPushBotEngine } from './sim';
import type {
  BasinSweepProgress,
  BasinSweepResult,
  IPushBotEngine,
  SimParams,
  SimSnapshot,
  Vec3,
  VelocityCommand,
} from './types/sim';
import { PushBotStage, type ShoveDragPreview } from './scene/PushBotStage';
import type { StlLoadProgress } from './scene/robotBuilder';
import { HeaderHud } from './ui/HeaderHud';
import { ControlDock } from './ui/ControlDock';
import { BasinSweepModal } from './ui/BasinSweepModal';
import {
  ThesisContextModal,
  type CustomPolicySlotState,
} from './ui/ThesisContextModal';

const DEFAULT_PARAMS: SimParams = {
  policyId: 'g1_rl_locomotion',
  controlLatencyMs: 0,
  floorFriction: 1.0,
  actuatorStrength: 1.0,
  sensorNoiseStd: 0.0,
  velocityCommand: { vx: 0.45, vy: 0.0, vyaw: 0.0 },
  counterfactualPreset: 'off',
  paused: false,
};

export const App: React.FC = () => {
  const canvasHostRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<IPushBotEngine | null>(null);
  const stageRef = useRef<PushBotStage | null>(null);

  const [loading, setLoading] = useState(true);
  const [loadingStage, setLoadingStage] = useState<'engine' | 'meshes'>('engine');
  const [meshProgress, setMeshProgress] = useState<StlLoadProgress | null>(null);
  const [initError, setInitError] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<SimSnapshot | null>(null);
  const [params, setParams] = useState<SimParams>(DEFAULT_PARAMS);
  const [cubeTarget, setCubeTarget] = useState<'torso' | 'knees'>('torso');
  const [xrayEnabled, setXrayEnabled] = useState(false);

  const [hoveringTorso, setHoveringTorso] = useState(false);
  const [shovePreview, setShovePreview] = useState<ShoveDragPreview>({
    active: false,
    screenX: 0,
    screenY: 0,
    forceMagnitudeN: 0,
    impulseNs: 0,
    bodyName: 'torso_link',
    bodyLabel: 'Chest',
  });

  // Thesis context & custom ONNX policy state
  const [thesisOpen, setThesisOpen] = useState(false);
  const [customPolicies, setCustomPolicies] = useState<CustomPolicySlotState>({
    primaryLabel: null,
    ghostLabel: null,
  });

  // Track perturbation timestamp and ghost fall elapsed seconds for comparison pill
  const perturbSimTimeRef = useRef<number | null>(null);
  const ghostFallElapsedRef = useRef<number | null>(null);
  const [ghostFallElapsedSec, setGhostFallElapsedSec] = useState<number | null>(null);

  // Push survival map modal state
  const [basinOpen, setBasinOpen] = useState(false);
  const [basinRunning, setBasinRunning] = useState(false);
  const [basinProgress, setBasinProgress] = useState<BasinSweepProgress | null>(null);
  const [basinResult, setBasinResult] = useState<BasinSweepResult | null>(null);

  const isCaptureMode =
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('capture') === '1';

  const basinRunningRef = useRef(false);
  basinRunningRef.current = basinRunning;
  const capturePausedRef = useRef(false);
  const stepPromiseRef = useRef<Promise<void> | null>(null);

  const cubeTargetRef = useRef(cubeTarget);
  cubeTargetRef.current = cubeTarget;

  const paramsRef = useRef(params);
  paramsRef.current = params;

  const markPerturbationStart = useCallback(() => {
    const snap = engineRef.current?.getSnapshot();
    perturbSimTimeRef.current = snap ? snap.simTime : 0;
    ghostFallElapsedRef.current = null;
    setGhostFallElapsedSec(null);
  }, []);

  const handleShoveRelease = useCallback(
    (
      forceN: Vec3,
      durationSec: number,
      targetBodyName?: string,
      hitPointWorld?: Vec3
    ) => {
      markPerturbationStart();
      engineRef.current?.applyShove(forceN, durationSec, targetBodyName, hitPointWorld);
    },
    [markPerturbationStart]
  );

  const handleUploadCustomPolicy = useCallback(
    async (label: string, buffer: ArrayBuffer, target: 'primary' | 'ghost') => {
      const engine = engineRef.current;
      if (!engine) {
        throw new Error('Simulation engine is not initialized yet.');
      }
      const info = await engine.loadCustomPolicy(label, buffer, target);
      setCustomPolicies((prev) => ({
        ...prev,
        primaryLabel: target === 'primary' ? info.label : prev.primaryLabel,
        ghostLabel: target === 'ghost' ? info.label : prev.ghostLabel,
      }));
      const snap = engine.getSnapshot();
      setSnapshot(snap);
    },
    []
  );

  const handleResetDefaultPolicies = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    engine.resetToDefaultPolicy('both');
    setCustomPolicies({ primaryLabel: null, ghostLabel: null });
    setSnapshot(engine.getSnapshot());
  }, []);

  const handleParamsChange = useCallback((partial: Partial<SimParams>) => {
    setParams((prev) => {
      const next = { ...prev, ...partial };
      engineRef.current?.updateParams(partial);
      return next;
    });
    if (partial.counterfactualPreset === 'off') {
      perturbSimTimeRef.current = null;
      ghostFallElapsedRef.current = null;
      setGhostFallElapsedSec(null);
    }
  }, []);

  const handleVelocityCommandChange = useCallback((cmd: VelocityCommand) => {
    setParams((prev) => ({ ...prev, velocityCommand: cmd }));
    engineRef.current?.setVelocityCommand(cmd.vx, cmd.vy, cmd.vyaw);
  }, []);

  const handleToggleXray = useCallback(() => {
    setXrayEnabled((prev) => {
      const next = !prev;
      stageRef.current?.setXrayEnabled(next);
      return next;
    });
  }, []);

  const handleThrowCube = useCallback(() => {
    markPerturbationStart();
    engineRef.current?.throwCube(cubeTargetRef.current);
  }, [markPerturbationStart]);

  const handleDemoPush = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine || basinRunningRef.current) return;

    // Pause live loop while stepping the exact 0.7 s pre-throw settle from scripts/record_linkedin.mjs
    capturePausedRef.current = true;
    try {
      if (stepPromiseRef.current) {
        await stepPromiseRef.current.catch(() => {});
      }
      engine.reset();
      const demoParams: Partial<SimParams> = {
        controlLatencyMs: 0,
        floorFriction: 1.0,
        actuatorStrength: 1.0,
        sensorNoiseStd: 0.0,
        counterfactualPreset: 'latency_36ms',
        paused: false,
      };
      engine.updateParams(demoParams);
      engine.setVelocityCommand(0, 0, 0);
      setParams((prev) => ({
        ...prev,
        ...demoParams,
        velocityCommand: { vx: 0, vy: 0, vyaw: 0 },
      }));
      setCubeTarget('torso');

      for (let i = 0; i < 42; i++) {
        await engine.stepFrame(1 / 60);
      }

      // Exact Beat 1 take from scripts/record_linkedin.mjs: slot 3, 11.5 m/s, 3.62 m spawnDist
      engine.throwCube('torso', 11.5, 3.62, 3);
      markPerturbationStart();
      const snap = engine.getSnapshot();
      setSnapshot(snap);
      stageRef.current?.updateFromSnapshot(snap, 1 / 60);
    } finally {
      capturePausedRef.current = false;
    }
  }, [markPerturbationStart]);

  const handleReset = useCallback(() => {
    perturbSimTimeRef.current = null;
    ghostFallElapsedRef.current = null;
    setGhostFallElapsedSec(null);
    engineRef.current?.reset();
    const snap = engineRef.current?.getSnapshot();
    if (snap) setSnapshot(snap);
  }, []);

  const handleTogglePause = useCallback(() => {
    setParams((prev) => {
      const paused = !prev.paused;
      engineRef.current?.updateParams({ paused });
      return { ...prev, paused };
    });
  }, []);

  const handleRunBasinSweep = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine || basinRunningRef.current) return;

    basinRunningRef.current = true;
    setBasinOpen(true);
    setBasinRunning(true);
    setBasinProgress(null);

    try {
      if (stepPromiseRef.current) {
        await stepPromiseRef.current.catch(() => {});
      }
      const res = await engine.runBasinSweep((prog) => {
        setBasinProgress(prog);
      });
      setBasinResult(res);
    } catch (err) {
      console.error('Push survival sweep failed:', err);
    } finally {
      basinRunningRef.current = false;
      setBasinRunning(false);
    }
  }, []);

  // Initialize Three.js stage, load real Unitree G1 STL meshes, and boot MuJoCo + ONNX engine
  useEffect(() => {
    const host = canvasHostRef.current;
    if (!host) return;

    let cancelled = false;
    let rafId = 0;

    const stage = new PushBotStage(host, {
      onShoveRelease: handleShoveRelease,
      onShoveDragChange: setShovePreview,
      onTorsoHoverChange: setHoveringTorso,
    });
    stageRef.current = stage;

    const engine = createPushBotEngine();
    engineRef.current = engine;

    const boot = async () => {
      try {
        setLoadingStage('engine');
        await engine.init();
        if (cancelled) return;

        engine.updateParams(DEFAULT_PARAMS);
        engine.setVelocityCommand(
          DEFAULT_PARAMS.velocityCommand.vx,
          DEFAULT_PARAMS.velocityCommand.vy,
          DEFAULT_PARAMS.velocityCommand.vyaw
        );

        const specs = engine.getGeomSpecs();
        setLoadingStage('meshes');
        await stage.buildSceneFromSpecs(specs, (progress) => {
          if (!cancelled) {
            setMeshProgress(progress);
          }
        });
        if (cancelled) return;

        const initialSnap = engine.getSnapshot();
        setSnapshot(initialSnap);
        setParams(initialSnap.params);
        stage.updateFromSnapshot(initialSnap, 0.016);
        if (isCaptureMode) {
          (window as unknown as Record<string, unknown>).__pushbot = {
            engine,
            stage,
            setPaused: (paused: boolean) => {
              capturePausedRef.current = paused;
            },
          };
        }
        setLoading(false);

        let lastTime = performance.now();
        let lastUiCommit = 0;
        let stepping = false;

        const loop = (now: number) => {
          if (cancelled) return;
          rafId = requestAnimationFrame(loop);

          if (capturePausedRef.current) return;

          const dtSec = Math.min((now - lastTime) / 1000, 0.05);
          lastTime = now;

          if (basinRunningRef.current) {
            stage.updateFromSnapshot(engine.getSnapshot(), dtSec);
            return;
          }

          if (stepping) return;
          stepping = true;

          const p = engine
            .stepFrame(dtSec)
            .then((snap) => {
              if (cancelled) return;
              stage.updateFromSnapshot(snap, dtSec);

              // Record elapsed time when ghost twin falls after perturbation
              if (
                snap.ghost?.active &&
                snap.ghost.hasFallen &&
                ghostFallElapsedRef.current === null
              ) {
                const startT = perturbSimTimeRef.current ?? snap.simTime;
                const elapsed = Math.max(0.05, snap.simTime - startT);
                ghostFallElapsedRef.current = elapsed;
                setGhostFallElapsedSec(elapsed);
              } else if (!snap.ghost?.active && ghostFallElapsedRef.current !== null) {
                ghostFallElapsedRef.current = null;
                setGhostFallElapsedSec(null);
              }

              // Throttle React HUD re-renders to ~25 Hz for locked 60 fps WebGL
              if (now - lastUiCommit >= 40) {
                lastUiCommit = now;
                setSnapshot(snap);
              }
            })
            .catch((err) => {
              console.error('Simulation step error:', err);
            })
            .finally(() => {
              stepping = false;
              if (stepPromiseRef.current === p) {
                stepPromiseRef.current = null;
              }
            });
          stepPromiseRef.current = p;
        };

        rafId = requestAnimationFrame(loop);
      } catch (err) {
        if (cancelled) return;
        const message =
          err instanceof Error ? err.message : 'Failed to initialize Unitree G1 engine.';
        setInitError(message);
        setLoading(false);
      }
    };

    boot();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      if (isCaptureMode) {
        delete (window as unknown as Record<string, unknown>).__pushbot;
      }
      stage.dispose();
      engine.dispose();
      stageRef.current = null;
      engineRef.current = null;
    };
  }, [handleShoveRelease, isCaptureMode]);

  // Global keyboard shortcuts (Space throw, R reset, P pause, X x-ray, W/A/S/D walk)
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) {
        return;
      }

      const key = event.key.toLowerCase();
      if (event.code === 'Space') {
        event.preventDefault();
        handleThrowCube();
      } else if (key === 'r') {
        handleReset();
      } else if (key === 'p') {
        handleTogglePause();
      } else if (key === 'x') {
        handleToggleXray();
      } else if (key === 'w') {
        const cur = paramsRef.current.velocityCommand;
        handleVelocityCommandChange({
          ...cur,
          vx: Math.min(1.0, Number((cur.vx + 0.15).toFixed(2))),
        });
      } else if (key === 's') {
        const cur = paramsRef.current.velocityCommand;
        handleVelocityCommandChange({
          ...cur,
          vx: Math.max(-0.4, Number((cur.vx - 0.15).toFixed(2))),
        });
      } else if (key === 'a') {
        const cur = paramsRef.current.velocityCommand;
        handleVelocityCommandChange({
          ...cur,
          vyaw: Math.min(0.7, Number((cur.vyaw + 0.2).toFixed(2))),
        });
      } else if (key === 'd') {
        const cur = paramsRef.current.velocityCommand;
        handleVelocityCommandChange({
          ...cur,
          vyaw: Math.max(-0.7, Number((cur.vyaw - 0.2).toFixed(2))),
        });
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    handleThrowCube,
    handleReset,
    handleTogglePause,
    handleToggleXray,
    handleVelocityCommandChange,
  ]);

  const stageHostClass = [
    'stage-canvas-host',
    shovePreview.active ? 'is-dragging-shove' : '',
    !shovePreview.active && hoveringTorso ? 'is-hovering-torso' : '',
  ]
    .filter(Boolean)
    .join(' ');

  const ghostActive = Boolean(snapshot?.ghost?.active);
  const ghost = snapshot?.ghost ?? null;
  const isWalking = Math.abs(params.velocityCommand.vx) > 0.05;

  return (
    <div className="pushbot-app">
      <div ref={canvasHostRef} className={stageHostClass} />

      {!isCaptureMode && (
        <>
          <HeaderHud
            snapshot={snapshot}
            onOpenThesisContext={() => setThesisOpen(true)}
          />

          {/* Counterfactual Ghost Twin live comparison pill */}
          {ghostActive && ghost && snapshot && (
            <div className="ghost-compare-pill" role="status">
              <span className="ghost-compare-side">
                <span className={`compare-dot ${snapshot.hasFallen ? 'fallen' : 'nominal'}`} />
                <span className="tabular">
                  Nominal:{' '}
                  {snapshot.hasFallen
                    ? `Fallen (${(snapshot.fallTiltDeg ?? snapshot.torsoTiltDeg).toFixed(0)}\u00b0)`
                    : isWalking
                      ? 'Stepping \u00b7 Upright'
                      : 'Balancing \u00b7 Upright'}
                </span>
              </span>

              <span className="compare-vs">vs</span>

              <span className="ghost-compare-side">
                <span className={`compare-dot ${ghost.hasFallen ? 'fallen' : 'ghost'}`} />
                <span className="tabular">
                  Ghost ({ghost.isCustomPolicy ? ghost.policyLabel : ghost.label}):{' '}
                  {ghost.hasFallen
                    ? ghostFallElapsedSec !== null
                      ? `Fallen at ${ghostFallElapsedSec.toFixed(2)} s`
                      : 'Fallen'
                    : `Upright (${ghost.torsoTiltDeg.toFixed(0)}\u00b0)`}
                </span>
              </span>

              {(snapshot.hasFallen || ghost.hasFallen) && (
                <button type="button" className="pill-reset-btn" onClick={handleReset}>
                  Reset (R)
                </button>
              )}
            </div>
          )}

          {/* Standard fallen banner when Ghost Twin is not active */}
          {!ghostActive && snapshot?.hasFallen && (
            <div className="fallen-banner" role="status">
              <span className="fallen-banner-dot" />
              <span className="tabular">
                Robot fell &middot; {(snapshot.fallTiltDeg ?? snapshot.torsoTiltDeg).toFixed(1)}&deg; tilt
              </span>
              <button type="button" onClick={handleReset}>
                Reset (R)
              </button>
            </div>
          )}

          {shovePreview.active && (
            <div
              className={`shove-badge ${shovePreview.forceMagnitudeN >= 220 ? 'high' : ''}`}
              style={{ left: shovePreview.screenX, top: shovePreview.screenY }}
            >
              <span className="shove-force tabular">
                {shovePreview.impulseNs >= 10
                  ? `${Math.round(shovePreview.impulseNs)} N\u00b7s`
                  : `${shovePreview.impulseNs.toFixed(1)} N\u00b7s`}
              </span>
              <span className="shove-sep">&middot;</span>
              <span className="shove-part">{shovePreview.bodyLabel}</span>
            </div>
          )}

          <ControlDock
            snapshot={snapshot}
            params={params}
            cubeTarget={cubeTarget}
            xrayEnabled={xrayEnabled}
            basinRunning={basinRunning}
            onParamsChange={handleParamsChange}
            onVelocityCommandChange={handleVelocityCommandChange}
            onToggleXray={handleToggleXray}
            onCubeTargetChange={setCubeTarget}
            onThrowCube={handleThrowCube}
            onDemoPush={handleDemoPush}
            onReset={handleReset}
            onTogglePause={handleTogglePause}
            onRunBasinSweep={handleRunBasinSweep}
          />

          <div className="hint-text">
            Drag any body part to shove &middot; Space throw block &middot; W/A/S/D walk &middot; X force x-ray &middot; R reset
          </div>
        </>
      )}

      <BasinSweepModal
        open={basinOpen}
        running={basinRunning}
        progress={basinProgress}
        result={basinResult}
        staticRender={isCaptureMode}
        onClose={() => setBasinOpen(false)}
        onRerun={handleRunBasinSweep}
      />

      <ThesisContextModal
        open={thesisOpen}
        customPolicies={customPolicies}
        onClose={() => setThesisOpen(false)}
        onUploadCustomPolicy={handleUploadCustomPolicy}
        onResetDefaultPolicies={handleResetDefaultPolicies}
      />

      {loading && (
        <div className="status-overlay">
          <div className="spinner-ring" />
          <div className="status-label">
            {loadingStage === 'engine'
              ? 'Loading MuJoCo WASM and ONNX policy...'
              : meshProgress && meshProgress.totalFiles > 0
                ? meshProgress.totalBytes > 0
                  ? `Loading Unitree G1 meshes (${meshProgress.completedFiles}/${meshProgress.totalFiles} files, ${(meshProgress.loadedBytes / (1024 * 1024)).toFixed(1)} / ${(meshProgress.totalBytes / (1024 * 1024)).toFixed(1)} MB)`
                  : `Loading Unitree G1 meshes (${meshProgress.completedFiles}/${meshProgress.totalFiles} files)`
                : 'Loading Unitree G1 meshes...'}
          </div>
          {loadingStage === 'meshes' && meshProgress && meshProgress.totalFiles > 0 && (
            <div className="loading-progress-wrap">
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      Math.round(
                        meshProgress.totalBytes > 0
                          ? (meshProgress.loadedBytes / meshProgress.totalBytes) * 100
                          : (meshProgress.completedFiles / meshProgress.totalFiles) * 100
                      )
                    )}%`,
                  }}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {initError && (
        <div className="status-overlay">
          <div className="error-card">
            <div className="error-title">Simulation Engine Error</div>
            <div className="error-message">{initError}</div>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;
