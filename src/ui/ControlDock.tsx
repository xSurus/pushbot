import React, { useState } from 'react';
import {
  Activity,
  Box,
  ChevronDown,
  ChevronUp,
  Compass,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Zap,
} from 'lucide-react';
import {
  COUNTERFACTUAL_PRESETS,
  POLICY_CATALOG,
  type CounterfactualPresetId,
  type JointTorqueTelemetry,
  type SimParams,
  type SimSnapshot,
  type VelocityCommand,
} from '../types/sim';
import { CapturePointPlot } from './CapturePointPlot';

interface ControlDockProps {
  snapshot: SimSnapshot | null;
  params: SimParams;
  cubeTarget: 'torso' | 'knees';
  xrayEnabled: boolean;
  basinRunning: boolean;
  onParamsChange: (partial: Partial<SimParams>) => void;
  onVelocityCommandChange: (cmd: VelocityCommand) => void;
  onToggleXray: () => void;
  onCubeTargetChange: (target: 'torso' | 'knees') => void;
  onThrowCube: () => void;
  onDemoPush: () => void;
  onReset: () => void;
  onTogglePause: () => void;
  onRunBasinSweep: () => void;
}

const GHOST_PRESET_OPTIONS: Array<{
  id: CounterfactualPresetId;
  label: string;
  mobileLabel: string;
}> = [
  { id: 'off', label: 'Off', mobileLabel: 'Off' },
  { id: 'latency_36ms', label: '+36 ms Latency', mobileLabel: '+36 ms' },
  { id: 'ice_floor', label: '0.30x Ice Floor', mobileLabel: '0.30x Ice' },
  { id: 'weak_actuators', label: '0.60x Weak Motors', mobileLabel: '0.60x' },
];

function formatJointLabel(jointName: string): string {
  const side = jointName.startsWith('left_')
    ? 'L-'
    : jointName.startsWith('right_')
      ? 'R-'
      : '';
  const body = jointName
    .replace(/^left_/, '')
    .replace(/^right_/, '')
    .replace(/_joint$/, '')
    .replace(/_/g, ' ');
  const titled = body
    .split(' ')
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : ''))
    .join(' ');
  return `${side}${titled}`;
}

function formatPeakTorque(peak: JointTorqueTelemetry | null): string {
  if (!peak) return 'Peak: 0% · 0 Nm';
  const pct = Math.round(peak.utilization * 100);
  const nm = Math.round(Math.abs(peak.torqueNm));
  return `Peak: ${formatJointLabel(peak.jointName)} ${pct}% · ${nm} Nm`;
}

export const ControlDock: React.FC<ControlDockProps> = ({
  snapshot,
  params,
  cubeTarget,
  xrayEnabled,
  basinRunning,
  onParamsChange,
  onVelocityCommandChange,
  onToggleXray,
  onCubeTargetChange,
  onThrowCube,
  onDemoPush,
  onReset,
  onTogglePause,
  onRunBasinSweep,
}) => {
  const [mobileExpanded, setMobileExpanded] = useState(false);
  const policyMeta = POLICY_CATALOG[params.policyId];
  const ghostMeta = COUNTERFACTUAL_PRESETS[params.counterfactualPreset];
  const { vx, vy, vyaw } = params.velocityCommand;

  const setWalkPreset = (nextVx: number) => {
    onVelocityCommandChange({ vx: nextVx, vy: 0, vyaw: 0 });
  };

  return (
    <aside
      className={`control-panel ${mobileExpanded ? 'mobile-expanded' : 'mobile-collapsed'}`}
      aria-label="Simulation controls"
    >
      {/* Mobile bottom-sheet quick bar (<= 600px) */}
      <div className="mobile-sheet-bar">
        <div className="mobile-preset-row" role="group" aria-label="Ghost twin presets">
          {GHOST_PRESET_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`preset-pill mobile-preset-btn ${params.counterfactualPreset === opt.id ? 'active ghost' : ''}`}
              onClick={() => onParamsChange({ counterfactualPreset: opt.id })}
            >
              {opt.mobileLabel}
            </button>
          ))}
        </div>
        <div className="mobile-action-row">
          <button type="button" className="btn btn-primary mobile-throw-btn" onClick={onThrowCube}>
            <Box size={14} />
            Throw Block
          </button>
          <button type="button" className="btn btn-demo-push" onClick={onDemoPush}>
            <Zap size={13} />
            Demo push
          </button>
          <button
            type="button"
            className="btn mobile-expand-btn"
            onClick={() => setMobileExpanded((prev) => !prev)}
            aria-expanded={mobileExpanded}
            aria-label={mobileExpanded ? 'Collapse controls' : 'Expand controls'}
          >
            {mobileExpanded ? <ChevronDown size={15} /> : <ChevronUp size={15} />}
          </button>
        </div>
      </div>

      <div className="panel-sections-wrap">
      {/* Policy provenance */}
      <section className="panel-section">
        <div className="section-header">
          <span className="section-title">
            {snapshot?.isCustomPrimaryPolicy
              ? snapshot.primaryPolicyLabel
              : policyMeta.shortLabel}
          </span>
          <span className="section-meta tabular">
            {snapshot ? `${snapshot.policyHz} Hz` : '50 Hz'} ONNX
          </span>
        </div>
        <p className="policy-desc">
          {snapshot?.isCustomPrimaryPolicy
            ? 'Custom uploaded Unitree G1 ONNX checkpoint running live at 50 Hz (47-dim obs, 12 leg joints).'
            : (
              <>
                Pre-trained Unitree G1 LSTM-64 locomotion policy (<code>unitree_rl_gym</code>,
                47-dim proprioceptive obs, 12 leg joints).
              </>
            )}
        </p>
      </section>

      {/* Walk Controls */}
      <section className="panel-section">
        <div className="section-header">
          <span className="section-title">Walk Command</span>
          <span className="section-meta tabular">W/A/S/D</span>
        </div>

        <div className="preset-row-3" role="group" aria-label="Walk speed presets">
          <button
            type="button"
            className={`preset-pill ${Math.abs(vx) < 0.05 && Math.abs(vyaw) < 0.05 ? 'active' : ''}`}
            onClick={() => setWalkPreset(0)}
          >
            Stand
          </button>
          <button
            type="button"
            className={`preset-pill ${vx >= 0.25 && vx <= 0.6 ? 'active' : ''}`}
            onClick={() => setWalkPreset(0.45)}
          >
            Walk
          </button>
          <button
            type="button"
            className={`preset-pill ${vx > 0.6 ? 'active' : ''}`}
            onClick={() => setWalkPreset(0.8)}
          >
            Brisk
          </button>
        </div>

        <div className="slider-list compact">
          <label className="slider-row">
            <div className="slider-top">
              <span className="slider-label">Forward Speed</span>
              <span className="slider-val tabular">{vx.toFixed(2)} m/s</span>
            </div>
            <input
              type="range"
              className="studio-slider"
              min={-0.4}
              max={1.0}
              step={0.05}
              value={vx}
              onChange={(e) =>
                onVelocityCommandChange({ vx: Number(e.target.value), vy, vyaw })
              }
            />
          </label>

          <label className="slider-row">
            <div className="slider-top">
              <span className="slider-label">Turn Rate</span>
              <span className="slider-val tabular">{vyaw.toFixed(2)} rad/s</span>
            </div>
            <input
              type="range"
              className="studio-slider"
              min={-0.7}
              max={0.7}
              step={0.05}
              value={vyaw}
              onChange={(e) =>
                onVelocityCommandChange({ vx, vy, vyaw: Number(e.target.value) })
              }
            />
          </label>
        </div>
      </section>

      {/* Counterfactual Ghost Twin & Force X-Ray */}
      <section className="panel-section">
        <div className="section-header">
          <span className="section-title">Counterfactual Ghost Twin</span>
          <span className="section-meta">
            <Layers size={12} style={{ verticalAlign: '-2px' }} />
          </span>
        </div>

        <div className="preset-grid-2" role="group" aria-label="Counterfactual Ghost Twin presets">
          {GHOST_PRESET_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`preset-pill ${params.counterfactualPreset === opt.id ? 'active ghost' : ''}`}
              onClick={() => onParamsChange({ counterfactualPreset: opt.id })}
            >
              {opt.label}
            </button>
          ))}
        </div>

        {params.counterfactualPreset !== 'off' && (
          <p className="policy-desc">{ghostMeta.description}</p>
        )}

        <div className="xray-toggle-wrap">
          <button
            type="button"
            className={`btn xray-btn ${xrayEnabled ? 'active' : ''}`}
            onClick={onToggleXray}
            aria-pressed={xrayEnabled}
          >
            <Activity size={13} />
            <span>Force &amp; Torque X-Ray</span>
            <span className="xray-state">{xrayEnabled ? 'ON' : 'OFF'}</span>
          </button>

          {xrayEnabled && (
            <div className="peak-torque-readout tabular">
              <span>{formatPeakTorque(snapshot?.peakJointTorque ?? null)}</span>
              {snapshot && (
                <span className="grf-mini">
                  L {Math.round(snapshot.grfLeft.magnitudeN)} N &middot; R{' '}
                  {Math.round(snapshot.grfRight.magnitudeN)} N
                </span>
              )}
            </div>
          )}
        </div>
      </section>

      {/* Capture Point mini figure */}
      {snapshot && (
        <section className="panel-section">
          <CapturePointPlot cp={snapshot.capturePoint} fallen={snapshot.hasFallen} />
        </section>
      )}

      {/* Domain perturbation sliders */}
      <section className="panel-section">
        <div className="section-header">
          <span className="section-title">Deployment perturbations</span>
          <span className="section-meta tabular">Live</span>
        </div>

        <div className="slider-list compact">
          <label className="slider-row">
            <div className="slider-top">
              <span className="slider-label">Control Latency</span>
              <span className="slider-val tabular">{params.controlLatencyMs} ms</span>
            </div>
            <input
              type="range"
              className="studio-slider"
              min={0}
              max={60}
              step={2}
              value={params.controlLatencyMs}
              onChange={(e) =>
                onParamsChange({ controlLatencyMs: Number(e.target.value) })
              }
            />
          </label>

          <label className="slider-row">
            <div className="slider-top">
              <span className="slider-label">Floor Friction</span>
              <span className="slider-val tabular">{params.floorFriction.toFixed(2)}</span>
            </div>
            <input
              type="range"
              className="studio-slider"
              min={0.2}
              max={1.5}
              step={0.05}
              value={params.floorFriction}
              onChange={(e) =>
                onParamsChange({ floorFriction: Number(e.target.value) })
              }
            />
          </label>

          <label className="slider-row">
            <div className="slider-top">
              <span className="slider-label">Actuator Strength</span>
              <span className="slider-val tabular">
                {params.actuatorStrength.toFixed(2)}x
              </span>
            </div>
            <input
              type="range"
              className="studio-slider"
              min={0.5}
              max={1.0}
              step={0.05}
              value={params.actuatorStrength}
              onChange={(e) =>
                onParamsChange({ actuatorStrength: Number(e.target.value) })
              }
            />
          </label>

          <label className="slider-row">
            <div className="slider-top">
              <span className="slider-label">Sensor Noise</span>
              <span className="slider-val tabular">
                {params.sensorNoiseStd.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              className="studio-slider"
              min={0}
              max={0.15}
              step={0.01}
              value={params.sensorNoiseStd}
              onChange={(e) =>
                onParamsChange({ sensorNoiseStd: Number(e.target.value) })
              }
            />
          </label>
        </div>
      </section>

      {/* Actions */}
      <section className="panel-section">
        <div className="target-row">
          <span>Impact target</span>
          <div className="target-switch" role="group" aria-label="Block impact target">
            <button
              type="button"
              className={`target-btn ${cubeTarget === 'torso' ? 'active' : ''}`}
              onClick={() => onCubeTargetChange('torso')}
            >
              Torso
            </button>
            <button
              type="button"
              className={`target-btn ${cubeTarget === 'knees' ? 'active' : ''}`}
              onClick={() => onCubeTargetChange('knees')}
            >
              Knees
            </button>
          </div>
        </div>

        <div className="action-stack">
          <button type="button" className="btn btn-primary" onClick={onThrowCube}>
            <Box size={14} />
            Throw Block <span className="btn-shortcut">(Space)</span>
          </button>

          <button type="button" className="btn btn-demo-push" onClick={onDemoPush}>
            <Zap size={13} />
            Demo push <span className="btn-shortcut">(+36 ms)</span>
          </button>

          <div className="action-grid">
            <button type="button" className="btn" onClick={onReset}>
              <RotateCcw size={13} />
              Reset <span className="btn-shortcut">(R)</span>
            </button>

            <button type="button" className="btn" onClick={onTogglePause}>
              {params.paused ? <Play size={13} /> : <Pause size={13} />}
              {params.paused ? 'Resume' : 'Pause'}
            </button>
          </div>

          <button
            type="button"
            className="btn btn-secondary-accent"
            onClick={onRunBasinSweep}
            disabled={basinRunning}
          >
            <Compass size={14} />
            {basinRunning ? 'Running sweep...' : 'Push survival map'}
          </button>
        </div>
      </section>
      </div>
    </aside>
  );
};
