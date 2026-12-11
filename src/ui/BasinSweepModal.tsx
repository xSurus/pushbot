import React, { useState } from 'react';
import { RefreshCw, X } from 'lucide-react';
import type { BasinSweepProgress, BasinSweepResult } from '../types/sim';

interface BasinSweepModalProps {
  open: boolean;
  running: boolean;
  progress: BasinSweepProgress | null;
  result: BasinSweepResult | null;
  staticRender?: boolean;
  onClose: () => void;
  onRerun: () => void;
}

const SIZE = 380;
const CX = SIZE / 2;
const CY = SIZE / 2;
const MAX_R = 132;
const ZERO_RING_R = 22;
const RING_LABEL_ANGLE_DEG = 200;

function polarToXY(angleDeg: number, radius: number): [number, number] {
  // 0 deg = +X Forward (top), 90 deg = +Z Right (right)
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return [CX + Math.cos(rad) * radius, CY + Math.sin(rad) * radius];
}

function impulseToRadius(impulseNs: number, maxImpulse: number): number {
  if (impulseNs <= 0) return ZERO_RING_R;
  const r = maxImpulse > 0 ? (impulseNs / maxImpulse) * MAX_R : ZERO_RING_R;
  return Math.max(r, ZERO_RING_R);
}

function buildPolygonPoints(
  angles: Array<{ angleDeg: number; maxSurvivedImpulseNs: number }>,
  maxImpulse: number
): string {
  return angles
    .map((a) => {
      const r = impulseToRadius(a.maxSurvivedImpulseNs, maxImpulse);
      const [x, y] = polarToXY(a.angleDeg, r);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

function describeSectorArc(
  angleStartDeg: number,
  angleEndDeg: number,
  innerR: number,
  outerR: number
): string {
  const [x1, y1] = polarToXY(angleStartDeg, outerR);
  const [x2, y2] = polarToXY(angleEndDeg, outerR);
  const [x3, y3] = polarToXY(angleEndDeg, innerR);
  const [x4, y4] = polarToXY(angleStartDeg, innerR);
  const largeArc = angleEndDeg - angleStartDeg > 180 ? 1 : 0;
  return [
    `M ${x1.toFixed(1)} ${y1.toFixed(1)}`,
    `A ${outerR.toFixed(1)} ${outerR.toFixed(1)} 0 ${largeArc} 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`,
    `L ${x3.toFixed(1)} ${y3.toFixed(1)}`,
    `A ${innerR.toFixed(1)} ${innerR.toFixed(1)} 0 ${largeArc} 0 ${x4.toFixed(1)} ${y4.toFixed(1)}`,
    'Z',
  ].join(' ');
}

export const BasinSweepModal: React.FC<BasinSweepModalProps> = ({
  open,
  running,
  progress,
  result,
  staticRender,
  onClose,
  onRerun,
}) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  if (!open) return null;

  const isCaptureMode =
    staticRender ??
    (typeof window !== 'undefined' &&
      new URLSearchParams(window.location.search).get('capture') === '1');
  const activeHoveredIdx = isCaptureMode ? null : hoveredIdx;

  const maxImpulse =
    result && result.impulsesNs.length > 0
      ? result.impulsesNs[result.impulsesNs.length - 1]
      : 50;

  const angleStep = result ? 360 / Math.max(result.numAngles, 1) : 15;
  const hoveredNominal =
    result && activeHoveredIdx !== null ? result.nominalDeployment.angles[activeHoveredIdx] : null;
  const hoveredPerturbed =
    result && activeHoveredIdx !== null ? result.perturbedDeployment.angles[activeHoveredIdx] : null;

  const deltaPct =
    result && result.nominalDeployment.meanThresholdNs > 0
      ? ((result.perturbedDeployment.meanThresholdNs -
          result.nominalDeployment.meanThresholdNs) /
          result.nominalDeployment.meanThresholdNs) *
        100
      : 0;

  return (
    <div className="modal-backdrop" onClick={isCaptureMode ? undefined : onClose}>
      <div
        className={`basin-modal${isCaptureMode ? ' is-static' : ''}`}
        role="dialog"
        aria-modal="true"
        aria-label="Push survival map comparison"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="basin-header">
          <div>
            <h2 className="basin-title">Push survival map</h2>
            <p className="basin-subtitle">
              Unitree G1 RL policy: nominal vs. perturbed conditions (16-direction x 5-impulse survival grid)
            </p>
          </div>
          {!isCaptureMode && (
            <button
              type="button"
              className="icon-close-btn"
              onClick={onClose}
              aria-label="Close modal"
            >
              <X size={15} />
            </button>
          )}
        </div>

        {running && (
          <div className="basin-card">
            <div className="basin-row">
              <strong>
                Running MuJoCo sweep ({progress?.currentLabel ?? 'Initializing...'})
              </strong>
              <span className="tabular">
                {progress
                  ? `${progress.completedTrials} / ${progress.totalTrials} (${Math.round(
                      progress.fraction * 100
                    )}%)`
                  : 'Initializing...'}
              </span>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${Math.round((progress?.fraction ?? 0.04) * 100)}%` }}
              />
            </div>
          </div>
        )}

        {result && (
          <div className="basin-body">
            <div className="basin-chart-card">
              <svg
                viewBox={`0 0 ${SIZE} ${SIZE}`}
                width="100%"
                style={{ maxWidth: 368, height: 'auto' }}
                role="img"
                aria-label="Push survival map plot"
              >
                {/* Interactive hover sectors */}
                {!isCaptureMode &&
                  result.nominalDeployment.angles.map((nomAngle, idx) => {
                    const halfStep = angleStep * 0.5;
                    const a0 = nomAngle.angleDeg - halfStep;
                    const a1 = nomAngle.angleDeg + halfStep;
                    const isHovered = activeHoveredIdx === idx;

                    return (
                      <path
                        key={nomAngle.angleDeg}
                        d={describeSectorArc(a0, a1, 0, MAX_R)}
                        fill={isHovered ? 'rgba(15, 23, 42, 0.045)' : 'transparent'}
                        onMouseEnter={() => setHoveredIdx(idx)}
                        onMouseLeave={() => setHoveredIdx(null)}
                        style={{ cursor: 'crosshair' }}
                      />
                    );
                  })}

                {/* Dashed inner ring for zero-threshold (<15 N·s) points */}
                {(() => {
                  const [lx, ly] = polarToXY(RING_LABEL_ANGLE_DEG, ZERO_RING_R - 4);
                  return (
                    <g pointerEvents="none">
                      <circle
                        cx={CX}
                        cy={CY}
                        r={ZERO_RING_R}
                        fill="none"
                        stroke="rgba(15, 23, 42, 0.24)"
                        strokeWidth="1"
                        strokeDasharray="3 2.5"
                      />
                      <text
                        x={lx}
                        y={ly + 3.5}
                        textAnchor="middle"
                        fill="#475569"
                        fontSize={isCaptureMode ? '11.5' : '9.5'}
                        fontWeight={isCaptureMode ? '600' : '500'}
                        fontFamily="IBM Plex Mono, monospace"
                        paintOrder="stroke"
                        stroke="#fafbfc"
                        strokeWidth="3"
                        strokeLinejoin="round"
                      >
                        &lt;15
                      </text>
                    </g>
                  );
                })()}

                {/* Concentric impulse guide rings */}
                {result.impulsesNs.map((imp) => {
                  const r = (imp / maxImpulse) * MAX_R;
                  const [lx, ly] = polarToXY(RING_LABEL_ANGLE_DEG, r);
                  const showLabel = !isCaptureMode || imp === 25 || imp === 48;
                  return (
                    <g key={`ring-${imp}`} pointerEvents="none">
                      <circle
                        cx={CX}
                        cy={CY}
                        r={r}
                        fill="none"
                        stroke="rgba(15, 23, 42, 0.11)"
                        strokeWidth="0.85"
                        strokeDasharray={imp === maxImpulse ? undefined : '2.5 2.5'}
                      />
                      {showLabel && (
                        <text
                          x={lx}
                          y={ly + 3.5}
                          textAnchor="middle"
                          fill="#475569"
                          fontSize={isCaptureMode ? '11.5' : '9.5'}
                          fontWeight={isCaptureMode ? '600' : '500'}
                          fontFamily="IBM Plex Mono, monospace"
                          paintOrder="stroke"
                          stroke="#fafbfc"
                          strokeWidth="3"
                          strokeLinejoin="round"
                        >
                          {imp}
                        </text>
                      )}
                    </g>
                  );
                })}

                {/* Radial spokes */}
                {[0, 45, 90, 135, 180, 225, 270, 315].map((deg) => {
                  const [x, y] = polarToXY(deg, MAX_R);
                  return (
                    <line
                      key={`spoke-${deg}`}
                      x1={CX}
                      y1={CY}
                      x2={x}
                      y2={y}
                      stroke="rgba(15, 23, 42, 0.08)"
                      strokeWidth="0.75"
                      pointerEvents="none"
                    />
                  );
                })}

                {/* Nominal Deployment polygon (muted blue) */}
                <polygon
                  points={buildPolygonPoints(result.nominalDeployment.angles, maxImpulse)}
                  fill="rgba(37, 99, 235, 0.14)"
                  stroke="#2563eb"
                  strokeWidth="1.9"
                  strokeLinejoin="round"
                  pointerEvents="none"
                />

                {/* Perturbed Deployment polygon (muted burnt-orange) */}
                <polygon
                  points={buildPolygonPoints(result.perturbedDeployment.angles, maxImpulse)}
                  fill="rgba(200, 90, 23, 0.14)"
                  stroke="#c85a17"
                  strokeWidth="1.9"
                  strokeLinejoin="round"
                  pointerEvents="none"
                />

                {/* Vertex markers */}
                {result.nominalDeployment.angles.map((a, idx) => {
                  const isZero = a.maxSurvivedImpulseNs === 0;
                  const r = impulseToRadius(a.maxSurvivedImpulseNs, maxImpulse);
                  const [x, y] = polarToXY(a.angleDeg, r);
                  const isHovered = !isCaptureMode && activeHoveredIdx === idx;
                  return (
                    <circle
                      key={`nom-pt-${a.angleDeg}`}
                      cx={x}
                      cy={y}
                      r={isZero ? (isHovered ? 4.4 : 3.4) : isHovered ? 4 : isCaptureMode ? 2.8 : 2.4}
                      fill={isZero ? '#ffffff' : '#2563eb'}
                      stroke={isZero ? '#2563eb' : '#ffffff'}
                      strokeWidth={isZero ? 2 : 0.9}
                      pointerEvents="none"
                    />
                  );
                })}
                {result.perturbedDeployment.angles.map((a, idx) => {
                  const isZero = a.maxSurvivedImpulseNs === 0;
                  const r = impulseToRadius(a.maxSurvivedImpulseNs, maxImpulse);
                  const [x, y] = polarToXY(a.angleDeg, r);
                  const isHovered = !isCaptureMode && activeHoveredIdx === idx;
                  return (
                    <circle
                      key={`pert-pt-${a.angleDeg}`}
                      cx={x}
                      cy={y}
                      r={isZero ? (isHovered ? 4.4 : 3.4) : isHovered ? 4 : isCaptureMode ? 2.8 : 2.4}
                      fill={isZero ? '#ffffff' : '#c85a17'}
                      stroke={isZero ? '#c85a17' : '#ffffff'}
                      strokeWidth={isZero ? 2 : 0.9}
                      pointerEvents="none"
                    />
                  );
                })}

                {/* Hover ray */}
                {!isCaptureMode && hoveredNominal && (
                  <line
                    x1={CX}
                    y1={CY}
                    x2={polarToXY(hoveredNominal.angleDeg, MAX_R + 6)[0]}
                    y2={polarToXY(hoveredNominal.angleDeg, MAX_R + 6)[1]}
                    stroke="#0f172a"
                    strokeWidth="1"
                    strokeOpacity="0.35"
                    pointerEvents="none"
                  />
                )}

                {/* Cardinal labels */}
                <text
                  x={CX}
                  y={22}
                  textAnchor="middle"
                  fill="#334155"
                  fontSize={isCaptureMode ? '12.5' : '11'}
                  fontWeight="600"
                  fontFamily="Inter, -apple-system, sans-serif"
                >
                  Push toward: Forward
                </text>
                <text
                  x={CX + MAX_R + 10}
                  y={CY + 4}
                  textAnchor="start"
                  fill="#334155"
                  fontSize={isCaptureMode ? '12.5' : '11'}
                  fontWeight="600"
                  fontFamily="Inter, -apple-system, sans-serif"
                >
                  Right
                </text>
                <text
                  x={CX}
                  y={SIZE - 14}
                  textAnchor="middle"
                  fill="#334155"
                  fontSize={isCaptureMode ? '12.5' : '11'}
                  fontWeight="600"
                  fontFamily="Inter, -apple-system, sans-serif"
                >
                  Back
                </text>
                <text
                  x={CX - MAX_R - 10}
                  y={CY + 4}
                  textAnchor="end"
                  fill="#334155"
                  fontSize={isCaptureMode ? '12.5' : '11'}
                  fontWeight="600"
                  fontFamily="Inter, -apple-system, sans-serif"
                >
                  Left
                </text>
              </svg>

              <div className="basin-legend">
                <span className="basin-legend-item">
                  <span className="legend-dot nominal" />
                  {result.nominalDeployment.shortLabel}
                </span>
                <span className="basin-legend-item">
                  <span className="legend-dot perturbed" />
                  {result.perturbedDeployment.shortLabel}
                </span>
              </div>

              <p className="basin-caption">
                Radial scale in N&middot;s (hollow markers on the &lt;15 ring failed at 15
                N&middot;s). Each direction reports the worst case over 4 gait phases (+0.0, +0.2,
                +0.4, +0.6 s) across a 3.0 s recovery window. Unitree&apos;s policy is weaker
                against pushes toward its right.
              </p>
            </div>

            <div className="basin-sidebar">
              <div className="basin-card">
                <div className="basin-card-title">Survival summary</div>
                <div className="basin-row">
                  <span className="basin-legend-item">
                    <span className="legend-dot nominal" />
                    {result.nominalDeployment.shortLabel}
                  </span>
                  <strong className="tabular" style={{ color: '#2563eb' }}>
                    {(result.nominalDeployment.survivalRate * 100).toFixed(0)}% (
                    {result.nominalDeployment.meanThresholdNs.toFixed(1)} N&middot;s)
                  </strong>
                </div>
                <div className="basin-row">
                  <span className="basin-legend-item">
                    <span className="legend-dot perturbed" />
                    {result.perturbedDeployment.shortLabel}
                  </span>
                  <strong className="tabular" style={{ color: '#c85a17' }}>
                    {(result.perturbedDeployment.survivalRate * 100).toFixed(0)}% (
                    {result.perturbedDeployment.meanThresholdNs.toFixed(1)} N&middot;s)
                  </strong>
                </div>
                <div className="basin-row basin-divider">
                  <span>Delta</span>
                  <strong
                    className="tabular"
                    style={{ color: deltaPct >= 0 ? '#15803d' : '#be123c' }}
                  >
                    {deltaPct >= 0 ? '+' : ''}
                    {deltaPct.toFixed(1)}%
                  </strong>
                </div>
              </div>

              <div className="basin-card">
                <div className="basin-card-title">Perturbed conditions</div>
                <div className="basin-row">
                  <span>Control latency</span>
                  <span className="tabular">
                    {result.perturbedDeployment.conditions.controlLatencyMs} ms
                  </span>
                </div>
                <div className="basin-row">
                  <span>Floor friction</span>
                  <span className="tabular">
                    {result.perturbedDeployment.conditions.floorFriction.toFixed(2)}
                  </span>
                </div>
                <div className="basin-row">
                  <span>Actuator strength</span>
                  <span className="tabular">
                    {result.perturbedDeployment.conditions.actuatorStrength.toFixed(2)}x
                  </span>
                </div>
                <div className="basin-row">
                  <span>Sensor noise</span>
                  <span className="tabular">
                    {result.perturbedDeployment.conditions.sensorNoiseStd.toFixed(2)}
                  </span>
                </div>
                <div className="basin-row">
                  <span>Runtime</span>
                  <span className="tabular">
                    {(result.elapsedMs / 1000).toFixed(2)} s ({result.numAngles} angles)
                  </span>
                </div>
              </div>

              {!isCaptureMode && (
                <div className="basin-card">
                  {hoveredNominal && hoveredPerturbed ? (
                    <>
                      <div className="basin-row">
                        <strong>Push angle {hoveredNominal.angleDeg}&deg;</strong>
                        <span
                          className="tabular"
                          style={{
                            color:
                              hoveredPerturbed.maxSurvivedImpulseNs >=
                              hoveredNominal.maxSurvivedImpulseNs
                                ? '#15803d'
                                : '#be123c',
                            fontWeight: 500,
                          }}
                        >
                          Delta:{' '}
                          {hoveredPerturbed.maxSurvivedImpulseNs -
                            hoveredNominal.maxSurvivedImpulseNs >=
                          0
                            ? '+'
                            : ''}
                          {(
                            hoveredPerturbed.maxSurvivedImpulseNs -
                            hoveredNominal.maxSurvivedImpulseNs
                          ).toFixed(1)}{' '}
                          N&middot;s
                        </span>
                      </div>
                      <div className="basin-row">
                        <span>Nominal max survived</span>
                        <span className="tabular" style={{ color: '#2563eb', fontWeight: 500 }}>
                          {hoveredNominal.maxSurvivedImpulseNs.toFixed(1)} N&middot;s
                        </span>
                      </div>
                      <div className="basin-row">
                        <span>Perturbed max survived</span>
                        <span className="tabular" style={{ color: '#c85a17', fontWeight: 500 }}>
                          {hoveredPerturbed.maxSurvivedImpulseNs.toFixed(1)} N&middot;s
                        </span>
                      </div>
                    </>
                  ) : (
                    <span className="basin-hover-note">
                      Hover any polar sector to inspect directional fall thresholds.
                    </span>
                  )}
                </div>
              )}

              {!isCaptureMode && (
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={onRerun}
                  disabled={running}
                >
                  <RefreshCw size={13} />
                  Re-run with current sliders
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
