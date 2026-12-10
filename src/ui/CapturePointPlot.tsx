import React from 'react';
import type { CapturePointState } from '../types/sim';

interface CapturePointPlotProps {
  cp: CapturePointState;
  fallen?: boolean;
}

const VIEW_WIDTH = 272;
const VIEW_HEIGHT = 152;
const HALF_SPAN_X = 0.34; // meters forward/back (+/-X)
const HALF_SPAN_Z = 0.54; // meters left/right (+/-Z)

export const CapturePointPlot: React.FC<CapturePointPlotProps> = ({
  cp,
  fallen = false,
}) => {
  if (fallen) {
    return (
      <div className="cp-plot-wrap">
        <div className="section-header">
          <span className="section-title">Capture Point (LIPM)</span>
          <span className="cp-fallen-badge">Fallen</span>
        </div>

        <div className="cp-figure cp-figure-muted">
          <svg
            viewBox={`0 0 ${VIEW_WIDTH} ${VIEW_HEIGHT}`}
            width="100%"
            height="148"
            role="img"
            aria-label="Capture Point paused because robot has fallen"
          >
            {[-0.3, -0.15, 0, 0.15, 0.3].map((zOff) => {
              const u = VIEW_WIDTH * 0.5 + (zOff / HALF_SPAN_Z) * (VIEW_WIDTH * 0.44);
              return (
                <line
                  key={`vz-f-${zOff}`}
                  x1={u}
                  y1={0}
                  x2={u}
                  y2={VIEW_HEIGHT}
                  stroke="rgba(15, 23, 42, 0.05)"
                  strokeWidth={0.7}
                />
              );
            })}
            {[-0.15, 0, 0.15].map((xOff) => {
              const v = VIEW_HEIGHT * 0.5 - (xOff / HALF_SPAN_X) * (VIEW_HEIGHT * 0.42);
              return (
                <line
                  key={`hx-f-${xOff}`}
                  x1={0}
                  y1={v}
                  x2={VIEW_WIDTH}
                  y2={v}
                  stroke="rgba(15, 23, 42, 0.05)"
                  strokeWidth={0.7}
                />
              );
            })}
            <text
              x={VIEW_WIDTH * 0.5}
              y={VIEW_HEIGHT * 0.5 - 4}
              textAnchor="middle"
              fill="#64748b"
              fontSize="11.5"
              fontWeight="600"
              fontFamily="Inter, -apple-system, sans-serif"
            >
              Fallen &middot; Policy Disengaged
            </text>
            <text
              x={VIEW_WIDTH * 0.5}
              y={VIEW_HEIGHT * 0.5 + 14}
              textAnchor="middle"
              fill="#94a3b8"
              fontSize="10"
              fontFamily="Inter, -apple-system, sans-serif"
            >
              Passive joint damping active &middot; Press R to reset
            </text>
          </svg>
        </div>

        <div className="cp-readout-row tabular">
          <span className="cp-readout-item">
            <span className="cp-readout-label">State</span>
            <span className="cp-readout-val unstable">Fallen</span>
          </span>
          <span className="cp-readout-item">
            <span className="cp-readout-label">CoM</span>
            <span className="cp-readout-val">{cp.comHeight.toFixed(2)} m</span>
          </span>
          <span className="cp-readout-item">
            <span className="cp-readout-label">Control</span>
            <span className="cp-readout-val">Passive</span>
          </span>
        </div>
      </div>
    );
  }
  let centerX = cp.comXZ[0];
  let centerZ = cp.comXZ[1];
  if (cp.supportPolygonXZ.length >= 3) {
    let sx = 0;
    let sz = 0;
    for (const [px, pz] of cp.supportPolygonXZ) {
      sx += px;
      sz += pz;
    }
    centerX = sx / cp.supportPolygonXZ.length;
    centerZ = sz / cp.supportPolygonXZ.length;
  }

  // Map Three.js (x=forward, z=right) to SVG (u=right=+Z, v=up=+X)
  const toSvg = (x: number, z: number): [number, number] => {
    const dx = x - centerX;
    const dz = z - centerZ;
    const u = VIEW_WIDTH * 0.5 + (dz / HALF_SPAN_Z) * (VIEW_WIDTH * 0.44);
    const v = VIEW_HEIGHT * 0.5 - (dx / HALF_SPAN_X) * (VIEW_HEIGHT * 0.42);
    return [
      Math.max(8, Math.min(VIEW_WIDTH - 8, u)),
      Math.max(8, Math.min(VIEW_HEIGHT - 8, v)),
    ];
  };

  const polyPoints = cp.supportPolygonXZ
    .map(([px, pz]) => {
      const [u, v] = toSvg(px, pz);
      return `${u.toFixed(1)},${v.toFixed(1)}`;
    })
    .join(' ');

  const [comU, comV] = toSvg(cp.comXZ[0], cp.comXZ[1]);
  const [xiU, xiV] = toSvg(cp.capturePointXZ[0], cp.capturePointXZ[1]);

  const marginCm = cp.stabilityMarginM * 100;
  const statusClass =
    marginCm < 0 ? 'unstable' : marginCm < 2.5 ? 'warning' : 'stable';

  const polyStroke = marginCm < 0 ? '#be123c' : '#475569';
  const polyFill =
    marginCm < 0 ? 'rgba(190, 18, 60, 0.08)' : 'rgba(71, 85, 105, 0.11)';

  return (
    <div className="cp-plot-wrap">
      <div className="section-header">
        <span className="section-title">Capture Point (LIPM)</span>
        <div className="foot-contacts tabular">
          <span className={`foot-chip ${cp.leftFootContact ? 'contact' : ''}`}>L</span>
          <span className={`foot-chip ${cp.rightFootContact ? 'contact' : ''}`}>R</span>
        </div>
      </div>

      <div className="cp-figure">
        <svg
          viewBox={`0 0 ${VIEW_WIDTH} ${VIEW_HEIGHT}`}
          width="100%"
          height="148"
          role="img"
          aria-label="Top-down Capture Point and Foot Support Polygon diagram"
        >
          {/* Thin publication-grade 10 cm grid */}
          {[-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4].map((zOff) => {
            const u = VIEW_WIDTH * 0.5 + (zOff / HALF_SPAN_Z) * (VIEW_WIDTH * 0.44);
            return (
              <line
                key={`vz-${zOff}`}
                x1={u}
                y1={0}
                x2={u}
                y2={VIEW_HEIGHT}
                stroke={zOff === 0 ? 'rgba(15, 23, 42, 0.16)' : 'rgba(15, 23, 42, 0.05)'}
                strokeWidth={zOff === 0 ? 0.9 : 0.65}
                strokeDasharray={zOff === 0 ? '2.5 2.5' : undefined}
              />
            );
          })}
          {[-0.2, -0.1, 0, 0.1, 0.2].map((xOff) => {
            const v = VIEW_HEIGHT * 0.5 - (xOff / HALF_SPAN_X) * (VIEW_HEIGHT * 0.42);
            return (
              <line
                key={`hx-${xOff}`}
                x1={0}
                y1={v}
                x2={VIEW_WIDTH}
                y2={v}
                stroke={xOff === 0 ? 'rgba(15, 23, 42, 0.16)' : 'rgba(15, 23, 42, 0.05)'}
                strokeWidth={xOff === 0 ? 0.9 : 0.65}
                strokeDasharray={xOff === 0 ? '2.5 2.5' : undefined}
              />
            );
          })}

          {/* Axis labels */}
          <text
            x={VIEW_WIDTH * 0.5 + 4}
            y={12}
            fill="#64748b"
            fontSize="9"
            fontFamily="IBM Plex Mono, monospace"
          >
            +x fwd
          </text>
          <text
            x={VIEW_WIDTH - 24}
            y={VIEW_HEIGHT * 0.5 - 4}
            fill="#64748b"
            fontSize="9"
            fontFamily="IBM Plex Mono, monospace"
          >
            +z
          </text>

          {/* Foot support polygon */}
          {cp.supportPolygonXZ.length >= 3 && (
            <polygon
              points={polyPoints}
              fill={polyFill}
              stroke={polyStroke}
              strokeWidth="1.35"
              strokeLinejoin="round"
            />
          )}

          {/* Vector from CoM to Capture Point */}
          <line
            x1={comU}
            y1={comV}
            x2={xiU}
            y2={xiV}
            stroke="#dc4a38"
            strokeWidth="1.25"
            strokeOpacity="0.85"
          />

          {/* CoM marker */}
          <circle
            cx={comU}
            cy={comV}
            r="3.4"
            fill="#334155"
            stroke="#ffffff"
            strokeWidth="1.2"
          />

          {/* Capture Point marker (crisp coral dot) */}
          <circle
            cx={xiU}
            cy={xiV}
            r="4"
            fill="#dc4a38"
            stroke="#ffffff"
            strokeWidth="1.3"
          />

          {/* Minimal inline legend */}
          <g transform="translate(8, 141)">
            <circle cx="3.5" cy="-3" r="2.7" fill="#334155" />
            <text
              x="10"
              y="0"
              fill="#64748b"
              fontSize="9"
              fontFamily="Inter, -apple-system, sans-serif"
            >
              CoM
            </text>
            <circle cx="42" cy="-3" r="2.7" fill="#dc4a38" />
            <text
              x="48.5"
              y="0"
              fill="#64748b"
              fontSize="9"
              fontFamily="Inter, -apple-system, sans-serif"
            >
              Capture point
            </text>
          </g>
        </svg>
      </div>

      <div className="cp-readout-row tabular">
        <span className="cp-readout-item">
          <span className="cp-readout-label">Margin</span>
          <span className={`cp-readout-val ${statusClass}`}>
            {marginCm >= 0 ? '+' : ''}
            {marginCm.toFixed(1)} cm
          </span>
        </span>
        <span className="cp-readout-item">
          <span className="cp-readout-label">CoM</span>
          <span className="cp-readout-val">{cp.comHeight.toFixed(2)} m</span>
        </span>
        <span className="cp-readout-item">
          <span className="cp-readout-label">&omega;0</span>
          <span className="cp-readout-val">{cp.omega0.toFixed(2)}</span>
        </span>
      </div>
    </div>
  );
};
