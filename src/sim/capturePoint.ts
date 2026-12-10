import type { CapturePointState, Vec2 } from '../types/sim';

export const GRAVITY_MS2 = 9.81;

/**
 * Computes the Linear Inverted Pendulum Model (LIPM) Instantaneous Capture Point:
 *   omega0 = sqrt(g / z_com)
 *   xi = x_com + v_com / omega0
 */
export function computeCapturePoint(
  comXZ: Vec2,
  comVelXZ: Vec2,
  comHeight: number,
  gravity: number = GRAVITY_MS2
): { capturePointXZ: Vec2; omega0: number } {
  const safeHeight = Math.max(0.15, comHeight);
  const omega0 = Math.sqrt(gravity / safeHeight);
  const xiX = comXZ[0] + comVelXZ[0] / omega0;
  const xiZ = comXZ[1] + comVelXZ[1] / omega0;
  return {
    capturePointXZ: [xiX, xiZ],
    omega0,
  };
}

function cross2D(o: Vec2, a: Vec2, b: Vec2): number {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

/**
 * Computes the counter-clockwise (CCW) 2D convex hull using Andrew's monotone chain.
 */
export function convexHull2D(points: Vec2[]): Vec2[] {
  if (points.length <= 2) {
    return points.map((p) => [p[0], p[1]]);
  }

  const sorted: Vec2[] = points
    .map((p): Vec2 => [p[0], p[1]])
    .sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));

  const lower: Vec2[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross2D(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }

  const upper: Vec2[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross2D(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }

  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function pointToSegmentDist(p: Vec2, a: Vec2, b: Vec2): number {
  const abx = b[0] - a[0];
  const abz = b[1] - a[1];
  const lenSq = abx * abx + abz * abz;
  if (lenSq < 1e-12) {
    return Math.hypot(p[0] - a[0], p[1] - a[1]);
  }
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * abx + (p[1] - a[1]) * abz) / lenSq));
  const projX = a[0] + t * abx;
  const projZ = a[1] + t * abz;
  return Math.hypot(p[0] - projX, p[1] - projZ);
}

/**
 * Signed distance from a 2D point to a CCW convex polygon.
 * Returns positive meters when strictly inside, 0 on boundary, negative when outside.
 */
export function signedDistanceToConvexPolygon(point: Vec2, hullCCW: Vec2[]): number {
  const n = hullCCW.length;
  if (n === 0) {
    return -Infinity;
  }
  if (n === 1) {
    return -Math.hypot(point[0] - hullCCW[0][0], point[1] - hullCCW[0][1]);
  }
  if (n === 2) {
    return -pointToSegmentDist(point, hullCCW[0], hullCCW[1]);
  }

  let inside = true;
  let minDist = Infinity;

  for (let i = 0; i < n; i++) {
    const a = hullCCW[i];
    const b = hullCCW[(i + 1) % n];
    const c = cross2D(a, b, point);
    if (c < -1e-9) {
      inside = false;
    }
    const d = pointToSegmentDist(point, a, b);
    if (d < minDist) {
      minDist = d;
    }
  }

  return inside ? minDist : -minDist;
}

/**
 * Computes full CapturePointState from CoM telemetry and active foot contact corners.
 */
export function evaluateCapturePointState(params: {
  comXZ: Vec2;
  comVelXZ: Vec2;
  comHeight: number;
  leftFootCornersXZ: Vec2[];
  rightFootCornersXZ: Vec2[];
  leftFootContact: boolean;
  rightFootContact: boolean;
}): CapturePointState {
  const { capturePointXZ, omega0 } = computeCapturePoint(
    params.comXZ,
    params.comVelXZ,
    params.comHeight
  );

  const activeCorners: Vec2[] = [];
  if (params.leftFootContact) {
    activeCorners.push(...params.leftFootCornersXZ);
  }
  if (params.rightFootContact) {
    activeCorners.push(...params.rightFootCornersXZ);
  }
  // If airborne momentarily, fall back to projected feet footprint for visualization
  // while marking both contact flags false.
  const hullInput =
    activeCorners.length > 0
      ? activeCorners
      : [...params.leftFootCornersXZ, ...params.rightFootCornersXZ];

  const supportPolygonXZ = convexHull2D(hullInput);
  const rawMargin = signedDistanceToConvexPolygon(capturePointXZ, supportPolygonXZ);
  const stabilityMarginM =
    params.leftFootContact || params.rightFootContact ? rawMargin : -Math.abs(rawMargin);

  return {
    comXZ: params.comXZ,
    comHeight: params.comHeight,
    comVelXZ: params.comVelXZ,
    capturePointXZ,
    supportPolygonXZ,
    stabilityMarginM,
    omega0,
    leftFootContact: params.leftFootContact,
    rightFootContact: params.rightFootContact,
  };
}
