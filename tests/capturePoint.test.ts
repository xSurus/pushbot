import { describe, expect, it } from 'vitest';
import {
  computeCapturePoint,
  convexHull2D,
  evaluateCapturePointState,
  GRAVITY_MS2,
  signedDistanceToConvexPolygon,
} from '../src/sim/capturePoint';
import type { Vec2 } from '../src/types/sim';

describe('Capture Point & Support Polygon math', () => {
  it('computes LIPM Capture Point accurately from CoM position, velocity, and height', () => {
    const zCom = 0.9;
    const omega0 = Math.sqrt(GRAVITY_MS2 / zCom);
    const res = computeCapturePoint([0.1, -0.05], [0.6, -0.3], zCom);

    expect(res.omega0).toBeCloseTo(omega0, 6);
    expect(res.capturePointXZ[0]).toBeCloseTo(0.1 + 0.6 / omega0, 6);
    expect(res.capturePointXZ[1]).toBeCloseTo(-0.05 - 0.3 / omega0, 6);
  });

  it('equals CoM position when horizontal velocity is zero', () => {
    const res = computeCapturePoint([0.25, 0.12], [0, 0], 0.95);
    expect(res.capturePointXZ[0]).toBeCloseTo(0.25, 8);
    expect(res.capturePointXZ[1]).toBeCloseTo(0.12, 8);
  });

  it('builds a valid CCW convex hull around two feet', () => {
    const pts: Vec2[] = [
      [-0.1, -0.2],
      [0.15, -0.2],
      [0.15, 0.2],
      [-0.1, 0.2],
      [0.0, 0.0], // interior point should be excluded
      [0.05, 0.05], // interior point should be excluded
    ];
    const hull = convexHull2D(pts);
    expect(hull).toHaveLength(4);

    // Verify positive signed area (CCW winding)
    let twiceArea = 0;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i];
      const b = hull[(i + 1) % hull.length];
      twiceArea += a[0] * b[1] - b[0] * a[1];
    }
    expect(twiceArea).toBeGreaterThan(0);
  });

  it('computes positive signed margin inside support polygon and negative outside', () => {
    const square: Vec2[] = [
      [-0.1, -0.1],
      [0.1, -0.1],
      [0.1, 0.1],
      [-0.1, 0.1],
    ];
    expect(signedDistanceToConvexPolygon([0, 0], square)).toBeCloseTo(0.1, 6);
    expect(signedDistanceToConvexPolygon([0.05, 0], square)).toBeCloseTo(0.05, 6);
    expect(signedDistanceToConvexPolygon([0.1, 0], square)).toBeCloseTo(0.0, 6);
    expect(signedDistanceToConvexPolygon([0.2, 0], square)).toBeCloseTo(-0.1, 6);
    expect(signedDistanceToConvexPolygon([0.2, 0.2], square)).toBeCloseTo(-Math.hypot(0.1, 0.1), 6);
  });

  it('marks stability margin negative when both feet lose ground contact', () => {
    const foot: Vec2[] = [
      [-0.1, -0.05],
      [0.1, -0.05],
      [0.1, 0.05],
      [-0.1, 0.05],
    ];
    const grounded = evaluateCapturePointState({
      comXZ: [0, 0],
      comVelXZ: [0, 0],
      comHeight: 0.9,
      leftFootCornersXZ: foot,
      rightFootCornersXZ: foot,
      leftFootContact: true,
      rightFootContact: true,
    });
    expect(grounded.stabilityMarginM).toBeGreaterThan(0);

    const airborne = evaluateCapturePointState({
      comXZ: [0, 0],
      comVelXZ: [0, 0],
      comHeight: 0.9,
      leftFootCornersXZ: foot,
      rightFootCornersXZ: foot,
      leftFootContact: false,
      rightFootContact: false,
    });
    expect(airborne.stabilityMarginM).toBeLessThan(0);
  });
});
