#!/usr/bin/env node
/**
 * Deterministic 4:5 LinkedIn video recorder for PushBot (v2).
 *
 * Usage:
 *   node scripts/record_linkedin.mjs --sweep-only   # Run Beat 1 & Beat 2 take sweeps -> media/takes.csv
 *   node scripts/record_linkedin.mjs                # Full pipeline: sweep + frame capture + ffmpeg encode + contact sheet
 */

import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { chromium } from 'playwright';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const MEDIA_DIR = path.join(ROOT, 'media');
const FRAMES_DIR = '/tmp/pushbot_v2_frames';
const PLATES_DIR = '/tmp/pushbot_v2_plates';
const TAKES_CSV = path.join(MEDIA_DIR, 'takes.csv');
const OUTPUT_MP4 = path.join(MEDIA_DIR, 'pushbot_linkedin_4x5_v2.mp4');
const CONTACT_SHEET = path.join(MEDIA_DIR, 'v2_contact_sheet.png');

const PREVIEW_URL = process.env.PUSHBOT_URL || 'http://127.0.0.1:4176/?capture=1';
const CHROME_PATH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const VIEWPORT = { width: 1080, height: 1350 };
const FPS = 30;
const STEP_DT = 1 / 60; // 2 calls per 30 fps frame -> avoids maxSubsteps=12 clamping

// Fixed wider camera so both robots and full fall path (including head) stay well inside 4:5 frame
const FIXED_CAM_POS = [3.55, 1.90, 3.45];
const FIXED_CAM_TARGET = [0.0, 0.62, -0.50];

const SWEEP_ONLY = process.argv.includes('--sweep-only');

function ensureCleanDir(dir) {
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
}

function buildSpeeds(min = 5.0, max = 8.5, step = 0.25) {
  const out = [];
  for (let v = min; v <= max + 1e-9; v += step) {
    out.push(Number(v.toFixed(2)));
  }
  return out;
}

async function launchBrowser() {
  const launchOpts = {
    headless: true,
    args: [
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--use-gl=angle',
      '--use-angle=metal',
      '--enable-unsafe-swiftshader',
      '--no-sandbox',
    ],
  };
  if (fs.existsSync(CHROME_PATH)) {
    launchOpts.executablePath = CHROME_PATH;
  }
  return chromium.launch(launchOpts);
}

/**
 * Runs a single deterministic take inside the browser and evaluates all 4 criteria + flight time.
 */
async function evaluateTake(page, { beat, preset, target, speedMs, slot }) {
  return page.evaluate(
    async ({ preset, target, speedMs, slot, stepDt, camPos, camTarget }) => {
      const api = window.__pushbot;
      const { engine, stage } = api;

      engine.reset();
      engine.setVelocityCommand(0, 0, 0);
      engine.updateParams({
        controlLatencyMs: 0,
        floorFriction: 1.0,
        actuatorStrength: 1.0,
        sensorNoiseStd: 0.0,
        counterfactualPreset: preset,
        paused: false,
      });

      stage.setFixedCamera(camPos, camTarget);

      // Step 0.7 s (42 steps of 1/60 s) before throw
      const preSteps = 42;
      let snap = engine.getSnapshot();
      for (let i = 0; i < preSteps; i++) {
        snap = await engine.stepFrame(stepDt);
      }

      const throwTime = snap.simTime;
      const spawnDist = Number(Math.max(2.1, speedMs * 0.315).toFixed(2));
      // Select deterministic projectile slot (0..3)
      engine.primary.nextProjectileSlot = slot;
      engine.throwCube(target, speedMs, spawnDist);

      const projName = `projectile_${slot}`;
      let prevProjPos = null;
      let prevProjVel = null;
      let impactTime = null;
      let minProjDist = Infinity;

      let primaryUpright3s = true;
      let ghostFell = false;
      let inFrame = true;
      let ghostContactXZ = null;
      let ghostFinalXZ = null;
      let maxNdcAbs = 0;

      const checkBodiesInFrame = (bodies) => {
        for (let b = 0; b < bodies.length; b++) {
          const body = bodies[b];
          if (!body.active || body.isProjectile) continue;
          const ndc = stage.projectWorldPoint(body.position);
          const ax = Math.abs(ndc[0]);
          const ay = Math.abs(ndc[1]);
          if (ax > maxNdcAbs) maxNdcAbs = ax;
          if (ay > maxNdcAbs) maxNdcAbs = ay;
          if (ax > 0.95 || ay > 0.95 || ndc[2] < -1 || ndc[2] > 1) {
            return false;
          }
          // Estimate head position above pelvis (~0.46 m along local up)
          if (body.name === 'pelvis') {
            const [qx, qy, qz, qw] = body.quaternion;
            // Local +Y rotated by quat
            const ux = 2 * (qx * qy - qw * qz);
            const uy = 1 - 2 * (qx * qx + qz * qz);
            const uz = 2 * (qy * qz + qw * qx);
            const headPos = [
              body.position[0] + ux * 0.46,
              body.position[1] + uy * 0.46,
              body.position[2] + uz * 0.46,
            ];
            const hNdc = stage.projectWorldPoint(headPos);
            const hax = Math.abs(hNdc[0]);
            const hay = Math.abs(hNdc[1]);
            if (hax > maxNdcAbs) maxNdcAbs = hax;
            if (hay > maxNdcAbs) maxNdcAbs = hay;
            if (hax > 0.95 || hay > 0.95 || hNdc[2] < -1 || hNdc[2] > 1) {
              return false;
            }
          }
        }
        return true;
      };

      // Step up to 3.8 s after throw so we always cover 3.0 s post-impact
      const maxPostSteps = Math.round(3.8 / stepDt);
      for (let i = 0; i < maxPostSteps; i++) {
        snap = await engine.stepFrame(stepDt);
        const tSinceThrow = snap.simTime - throwTime;

        // Detect projectile impact with robot
        if (impactTime === null) {
          const proj = snap.bodies.find((b) => b.name === projName && b.active);
          if (proj) {
            const targetY = target === 'knees' ? 0.36 : Math.max(0.72, snap.torsoPosition[1] + 0.08);
            const d = Math.hypot(
              proj.position[0] - snap.torsoPosition[0],
              proj.position[1] - targetY,
              proj.position[2] - snap.torsoPosition[2]
            );
            if (d < minProjDist) minProjDist = d;

            if (prevProjPos) {
              const vx = (proj.position[0] - prevProjPos[0]) / stepDt;
              const vy = (proj.position[1] - prevProjPos[1]) / stepDt;
              const vz = (proj.position[2] - prevProjPos[2]) / stepDt;
              if (prevProjVel) {
                const dv = Math.hypot(vx - prevProjVel[0], vy - prevProjVel[1], vz - prevProjVel[2]);
                if ((dv > 1.8 && d < 0.75) || d < 0.24) {
                  impactTime = snap.simTime;
                }
              }
              prevProjVel = [vx, vy, vz];
            }
            prevProjPos = [...proj.position];
          }
          // Fallback if box missed or glanced
          if (impactTime === null && tSinceThrow > 0.65) {
            impactTime = throwTime + Math.hypot(2.1, 0.28) / Math.max(2.5, speedMs);
          }
        }

        const tSinceImpact = impactTime !== null ? snap.simTime - impactTime : -1;

        if (snap.ghost && snap.ghost.active) {
          if (!checkBodiesInFrame(snap.ghost.bodies)) {
            inFrame = false;
          }
          if (snap.ghost.hasFallen) {
            ghostFell = true;
          }
          // Record ghost pelvis horizontal position at first ground contact
          if (
            ghostContactXZ === null &&
            (snap.ghost.torsoPosition[1] < 0.40 || snap.ghost.hasFallen)
          ) {
            ghostContactXZ = [snap.ghost.torsoPosition[0], snap.ghost.torsoPosition[2]];
          }
          ghostFinalXZ = [snap.ghost.torsoPosition[0], snap.ghost.torsoPosition[2]];
        }

        if (!checkBodiesInFrame(snap.bodies)) {
          inFrame = false;
        }

        if (snap.hasFallen) {
          primaryUpright3s = false;
        }

        if (impactTime !== null && tSinceImpact >= 3.0) {
          break;
        }
      }

      const nominalFlightTime = Math.hypot(spawnDist, 0.28) / Math.max(2.5, speedMs);
      const flightTimeS = impactTime !== null ? impactTime - throwTime : nominalFlightTime;

      let ghostSlideM = 0;
      if (ghostContactXZ && ghostFinalXZ) {
        ghostSlideM = Math.hypot(
          ghostFinalXZ[0] - ghostContactXZ[0],
          ghostFinalXZ[1] - ghostContactXZ[1]
        );
      } else if (!ghostFell) {
        ghostSlideM = 0;
      }

      const passed =
        flightTimeS >= 0.30 &&
        primaryUpright3s &&
        ghostFell &&
        inFrame &&
        ghostSlideM < 1.0;

      return {
        speedMs,
        impulseNs: Number((2.5 * speedMs).toFixed(2)),
        slot,
        spawnDist,
        flightTimeS: Number(flightTimeS.toFixed(3)),
        primaryUpright3s,
        ghostFell,
        inFrame,
        ghostSlideM: Number(ghostSlideM.toFixed(3)),
        passed,
        maxNdcAbs: Number(maxNdcAbs.toFixed(3)),
      };
    },
    {
      preset,
      target,
      speedMs,
      slot,
      stepDt: STEP_DT,
      camPos: FIXED_CAM_POS,
      camTarget: FIXED_CAM_TARGET,
    }
  );
}

/**
 * Generates crisp transparent 1080x1350 PNG overlay plates using Playwright so we do not
 * depend on ffmpeg libfreetype/drawtext.
 */
async function renderOverlayPlates(browser, plates) {
  ensureCleanDir(PLATES_DIR);
  const page = await browser.newPage({ viewport: VIEWPORT, deviceScaleFactor: 1 });
  const results = {};

  for (const plate of plates) {
    const html = `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1080px;
    height: 1350px;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }
  .top-band {
    position: absolute;
    top: 72px;
    left: 56px;
    right: 56px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 24px;
  }
  .headline {
    font-size: ${plate.headlineSize || 62}px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.12;
    color: #0f172a;
    text-align: center;
    background: rgba(255, 255, 255, 0.90);
    padding: 20px 38px;
    border-radius: 22px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.12);
    border: 2px solid rgba(15, 23, 42, 0.08);
  }
  .pills {
    position: absolute;
    bottom: 84px;
    left: 56px;
    right: 56px;
    display: flex;
    justify-content: center;
    gap: 22px;
    flex-wrap: wrap;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 14px;
    font-size: 42px;
    font-weight: 700;
    letter-spacing: -0.015em;
    padding: 16px 32px;
    border-radius: 999px;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
  }
  .pill-normal {
    background: rgba(15, 23, 42, 0.90);
    color: #f8fafc;
  }
  .pill-ghost {
    background: rgba(234, 88, 12, 0.94);
    color: #ffffff;
  }
  .dot {
    width: 18px;
    height: 18px;
    border-radius: 50%;
    flex-shrink: 0;
  }
  .dot-normal { background: #38bdf8; }
  .dot-ghost { background: #fef08a; }

  .endcard-wrap {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    align-items: center;
    padding: 0 56px 110px 56px;
    background: linear-gradient(
      to bottom,
      rgba(238, 240, 243, 0.0) 0%,
      rgba(238, 240, 243, 0.0) 58%,
      rgba(15, 23, 42, 0.55) 100%
    );
  }
  .endcard-box {
    background: rgba(15, 23, 42, 0.92);
    color: #ffffff;
    padding: 36px 52px;
    border-radius: 28px;
    text-align: center;
    box-shadow: 0 18px 48px rgba(15, 23, 42, 0.35);
    border: 2px solid rgba(255, 255, 255, 0.16);
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .endcard-kicker {
    font-size: 44px;
    font-weight: 700;
    color: #cbd5e1;
    letter-spacing: -0.01em;
  }
  .endcard-url {
    font-size: 58px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.02em;
  }
</style>
</head>
<body>
  ${
    plate.isEndCard
      ? `<div class="endcard-wrap">
          <div class="endcard-box">
            <div class="endcard-kicker">Push it yourself:</div>
            <div class="endcard-url">schlieper.ch/pushbot</div>
          </div>
        </div>`
      : `<div class="top-band">
          <div class="headline">${plate.headline}</div>
        </div>
        <div class="pills">
          <div class="pill pill-normal"><span class="dot dot-normal"></span>${plate.normalLabel}</div>
          <div class="pill pill-ghost"><span class="dot dot-ghost"></span>${plate.ghostLabel}</div>
        </div>`
  }
</body>
</html>`;

    await page.setContent(html, { waitUntil: 'load' });
    const outPath = path.join(PLATES_DIR, `${plate.id}.png`);
    await page.screenshot({ path: outPath, omitBackground: true });
    results[plate.id] = outPath;
  }

  await page.close();
  return results;
}

/**
 * Captures frames deterministically at 30 fps (2x stepFrame(1/60) per frame) to FRAMES_DIR.
 */
async function captureStoryboardFrames(page, beat1Win, beat2Win) {
  ensureCleanDir(FRAMES_DIR);

  let frameIdx = 0;
  const saveFrame = async () => {
    const file = path.join(FRAMES_DIR, `frame_${String(frameIdx).padStart(4, '0')}.png`);
    await page.screenshot({ path: file, type: 'png' });
    frameIdx += 1;
  };

  const stepAndRenderOneFrame = async () => {
    await page.evaluate(async (dt) => {
      const { engine, stage } = window.__pushbot;
      await engine.stepFrame(dt);
      const snap = await engine.stepFrame(dt);
      stage.updateFromSnapshot(snap, dt * 2);
    }, STEP_DT);
  };

  // --- BEAT 1: 0.0 to 4.0 s (120 frames) ---
  // Setup Beat 1 with ghost enabled and snapshotted at t=0 so orange ghost is subtly visible
  await page.evaluate(
    ({ camPos, camTarget }) => {
      const { engine, stage } = window.__pushbot;
      engine.reset();
      engine.setVelocityCommand(0, 0, 0);
      engine.updateParams({
        controlLatencyMs: 0,
        floorFriction: 1.0,
        actuatorStrength: 1.0,
        sensorNoiseStd: 0.0,
        counterfactualPreset: 'latency_36ms',
        paused: false,
      });
      // Activate ghost at t=0 so both robots are visible standing overlapped
      engine.snapshotPrimaryToGhost();
      engine.ghostActive = true;
      stage.setFixedCamera(camPos, camTarget);
      stage.updateFromSnapshot(engine.getSnapshot(), 1 / 30);
    },
    { camPos: FIXED_CAM_POS, camTarget: FIXED_CAM_TARGET }
  );

  // 0.0 to 0.7 s (21 frames): both standing still, overlapped
  // Save frame 0 at t=0, then step 21 times (= 42 steps of 1/60 s) so throw occurs at exact sweep phase
  await saveFrame();
  for (let i = 0; i < 20; i++) {
    await stepAndRenderOneFrame();
    await saveFrame();
  }
  await stepAndRenderOneFrame();

  // At t = 0.7 s (exact 42 steps of 1/60 s): throw box at torso with winning Beat 1 speed & slot
  await page.evaluate(
    ({ speedMs, slot, spawnDist }) => {
      const { engine, stage } = window.__pushbot;
      engine.primary.nextProjectileSlot = slot;
      engine.throwCube('torso', speedMs, spawnDist);
      stage.updateFromSnapshot(engine.getSnapshot(), 1 / 30);
    },
    { speedMs: beat1Win.speedMs, slot: beat1Win.slot, spawnDist: beat1Win.spawnDist }
  );
  await saveFrame();

  // 0.7 to 4.0 s (98 more frames -> 120 frames total for Beat 1): flight -> impact -> normal recovers, orange ghost falls
  for (let i = 0; i < 98; i++) {
    await stepAndRenderOneFrame();
    await saveFrame();
  }

  const b1Check = await page.evaluate(() => {
    const s = window.__pushbot.engine.getSnapshot();
    return { pFell: s.hasFallen, gFell: Boolean(s.ghost?.hasFallen) };
  });
  console.log('Beat 1 captured state check:', b1Check);
  if (b1Check.pFell || !b1Check.gFell) {
    throw new Error(`Beat 1 capture mismatch: ${JSON.stringify(b1Check)}`);
  }

  // --- BEAT 2 (optional): 4.0 to 8.0 s (120 frames, matches exact 0.7 s pre-throw from sweep) ---
  if (beat2Win) {
    await page.evaluate(
      ({ camPos, camTarget }) => {
        const { engine, stage } = window.__pushbot;
        engine.reset();
        engine.setVelocityCommand(0, 0, 0);
        engine.updateParams({
          controlLatencyMs: 0,
          floorFriction: 1.0,
          actuatorStrength: 1.0,
          sensorNoiseStd: 0.0,
          counterfactualPreset: 'ice_floor',
          paused: false,
        });
        engine.snapshotPrimaryToGhost();
        engine.ghostActive = true;
        stage.setFixedCamera(camPos, camTarget);
        stage.updateFromSnapshot(engine.getSnapshot(), 1 / 30);
      },
      { camPos: FIXED_CAM_POS, camTarget: FIXED_CAM_TARGET }
    );

    // 0.7 s pre-throw (21 frames, exact 42 steps of 1/60 s matching sweep)
    await saveFrame();
    for (let i = 0; i < 20; i++) {
      await stepAndRenderOneFrame();
      await saveFrame();
    }
    await stepAndRenderOneFrame();

    await page.evaluate(
      ({ speedMs, slot, spawnDist }) => {
        const { engine, stage } = window.__pushbot;
        engine.primary.nextProjectileSlot = slot;
        engine.throwCube('knees', speedMs, spawnDist);
        stage.updateFromSnapshot(engine.getSnapshot(), 1 / 30);
      },
      { speedMs: beat2Win.speedMs, slot: beat2Win.slot, spawnDist: beat2Win.spawnDist }
    );
    await saveFrame();

    // 3.3 s post-throw (98 more frames -> 120 frames total for Beat 2)
    for (let i = 0; i < 98; i++) {
      await stepAndRenderOneFrame();
      await saveFrame();
    }

    const b2Check = await page.evaluate(() => {
      const s = window.__pushbot.engine.getSnapshot();
      return { pFell: s.hasFallen, gFell: Boolean(s.ghost?.hasFallen) };
    });
    console.log('Beat 2 captured state check:', b2Check);
    if (b2Check.pFell || !b2Check.gFell) {
      throw new Error(`Beat 2 capture mismatch: ${JSON.stringify(b2Check)}`);
    }
  }

  // --- END CARD: final 3.0 s (90 frames) over live scene (normal robot standing upright in studio) ---
  await page.evaluate(
    ({ camPos, camTarget }) => {
      const { engine, stage } = window.__pushbot;
      engine.reset();
      engine.setVelocityCommand(0, 0, 0);
      engine.updateParams({
        controlLatencyMs: 0,
        floorFriction: 1.0,
        actuatorStrength: 1.0,
        sensorNoiseStd: 0.0,
        counterfactualPreset: 'off',
        paused: false,
      });
      stage.setFixedCamera(camPos, camTarget);
      stage.updateFromSnapshot(engine.getSnapshot(), 1 / 30);
    },
    { camPos: FIXED_CAM_POS, camTarget: FIXED_CAM_TARGET }
  );

  for (let i = 0; i < 90; i++) {
    if (i > 0) await stepAndRenderOneFrame();
    await saveFrame();
  }

  return frameIdx;
}

function encodeVideoAndContactSheet(totalFrames, plates, hasBeat2) {
  const totalSec = totalFrames / FPS;
  const beat2End = hasBeat2 ? 8.0 : 4.0;

  const args = [
    '-y',
    '-framerate',
    String(FPS),
    '-i',
    path.join(FRAMES_DIR, 'frame_%04d.png'),
    '-i',
    plates.beat1_intro,
    '-i',
    plates.beat1_fall,
  ];

  let filterParts = [];
  let cur = '[0:v]';
  let nextIdx = 3;

  // Beat 1 intro: 0.0 to 1.05 s
  filterParts.push(`${cur}[1:v]overlay=0:0:enable='between(t,0,1.05)'[v1]`);
  cur = '[v1]';

  // Beat 1 fall: 1.05 to 4.0 s
  filterParts.push(`${cur}[2:v]overlay=0:0:enable='between(t,1.05,4.0)'[v2]`);
  cur = '[v2]';

  if (hasBeat2) {
    args.push('-i', plates.beat2_ice);
    const b2Idx = nextIdx++;
    filterParts.push(`${cur}[${b2Idx}:v]overlay=0:0:enable='between(t,4.0,8.0)'[v3]`);
    cur = '[v3]';
  }

  args.push('-i', plates.endcard);
  const endIdx = nextIdx++;
  filterParts.push(
    `${cur}[${endIdx}:v]overlay=0:0:enable='between(t,${beat2End.toFixed(2)},${totalSec.toFixed(2)})'[vout]`
  );

  args.push(
    '-filter_complex',
    filterParts.join(';'),
    '-map',
    '[vout]',
    '-r',
    String(FPS),
    '-c:v',
    'libx264',
    '-pix_fmt',
    'yuv420p',
    '-b:v',
    '9M',
    '-minrate',
    '9M',
    '-maxrate',
    '9M',
    '-bufsize',
    '18M',
    '-x264-params',
    'nal-hrd=cbr',
    '-movflags',
    '+faststart',
    '-an',
    OUTPUT_MP4
  );

  console.log('Encoding video with ffmpeg...');
  execFileSync('ffmpeg', args, { stdio: 'inherit' });

  // 2 fps contact sheet: totalSec * 2 frames -> e.g. 10.5 s = 21 frames -> 5x5 tile
  const cols = 5;
  const rows = Math.ceil((totalSec * 2) / cols);
  console.log(`Generating 2 fps contact sheet (${cols}x${rows})...`);
  execFileSync(
    'ffmpeg',
    [
      '-y',
      '-i',
      OUTPUT_MP4,
      '-vf',
      `fps=2,scale=270:-1,tile=${cols}x${rows}`,
      '-frames:v',
      '1',
      CONTACT_SHEET,
    ],
    { stdio: 'inherit' }
  );
}

async function main() {
  fs.mkdirSync(MEDIA_DIR, { recursive: true });
  const browser = await launchBrowser();

  try {
    const page = await browser.newPage({ viewport: VIEWPORT, deviceScaleFactor: 1 });
    page.on('pageerror', (err) => console.error('[pageerror]', err));
    page.on('console', (msg) => {
      if (msg.type() === 'error') console.error('[console.error]', msg.text());
    });

    console.log(`Loading ${PREVIEW_URL} ...`);
    await page.goto(PREVIEW_URL, { waitUntil: 'networkidle', timeout: 60000 });
    await page.waitForFunction(() => Boolean(window.__pushbot), { timeout: 60000 });

    // Pause rAF loop immediately for 100% deterministic stepping
    await page.evaluate(() => {
      window.__pushbot.setPaused(true);
    });

    const speeds = buildSpeeds(5.0, 12.0, 0.25);
    const slots = [0, 1, 2, 3];
    const rows = [
      'beat,speed_ms,impulse_ns,slot,flight_time_s,primary_upright_3s,ghost_fell,in_frame,ghost_slide_m,passed',
    ];

    const beat1Passed = [];
    console.log('Running Beat 1 take sweep (latency_36ms, torso)...');
    for (const speedMs of speeds) {
      for (const slot of slots) {
        const res = await evaluateTake(page, {
          beat: 1,
          preset: 'latency_36ms',
          target: 'torso',
          speedMs,
          slot,
        });
        rows.push(
          [
            1,
            res.speedMs.toFixed(2),
            res.impulseNs.toFixed(2),
            res.slot,
            res.flightTimeS.toFixed(3),
            res.primaryUpright3s,
            res.ghostFell,
            res.inFrame,
            res.ghostSlideM.toFixed(3),
            res.passed,
          ].join(',')
        );
        if (res.passed) {
          beat1Passed.push(res);
          console.log(
            `  [PASS B1] speed=${res.speedMs} slot=${res.slot} flight=${res.flightTimeS}s slide=${res.ghostSlideM}m`
          );
        }
      }
    }

    const beat2Passed = [];
    console.log('Running Beat 2 take sweep (ice_floor, knees)...');
    for (const speedMs of speeds) {
      for (const slot of slots) {
        const res = await evaluateTake(page, {
          beat: 2,
          preset: 'ice_floor',
          target: 'knees',
          speedMs,
          slot,
        });
        rows.push(
          [
            2,
            res.speedMs.toFixed(2),
            res.impulseNs.toFixed(2),
            res.slot,
            res.flightTimeS.toFixed(3),
            res.primaryUpright3s,
            res.ghostFell,
            res.inFrame,
            res.ghostSlideM.toFixed(3),
            res.passed,
          ].join(',')
        );
        if (res.passed) {
          beat2Passed.push(res);
          console.log(
            `  [PASS B2] speed=${res.speedMs} slot=${res.slot} flight=${res.flightTimeS}s slide=${res.ghostSlideM}m`
          );
        }
      }
    }

    fs.writeFileSync(TAKES_CSV, rows.join('\n') + '\n', 'utf8');
    console.log(`Wrote ${rows.length - 1} takes to ${TAKES_CSV}`);
    console.log(`Beat 1 passed: ${beat1Passed.length}, Beat 2 passed: ${beat2Passed.length}`);

    // Pick lowest speed that passes (tie-break by lowest ghost slide)
    const sortTakes = (a, b) => a.speedMs - b.speedMs || a.ghostSlideM - b.ghostSlideM;
    beat1Passed.sort(sortTakes);
    beat2Passed.sort(sortTakes);

    const beat1Win = beat1Passed[0] || null;
    const beat2Win = beat2Passed[0] || null;

    console.log('Winning Beat 1 take:', beat1Win);
    console.log('Winning Beat 2 take:', beat2Win);

    if (SWEEP_ONLY) {
      return;
    }

    if (!beat1Win) {
      throw new Error('No passing Beat 1 take found! Check media/takes.csv.');
    }

    const plates = await renderOverlayPlates(browser, [
      {
        id: 'beat1_intro',
        headline: 'Same robot. Same policy.',
        normalLabel: 'Normal',
        ghostLabel: '+36 ms delay',
      },
      {
        id: 'beat1_fall',
        headline: '36 ms of lag. It falls.',
        normalLabel: 'Normal: recovers',
        ghostLabel: '+36 ms: falls',
      },
      {
        id: 'beat2_ice',
        headline: 'Same push, icy floor.',
        normalLabel: 'Normal',
        ghostLabel: '0.30x ice',
      },
      {
        id: 'endcard',
        isEndCard: true,
      },
    ]);

    console.log('Capturing storyboard frames...');
    const totalFrames = await captureStoryboardFrames(page, beat1Win, beat2Win);
    console.log(`Captured ${totalFrames} frames (${(totalFrames / FPS).toFixed(2)} s).`);

    encodeVideoAndContactSheet(totalFrames, plates, Boolean(beat2Win));
    console.log(`Done! Output: ${OUTPUT_MP4}`);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
