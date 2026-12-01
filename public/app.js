import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const HAND_MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
// Pose segmentation only masks a detected person, so background objects
// (lamps, chairs, doorframes) don't leak into the cutout.
const POSE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";

const SOLID_BACKDROPS = { green: "#2fbf4a", void: "#07070a" };
const ACCENT = "#5dff7a";
const SHADOW_LIFT = 0.42; // shadow band brightness in the cel shading (0-1)
const hueAt = (now) => (now * 0.09) % 360; // hue drifts, so the trail walks the rainbow

// The cel shadow tone for a hue: the lit colour multiplied by SHADOW_LIFT.
// Outlines use it so the line art matches the figure's own shading.
function shadowColor(hue) {
  const s = 0.88, l = 0.62;
  const a = s * Math.min(l, 1 - l);
  const f = (n) => {
    const k = (n + hue / 30) % 12;
    return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  };
  const c = (v) => Math.round(v * SHADOW_LIFT * 255);
  return `rgb(${c(f(0))}, ${c(f(8))}, ${c(f(4))})`;
}
const CAPTURE_EVERY_MS = 55; // spacing between afterimages
const POOL_SIZE = 24;
const SEG_WIDTH = 512; // segmentation runs on a downscaled frame
const MASK_SMOOTHING = 0.45; // 0 = raw mask, higher = steadier but laggier edges
const MAX_SIDE = 1280; // cap processing size so big video files stay fast
const OUTLINE_DIRS = [
  [1, 0], [-1, 0], [0, 1], [0, -1],
  [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
];

const $ = (s) => document.querySelector(s);
const video = $("#video");
const stage = $("#stage");
const ctx = stage.getContext("2d");

// Canvas filters (used for cel shading) aren't available everywhere (older Safari).
const FILTERS_OK = (() => {
  const g = document.createElement("canvas").getContext("2d");
  g.filter = "blur(1px)";
  return g.filter === "blur(1px)";
})();

/* ---------- state ---------- */

// mode: "frame"  - open hands draw a frame, fists lock it, a snap releases it
//       "snap"   - a finger snap toggles the effect on the whole picture
//       "always" - effect always on, whole picture
const state = { trail: 14, bg: "anime", mode: "frame", mirror: true, hud: true };
const MODES = ["frame", "snap", "always"];
// Pinch-to-switch: pinch thumb + index, drag sideways to pick a mode, release to apply.
const menu = {
  open: false, hand: null, anchorX: 0, startIdx: 0, idx: 0,
  x: 0, y: 0, pinchFrames: 0, releaseFrames: 0, lastSeen: 0, closedAt: -Infinity,
};
const fx = { active: false, flash: 0 };
const frame = { phase: "idle", lockedAt: 0, cooldownUntil: 0, fistStreak: 0, history: [] };
const snapTrack = new Map();
let lastSnapAt = -Infinity;

let hands, pose;
let W = 0, H = 0, segW = 0, segH = 0, outlinePx = 3;
let segIn, segCtx, maskC, maskCtx, maskData, maskPrev;
let cut, cutCtx, sil, silCtx, cel, celCtx, scanPattern, vignette;
let fpsEma = 30, lastFrameAt = 0;
const pool = [];
let poolIdx = 0, frames = [], lastCapture = 0;

const box = { cur: null, target: null, presence: 0, lastSeen: -Infinity, palms: [] };
let lastVideoTime = -1, lastTs = 0;

/* ---------- setup ---------- */

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}

let fileset;
const poseState = { delegate: "GPU", emptyStreak: 0, swapping: false, frame: 0 };

const createHands = (delegate) =>
  HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: HAND_MODEL, delegate },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
    minTrackingConfidence: 0.6,
  });

const createPose = (delegate) =>
  PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: POSE_MODEL, delegate },
    runningMode: "VIDEO",
    numPoses: 1,
    outputSegmentationMasks: true,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

async function withFallback(create) {
  try {
    return [await create("GPU"), "GPU"];
  } catch (err) {
    console.warn("GPU delegate failed, falling back to CPU", err);
    return [await create("CPU"), "CPU"];
  }
}

async function loadModels() {
  fileset = await FilesetResolver.forVisionTasks(WASM);
  const [[h], [p, pd]] = await Promise.all([withFallback(createHands), withFallback(createPose)]);
  poseState.delegate = pd;
  return [h, p];
}

// Some GPUs can't read the pose mask back from WebGL (it comes back all zeros
// even though a person was found). Detect that and move pose to the CPU.
async function swapPoseToCpu() {
  poseState.swapping = true;
  console.warn("Pose mask empty on GPU; switching pose model to CPU");
  const next = await createPose("CPU");
  pose.close();
  pose = next;
  poseState.delegate = "CPU";
  poseState.swapping = false;
}

function maskIsEmpty(arr) {
  for (let i = 0; i < arr.length; i += 7) if (arr[i] > 0.01) return false;
  return true;
}

function setupBuffers() {
  const fit = Math.min(1, MAX_SIDE / Math.max(video.videoWidth, video.videoHeight));
  W = Math.round(video.videoWidth * fit);
  H = Math.round(video.videoHeight * fit);
  stage.width = W;
  stage.height = H;
  outlinePx = Math.max(2, Math.round(Math.max(W, H) / 320));
  segW = SEG_WIDTH;
  segH = Math.round((SEG_WIDTH * H) / W);
  segIn = makeCanvas(segW, segH);
  segCtx = segIn.getContext("2d");
  resizeMask(segW, segH);
  cut = makeCanvas(W, H);
  cutCtx = cut.getContext("2d");
  sil = makeCanvas(W, H);
  silCtx = sil.getContext("2d");
  cel = makeCanvas(Math.round(W / 2), Math.round(H / 2)); // shading is soft; half-res is plenty
  celCtx = cel.getContext("2d");
  pool.length = 0;
  for (let i = 0; i < POOL_SIZE; i++) pool.push(makeCanvas(W, H));
  frames = [];

  const lines = makeCanvas(1, Math.max(3, Math.round(H / 240)));
  const lg = lines.getContext("2d");
  lg.fillStyle = "rgba(0, 0, 0, 0.22)";
  lg.fillRect(0, 0, 1, 1);
  scanPattern = ctx.createPattern(lines, "repeat");
  vignette = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.35, W / 2, H / 2, Math.max(W, H) * 0.75);
  vignette.addColorStop(0, "rgba(0, 0, 0, 0)");
  vignette.addColorStop(1, "rgba(0, 0, 0, 0.5)");
}

function resizeMask(w, h) {
  maskC = makeCanvas(w, h);
  maskCtx = maskC.getContext("2d");
  maskData = maskCtx.createImageData(w, h);
  maskPrev = new Float32Array(w * h);
  const d = maskData.data;
  for (let i = 0; i < d.length; i += 4) d[i] = d[i + 1] = d[i + 2] = 255;
}

/* ---------- segmentation & afterimages ---------- */

// conf = null means "no person detected": fade the mask out.
function writeMask(conf, w, h) {
  if (w !== maskC.width || h !== maskC.height) resizeMask(w, h);
  const d = maskData.data;
  const a = MASK_SMOOTHING;
  for (let i = 0, j = 3; i < maskPrev.length; i++, j += 4) {
    const v = a * maskPrev[i] + (1 - a) * (conf ? conf[i] : 0);
    maskPrev[i] = v;
    // near-binary threshold: hard, anime-style silhouette edge
    const t = Math.min(1, Math.max(0, (v - 0.46) / 0.08));
    d[j] = t * 255;
  }
  maskCtx.putImageData(maskData, 0, 0);
}

function buildCutout(now) {
  cutCtx.globalCompositeOperation = "copy";
  cutCtx.drawImage(video, 0, 0, W, H);
  cutCtx.globalCompositeOperation = "destination-in";
  cutCtx.imageSmoothingEnabled = true;
  cutCtx.drawImage(maskC, 0, 0, W, H);
  cutCtx.globalCompositeOperation = "source-over";

  // solid silhouette in the current shadow tone, stamped around a figure as its outline
  silCtx.globalCompositeOperation = "copy";
  silCtx.drawImage(cut, 0, 0);
  silCtx.globalCompositeOperation = "source-in";
  silCtx.fillStyle = shadowColor(hueAt(now));
  silCtx.fillRect(0, 0, W, H);
  silCtx.globalCompositeOperation = "source-over";
}

// Two-tone cel shading: posterise the person's lighting into light/shadow,
// then colour both bands with one flat hue.
function buildCel(hue) {
  const cw = cel.width, ch = cel.height;
  celCtx.globalCompositeOperation = "copy";
  if (FILTERS_OK) {
    celCtx.filter = `blur(${Math.max(1, cw / 220)}px) grayscale(1) brightness(1.15) contrast(7)`;
    celCtx.drawImage(cut, 0, 0, cw, ch);
    celCtx.filter = "none";
    celCtx.globalCompositeOperation = "lighter"; // lift shadows to mid-grey
    celCtx.fillStyle = `rgba(255, 255, 255, ${SHADOW_LIFT})`;
    celCtx.fillRect(0, 0, cw, ch);
    celCtx.globalCompositeOperation = "multiply";
  } else {
    celCtx.drawImage(cut, 0, 0, cw, ch);
    celCtx.globalCompositeOperation = "source-in";
  }
  celCtx.fillStyle = `hsl(${hue}, 88%, 62%)`;
  celCtx.fillRect(0, 0, cw, ch);
  celCtx.globalCompositeOperation = "destination-in";
  celCtx.drawImage(cut, 0, 0, cw, ch);
  celCtx.globalCompositeOperation = "source-over";
}

function stampOutline(g) {
  for (const [dx, dy] of OUTLINE_DIRS) g.drawImage(sil, dx * outlinePx, dy * outlinePx);
}

function captureAfterimage(now) {
  if (now - lastCapture < CAPTURE_EVERY_MS) return;
  lastCapture = now;
  const c = pool[poolIdx];
  poolIdx = (poolIdx + 1) % POOL_SIZE;
  const g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  stampOutline(g);
  buildCel(hueAt(now));
  g.drawImage(cel, 0, 0, W, H);
  frames.push(c);
  if (frames.length > POOL_SIZE - 1) frames.shift();
}

/* ---------- hand gestures ---------- */

const px = (p) => ({ x: p.x * W, y: p.y * H });
const dist = (a, b) => Math.hypot((a.x - b.x) * W, (a.y - b.y) * H);

function palmCenter(lm) {
  const ids = [0, 5, 9, 13, 17];
  let x = 0, y = 0;
  for (const i of ids) {
    x += lm[i].x;
    y += lm[i].y;
  }
  return px({ x: x / ids.length, y: y / ids.length });
}

// A finger counts as curled when its tip is closer to the wrist than its knuckle.
function isFist(lm) {
  let curled = 0;
  for (const [tip, mcp] of [[8, 5], [12, 9], [16, 13], [20, 17]]) {
    if (dist(lm[tip], lm[0]) < dist(lm[mcp], lm[0]) * 1.1) curled++;
  }
  return curled === 4; // all four, so pointing or a peace sign won't lock
}

// Snap = thumb and middle fingertip pressed together with the middle finger
// fairly straight, then the tips fly apart while the middle finger slams into
// the palm. Fists don't trigger it: their middle finger is already curled.
function detectSnap(key, lm, now) {
  const scale = dist(lm[0], lm[9]) || 1;
  const pinch = dist(lm[4], lm[12]) / scale;
  const curl = dist(lm[12], lm[0]) / scale; // ~1.9 straight, <1 folded into palm
  let t = snapTrack.get(key);
  if (!t) snapTrack.set(key, (t = { since: 0, last: 0, curl: 0 }));

  if (pinch < 0.38) {
    if (!t.since) t.since = now;
    t.last = now;
    t.curl = Math.max(t.curl, curl);
    return false;
  }
  const recent = t.since && now - t.last < 260 && t.last - t.since >= 50;
  const fired = recent && t.curl > 1.2 && curl < t.curl - 0.3 && pinch > 0.55;
  if (fired || now - t.last > 260) {
    t.since = 0;
    t.curl = 0;
  }
  return fired;
}

// Prefer one left + one right hand so a single hand (or a false detection)
// can't form a frame on its own.
function pickPair(list) {
  const best = {};
  for (const h of list) if (!best[h.key] || h.score > best[h.key].score) best[h.key] = h;
  if (best.Left && best.Right) return [best.Left, best.Right];
  return list.slice(0, 2);
}

const pinchRatio = (lm) => dist(lm[4], lm[8]) / (dist(lm[0], lm[9]) || 1);
const pinchPoint = (lm) => px({ x: (lm[4].x + lm[8].x) / 2, y: (lm[4].y + lm[8].y) / 2 });
const screenX = (x) => (state.mirror ? W - x : x); // canvas x -> where it appears on screen

// Returns true while the mode picker is open.
function updatePinchMenu(list, now) {
  if (!menu.open) {
    const h = list.find((h) => pinchRatio(h.lm) < 0.28 && !isFist(h.lm));
    if (!h) {
      menu.pinchFrames = 0;
      return false;
    }
    if (++menu.pinchFrames < 4 || now - menu.closedAt < 600) return false;
    const p = pinchPoint(h.lm);
    Object.assign(menu, {
      open: true, hand: h.key, anchorX: screenX(p.x), x: p.x, y: p.y,
      startIdx: MODES.indexOf(state.mode), idx: MODES.indexOf(state.mode),
      pinchFrames: 0, releaseFrames: 0, lastSeen: now,
    });
    return true;
  }
  const h = list.find((h) => h.key === menu.hand);
  if (!h) {
    if (now - menu.lastSeen > 400) closeMenu(now);
    return true;
  }
  menu.lastSeen = now;
  const p = pinchPoint(h.lm);
  menu.x = p.x;
  menu.y = p.y;
  const steps = Math.round((screenX(p.x) - menu.anchorX) / (W * 0.1));
  menu.idx = Math.max(0, Math.min(MODES.length - 1, menu.startIdx + steps));
  if (pinchRatio(h.lm) > 0.45) {
    if (++menu.releaseFrames >= 2) closeMenu(now);
  } else {
    menu.releaseFrames = 0;
  }
  return true;
}

function closeMenu(now) {
  menu.open = false;
  menu.closedAt = now;
  if (MODES[menu.idx] !== state.mode) setMode(MODES[menu.idx]);
}

function setMode(mode) {
  state.mode = mode;
  resetEffect();
  fx.flash = 0.6;
  document.querySelectorAll("[data-mode]").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.mode === mode))
  );
}

function updateGestures(result, now) {
  const lms = result.landmarks || [];
  const hd = result.handedness || [];
  const list = lms.map((lm, i) => {
    const c = hd[i] && hd[i][0];
    return { lm, key: c ? c.categoryName : String(i), score: c ? c.score : 0 };
  });

  // While picking a mode, freeze everything else so the pinch can't
  // also move the frame or count as a snap.
  if (updatePinchMenu(list, now)) {
    box.palms = [];
    frame.fistStreak = 0;
    return;
  }

  let snapped = false;
  for (const h of list) if (detectSnap(h.key, h.lm, now)) snapped = true;
  if (snapped) onSnap(now);

  if (state.mode !== "frame") {
    box.palms = [];
    return;
  }
  const pair = pickPair(list);
  box.palms = frame.phase === "locked" ? [] : pair.map((h) => palmCenter(h.lm));
  if (frame.phase === "locked" || now < frame.cooldownUntil) return;
  if (pair.length < 2) {
    frame.fistStreak = 0;
    return;
  }

  const [a, b] = box.palms;
  const min = Math.min(W, H) * 0.12;
  let x0 = Math.min(a.x, b.x), x1 = Math.max(a.x, b.x);
  let y0 = Math.min(a.y, b.y), y1 = Math.max(a.y, b.y);
  if (x1 - x0 < min) { const c = (x0 + x1) / 2; x0 = c - min / 2; x1 = c + min / 2; }
  if (y1 - y0 < min) { const c = (y0 + y1) / 2; y0 = c - min / 2; y1 = c + min / 2; }
  box.target = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  box.lastSeen = now;
  frame.phase = "tracking";

  frame.fistStreak = pair.every((h) => isFist(h.lm)) ? frame.fistStreak + 1 : 0;
  if (frame.fistStreak >= 3 && box.presence > 0.5) lockFrame(now);
}

function lockFrame(now) {
  // Closing your hands shifts the palm centres, so lock to where the frame
  // was a moment before the fists formed.
  const past = frame.history.find((e) => e.t >= now - 220);
  box.target = { ...(past ? past.r : box.cur) };
  frame.phase = "locked";
  frame.lockedAt = now;
  frame.fistStreak = 0;
  fx.flash = 1;
}

function onSnap(now) {
  if (now - lastSnapAt < 700) return;
  lastSnapAt = now;
  if (state.mode === "frame") {
    if (frame.phase === "idle" || now - frame.lockedAt < 500) return;
    frame.phase = "idle";
    frame.cooldownUntil = now + 1200; // don't instantly redraw while hands are still up
    box.lastSeen = -Infinity;
    fx.flash = 0.7;
  } else if (state.mode === "snap") {
    fx.active = !fx.active;
    fx.flash = fx.active ? 1 : 0.5;
  }
}

function animateBox(now) {
  const full = state.mode !== "frame";
  let visible;
  if (full) {
    box.target = { x: 0, y: 0, w: W, h: H };
    visible = state.mode === "always" || fx.active;
  } else {
    if (frame.phase === "tracking" && now - box.lastSeen > 350) frame.phase = "idle";
    visible = frame.phase !== "idle";
  }
  box.presence += ((visible ? 1 : 0) - box.presence) * (visible ? 0.2 : 0.16);
  fx.flash *= 0.86;
  if (!box.target) return;
  if (!box.cur || box.presence < 0.05) {
    box.cur = { ...box.target };
    return;
  }
  // Adaptive smoothing: jitter is damped hard, deliberate moves follow quickly.
  const scale = Math.min(W, H);
  for (const key of ["x", "y", "w", "h"]) {
    const d = box.target[key] - box.cur[key];
    const k = full ? 0.2 : Math.min(0.55, 0.06 + Math.abs(d) / (scale * 0.25));
    box.cur[key] += d * k;
  }
  if (frame.phase === "tracking") {
    frame.history.push({ t: now, r: { ...box.cur } });
    while (frame.history.length && frame.history[0].t < now - 600) frame.history.shift();
  }
}

/* ---------- render ---------- */

function setView() {
  if (state.mirror) ctx.setTransform(-1, 0, 0, 1, W, 0);
  else ctx.setTransform(1, 0, 0, 1, 0, 0);
}

function drawBackdrop(b, p) {
  if (state.bg === "anime") {
    // Edgerunners-style: the world stays visible but drained to a green wash
    ctx.globalCompositeOperation = "color";
    ctx.globalAlpha = p * 0.85;
    ctx.fillStyle = "hsl(142, 72%, 46%)";
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = p;
    ctx.fillStyle = "rgba(0, 22, 10, 0.32)";
    ctx.fillRect(b.x, b.y, b.w, b.h);
    ctx.globalAlpha = p * 0.6;
    ctx.fillStyle = scanPattern;
    ctx.fillRect(b.x, b.y, b.w, b.h);
  } else if (SOLID_BACKDROPS[state.bg]) {
    ctx.globalAlpha = p;
    ctx.fillStyle = SOLID_BACKDROPS[state.bg];
    ctx.fillRect(b.x, b.y, b.w, b.h);
  }
  ctx.globalAlpha = 1;
}

function render() {
  setView(); // mirrored for the webcam, as-is for video files
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
  ctx.drawImage(video, 0, 0, W, H);

  const p = box.presence;
  const b = box.cur;
  if (b && p > 0.01) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(b.x, b.y, b.w, b.h);
    ctx.clip();

    drawBackdrop(b, p);

    const list = frames.slice(-state.trail);
    const n = list.length;
    for (let i = 0; i < n; i++) {
      ctx.globalAlpha = p * (0.55 + 0.45 * ((i + 1) / n));
      ctx.drawImage(list[i], 0, 0);
    }
    ctx.globalAlpha = p;
    stampOutline(ctx);
    ctx.drawImage(cut, 0, 0);

    if (fx.flash > 0.02) {
      ctx.globalCompositeOperation = "lighter";
      ctx.globalAlpha = 1;
      ctx.fillStyle = `rgba(120, 255, 170, ${fx.flash * 0.45})`;
      ctx.fillRect(b.x, b.y, b.w, b.h);
      ctx.globalCompositeOperation = "source-over";
    }
    ctx.restore();

    if (state.mode === "frame") drawFrame(b, p, frame.phase === "locked");
    else if (state.mode === "snap" && !state.hud) drawLabel("SANDEVISTAN // ENGAGED", p);
  }

  if (state.mode === "frame") drawPalms();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  drawHud();
  drawGlitch();
}

/* ---------- cyberpunk HUD (drawn on the canvas so it's in recordings) ---------- */

const HUD = {
  yellow: "#f3e600",
  cyan: "#00f0ff",
  red: "#ff2a6d",
  dimYellow: "rgba(243, 230, 0, 0.45)",
  dimCyan: "rgba(0, 240, 255, 0.5)",
  ink: "#0b0a12",
};
const DISPLAY_FONT = 'Rajdhani, "JetBrains Mono", sans-serif';
const MONO_FONT = '"JetBrains Mono", ui-monospace, monospace';

function drawHud() {
  if (!state.hud) return;
  const u = Math.min(W, H) / 360;
  const m = 10 * u, c = 16 * u;
  const x0 = m, y0 = m, x1 = W - m, y1 = H - m;
  ctx.globalCompositeOperation = "source-over";

  ctx.fillStyle = vignette;
  ctx.fillRect(0, 0, W, H);
  ctx.globalAlpha = 0.3;
  ctx.fillStyle = scanPattern;
  ctx.fillRect(0, 0, W, H);
  ctx.globalAlpha = 1;

  // dark halo so HUD text stays readable over bright afterimages
  ctx.shadowColor = "rgba(0, 0, 0, 0.9)";
  ctx.shadowBlur = 5 * u;

  // chamfered border: cut corners top-left and bottom-right
  ctx.strokeStyle = HUD.yellow;
  ctx.lineWidth = Math.max(1, 1.2 * u);
  ctx.globalAlpha = 0.85;
  ctx.beginPath();
  ctx.moveTo(x0 + c, y0);
  ctx.lineTo(x1, y0);
  ctx.lineTo(x1, y1 - c);
  ctx.lineTo(x1 - c, y1);
  ctx.lineTo(x0, y1);
  ctx.lineTo(x0, y0 + c);
  ctx.closePath();
  ctx.stroke();
  ctx.globalAlpha = 1;

  // accent bars and chamfer wedges
  ctx.fillStyle = HUD.yellow;
  ctx.fillRect(x0 + c + 4 * u, y0 - 1.5 * u, 72 * u, 3 * u);
  wedge(x0, y0 + c, x0 + c, y0, 4 * u);
  ctx.fillStyle = HUD.cyan;
  ctx.fillRect(x1 - c - 76 * u, y1 - 1.5 * u, 72 * u, 3 * u);
  wedge(x1, y1 - c, x1 - c, y1, -4 * u);

  // ruler ticks down the left edge and along the top right
  ctx.fillStyle = HUD.dimYellow;
  for (let i = 0; i < 9; i++) {
    ctx.fillRect(x0 + 3 * u, y0 + c + 16 * u + i * 7 * u, (i % 4 === 0 ? 9 : 4) * u, Math.max(1, 0.8 * u));
  }
  ctx.fillStyle = HUD.dimCyan;
  for (let i = 0; i < 12; i++) {
    ctx.fillRect(x1 - 30 * u - i * 5 * u, y0 + 3 * u, Math.max(1, 0.8 * u), (i % 4 === 0 ? 7 : 3.5) * u);
  }

  // top-left: feed id
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillStyle = HUD.yellow;
  ctx.font = `700 ${10 * u}px ${DISPLAY_FONT}`;
  ctx.fillText("OPTIC.FEED // 01", x0 + c + 4 * u, y0 + 6 * u);
  ctx.fillStyle = HUD.dimYellow;
  ctx.font = `500 ${6 * u}px ${MONO_FONT}`;
  ctx.fillText(`${W}x${H} · ${Math.round(fpsEma)} FPS · ${state.mirror ? "CAM" : "FILE"}`, x0 + c + 4 * u, y0 + 18 * u);

  // top-right: clock
  const d = new Date();
  ctx.textAlign = "right";
  ctx.fillStyle = HUD.cyan;
  ctx.font = `700 ${10 * u}px ${DISPLAY_FONT}`;
  ctx.fillText(d.toTimeString().slice(0, 8), x1 - 6 * u, y0 + 12 * u);
  ctx.fillStyle = HUD.dimCyan;
  ctx.font = `500 ${6 * u}px ${MONO_FONT}`;
  ctx.fillText("NEURAL LINK · STABLE", x1 - 6 * u, y0 + 24 * u);

  // bottom-right: sandevistan status + charge meter
  const engaged = box.presence > 0.5;
  ctx.fillStyle = engaged ? HUD.red : HUD.yellow;
  ctx.font = `700 ${9 * u}px ${DISPLAY_FONT}`;
  ctx.textBaseline = "bottom";
  ctx.fillText(`SANDEVISTAN · ${engaged ? "ENGAGED" : "STANDBY"}`, x1 - c - 2 * u, y1 - 13 * u);
  const segs = 14, sw = 5 * u, sg = 1.6 * u, filled = Math.round(box.presence * segs);
  for (let i = 0; i < segs; i++) {
    const sx = x1 - c - 2 * u - (segs - i) * (sw + sg) + sg;
    ctx.fillStyle = i < filled ? (engaged ? HUD.red : HUD.yellow) : "rgba(255, 255, 255, 0.12)";
    ctx.fillRect(sx, y1 - 10 * u, sw, 3.5 * u);
  }

  drawModeSelector(x0 + 6 * u, y1 - 6 * u, u);
  if (menu.open) drawPinchCursor(u);
  ctx.shadowBlur = 0;
  ctx.shadowColor = "transparent";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
}

// Thick band along a chamfered corner, from A to B, `t` thick (sign = which side).
function wedge(ax, ay, bx, by, t) {
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  ctx.lineTo(bx, by);
  ctx.lineTo(bx, by + t);
  ctx.lineTo(ax + t, ay);
  ctx.closePath();
  ctx.fill();
}

function drawModeSelector(x, yBottom, u) {
  const labels = ["FRAME", "SNAP", "ALWAYS"];
  const cw = 40 * u, ch = 13 * u, gap = 3 * u, y = yBottom - ch;
  const sel = menu.open ? menu.idx : MODES.indexOf(state.mode);
  const accent = menu.open ? HUD.cyan : HUD.yellow;

  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.font = `500 ${6 * u}px ${MONO_FONT}`;
  ctx.fillStyle = menu.open ? HUD.cyan : HUD.dimYellow;
  ctx.fillText(menu.open ? "DRAG ◀ ▶ · RELEASE TO SET" : "PINCH TO SWITCH MODE", x, y - 3 * u);

  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `700 ${8 * u}px ${DISPLAY_FONT}`;
  ctx.lineWidth = Math.max(1, u);
  for (let i = 0; i < labels.length; i++) {
    const cx = x + i * (cw + gap);
    if (i === sel) {
      ctx.fillStyle = accent;
      ctx.fillRect(cx, y, cw, ch);
      ctx.fillStyle = HUD.ink;
    } else {
      ctx.strokeStyle = accent;
      ctx.globalAlpha = 0.55;
      ctx.strokeRect(cx, y, cw, ch);
      ctx.globalAlpha = 1;
      ctx.fillStyle = accent;
    }
    ctx.fillText(labels[i], cx + cw / 2, y + ch / 2 + 0.5 * u);
  }
}

function drawPinchCursor(u) {
  const x = screenX(menu.x), y = menu.y, r = 9 * u;
  ctx.strokeStyle = HUD.cyan;
  ctx.lineWidth = Math.max(1, 1.4 * u);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.moveTo(x - r * 1.7, y);
  ctx.lineTo(x - r * 1.1, y);
  ctx.moveTo(x + r * 1.1, y);
  ctx.lineTo(x + r * 1.7, y);
  ctx.stroke();
  ctx.fillStyle = HUD.cyan;
  ctx.font = `700 ${8 * u}px ${DISPLAY_FONT}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(MODES[menu.idx].toUpperCase(), x, y - r - 3 * u);
}

// Brief horizontal slice displacement when the effect engages or releases.
function drawGlitch() {
  if (fx.flash < 0.3) return;
  const u = Math.min(W, H) / 360;
  for (let k = 0; k < 4; k++) {
    const y = Math.random() * H;
    const h = (3 + Math.random() * 16) * u;
    const dx = (Math.random() - 0.5) * 28 * u * fx.flash;
    ctx.drawImage(stage, 0, y, W, h, dx, y, W, h);
  }
}

function drawFrame(b, p, locked) {
  const s = Math.max(1.5, W / 640);
  ctx.globalAlpha = p;
  ctx.strokeStyle = ACCENT;
  ctx.lineWidth = s;
  ctx.setLineDash(locked ? [] : [6 * s, 5 * s]);
  ctx.strokeRect(b.x, b.y, b.w, b.h);
  ctx.setLineDash([]);

  const L = Math.min(b.w, b.h) * 0.12;
  ctx.lineWidth = s * (locked ? 4 : 2.5);
  ctx.beginPath();
  for (const [cx, cy, dx, dy] of [
    [b.x, b.y, 1, 1],
    [b.x + b.w, b.y, -1, 1],
    [b.x, b.y + b.h, 1, -1],
    [b.x + b.w, b.y + b.h, -1, -1],
  ]) {
    ctx.moveTo(cx + dx * L, cy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx, cy + dy * L);
  }
  ctx.stroke();

  // label (drawn un-mirrored so it reads correctly)
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const fs = Math.round(11 * s);
  ctx.font = `600 ${fs}px "JetBrains Mono", ui-monospace, monospace`;
  ctx.fillStyle = ACCENT;
  ctx.textBaseline = "bottom";
  const text = locked ? "SANDEVISTAN // LOCKED" : "SANDEVISTAN // READY";
  ctx.fillText(text, state.mirror ? W - b.x - b.w : b.x, b.y - fs * 0.5);
  setView();
  ctx.globalAlpha = 1;
}

function drawLabel(text, p) {
  const s = Math.max(1.5, W / 640);
  const fs = Math.round(11 * s);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = p;
  ctx.font = `600 ${fs}px "JetBrains Mono", ui-monospace, monospace`;
  ctx.fillStyle = ACCENT;
  ctx.textBaseline = "top";
  ctx.fillText(text, fs * 1.4, fs * 1.4);
  setView();
  ctx.globalAlpha = 1;
}

function drawPalms() {
  const r = Math.max(4, W / 200);
  ctx.fillStyle = ACCENT;
  for (const pt of box.palms) {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
    ctx.fill();
  }
}

/* ---------- loop ---------- */

function loop(now) {
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const ts = Math.max(now, lastTs + 1);
    lastTs = ts;

    // On CPU, run pose every other frame; mask smoothing hides the gap.
    poseState.frame++;
    const runPose = !poseState.swapping && (poseState.delegate === "GPU" || poseState.frame % 2 === 0);
    if (runPose) {
      segCtx.drawImage(video, 0, 0, segW, segH);
      pose.detectForVideo(segIn, ts, (res) => {
        const m = res.segmentationMasks && res.segmentationMasks[0];
        if (!m) return writeMask(null, maskC.width, maskC.height);
        const arr = m.getAsFloat32Array();
        if (poseState.delegate === "GPU" && res.landmarks.length && maskIsEmpty(arr)) {
          if (++poseState.emptyStreak > 5) swapPoseToCpu();
        } else {
          poseState.emptyStreak = 0;
        }
        writeMask(arr, m.width, m.height);
      });
    }
    updateGestures(hands.detectForVideo(video, ts), now); // always: pinch switches modes

    if (lastFrameAt) fpsEma += (1000 / Math.max(1, now - lastFrameAt) - fpsEma) * 0.05;
    lastFrameAt = now;

    buildCutout(now);
    captureAfterimage(now);
  }
  animateBox(now);
  render();
  updateHint();
  requestAnimationFrame(loop);
}

/* ---------- UI ---------- */

const hint = $("#hint");
function hintText() {
  if (state.mode === "frame") {
    if (frame.phase === "locked") return "Snap your fingers to release · or press Space";
    if (frame.phase === "tracking") return "Make two fists to lock the frame";
    return "Open both hands to draw a frame";
  }
  if (state.mode === "snap") {
    return fx.active ? "Snap again to deactivate" : "Snap your fingers to activate · or press Space";
  }
  return "";
}

function updateHint() {
  const text = hintText();
  if (hint.dataset.text !== text) {
    hint.dataset.text = text;
    if (text) hint.textContent = text;
  }
  hint.classList.toggle("show", !!text);
}

function showError(msg) {
  $("#error").textContent = msg;
  $("#error").hidden = false;
}

let modelsReady = null;
let looping = false;

function setBusy(busy, label) {
  const btn = $("#start");
  btn.disabled = busy;
  $("#pickFile").disabled = busy;
  btn.querySelector("span").textContent = label;
}

function resetEffect() {
  box.cur = box.target = null;
  box.presence = 0;
  box.lastSeen = -Infinity;
  frame.phase = "idle";
  frame.fistStreak = 0;
  frame.history = [];
  fx.active = false;
  snapTrack.clear();
}

// source: { camera: true } for the webcam, or { file } for an uploaded video
async function start(source) {
  stopRecording(); // the canvas may resize for the new source
  setBusy(true, "Loading models…");
  $("#error").hidden = true;

  try {
    modelsReady ||= loadModels().catch((e) => {
      modelsReady = null; // allow a retry if the download failed
      throw e;
    });
    let feed;
    if (source.file) {
      feed = { src: URL.createObjectURL(source.file) };
    } else {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("This browser can't access the camera. Try Chrome, Edge or Safari over HTTPS.");
      }
      feed = {
        stream: await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        }),
      };
    }
    [hands, pose] = await modelsReady;

    if (video.srcObject) video.srcObject.getTracks().forEach((t) => t.stop());
    if (video.src) URL.revokeObjectURL(video.src);
    video.srcObject = feed.stream || null;
    if (feed.src) video.src = feed.src;
    else video.removeAttribute("src");
    video.loop = !!feed.src;
    state.mirror = !feed.src;
    await new Promise((r) => (video.readyState >= 1 ? r() : (video.onloadedmetadata = r)));
    await video.play();

    setupBuffers();
    resetEffect();
    lastVideoTime = -1;
    document.body.classList.add("running");
    if (!looping) {
      looping = true;
      requestAnimationFrame(loop);
    }
  } catch (err) {
    console.error(err);
    const denied = err && (err.name === "NotAllowedError" || err.name === "SecurityError");
    showError(
      denied
        ? "Camera access was blocked. Allow it in your browser's site settings, or use a video file instead."
        : "Couldn't start: " + (err?.message || err)
    );
  } finally {
    setBusy(false, "Start camera");
  }
}

$("#start").addEventListener("click", () => start({ camera: true }));
$("#pickFile").addEventListener("click", () => $("#file").click());
$("#swapSource").addEventListener("click", () => $("#file").click());
$("#file").addEventListener("change", (e) => {
  const file = e.target.files && e.target.files[0];
  e.target.value = "";
  if (file) start({ file });
});

// Space works as a snap: handy for video files or when the snap isn't caught.
window.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || !document.body.classList.contains("running")) return;
  if (e.target instanceof HTMLInputElement) return;
  e.preventDefault();
  lastSnapAt = -Infinity;
  onSnap(performance.now());
});

/* ---------- recording ---------- */

const rec = { recorder: null, chunks: [], startedAt: 0, timer: 0, ext: "webm" };
const MAX_CLIP_MS = 60_000;

function pickMime() {
  const options = [
    ["video/mp4;codecs=avc1", "mp4"],
    ["video/mp4", "mp4"],
    ["video/webm;codecs=vp9", "webm"],
    ["video/webm;codecs=vp8", "webm"],
    ["video/webm", "webm"],
  ];
  for (const [type, ext] of options) {
    if (window.MediaRecorder?.isTypeSupported?.(type)) return { type, ext };
  }
  return null;
}

function startRecording() {
  const mime = pickMime();
  if (!mime || !stage.captureStream) {
    showToast("Recording isn't supported in this browser");
    return;
  }
  const stream = stage.captureStream(30);
  rec.recorder = new MediaRecorder(stream, { mimeType: mime.type, videoBitsPerSecond: 8_000_000 });
  rec.ext = mime.ext;
  rec.chunks = [];
  rec.recorder.ondataavailable = (e) => e.data.size && rec.chunks.push(e.data);
  rec.recorder.onstop = () => {
    const blob = new Blob(rec.chunks, { type: mime.type.split(";")[0] });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `sandevistan-${Date.now()}.${rec.ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    stream.getTracks().forEach((t) => t.stop());
  };
  rec.recorder.start(250);
  rec.startedAt = performance.now();
  $("#record").setAttribute("aria-pressed", "true");
  $("#record").title = "Stop recording";
  document.body.classList.add("recording");
  tickTimer();
}

function stopRecording() {
  if (!rec.recorder) return;
  rec.recorder.stop();
  rec.recorder = null;
  clearTimeout(rec.timer);
  $("#record").setAttribute("aria-pressed", "false");
  $("#record").title = "Record clip";
  document.body.classList.remove("recording");
}

function tickTimer() {
  const ms = performance.now() - rec.startedAt;
  if (ms >= MAX_CLIP_MS) return stopRecording();
  const s = Math.floor(ms / 1000);
  $("#recTime").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  rec.timer = setTimeout(tickTimer, 250);
}

$("#record").addEventListener("click", () => (rec.recorder ? stopRecording() : startRecording()));

let toastTimer = 0;
function showToast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 2500);
}

/* ---------- toolbar ---------- */

$("#trail").addEventListener("input", (e) => {
  state.trail = +e.target.value;
  $("#trailVal").textContent = state.trail;
});

function wireSegmented(attr, apply) {
  const buttons = document.querySelectorAll(`[${attr}]`);
  for (const el of buttons) {
    el.addEventListener("click", () => {
      apply(el.getAttribute(attr));
      buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === el)));
      el.blur(); // keep Space free for snapping
    });
  }
}

wireSegmented("data-bg", (v) => (state.bg = v));
wireSegmented("data-mode", setMode);

$("#hudToggle").addEventListener("click", (e) => {
  state.hud = !state.hud;
  e.currentTarget.setAttribute("aria-pressed", String(state.hud));
  e.currentTarget.blur();
});

$("#snap").addEventListener("click", () => {
  stage.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `sandevistan-${Date.now()}.png`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, "image/png");
  const f = $("#flash");
  f.classList.remove("go");
  void f.offsetWidth;
  f.classList.add("go");
});

$("#fullscreen").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen?.();
});

// Open with ?debug to poke at gesture state from the console while tuning.
if (new URLSearchParams(location.search).has("debug")) {
  window.__sv = { state, menu, frame, fx, box, setMode, onSnap };
}
