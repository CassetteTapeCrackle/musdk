// Firm jelly pill: the rest shape is the exact stadium SDF, and every deformation is a smooth
// area-preserving warp of it, so the silhouette never gains facets or corners.
//
// Warp, forward (rest point q to screen point x):
//   x = exp(E) * Flow(q) + T
// Flow is the time-1 flow of a smooth velocity field (grab brush plus a gentle contraction toward
// the pill's spine), so it is a smooth bijection that can never fold or crease. The contraction
// amount is solved every frame so the flow keeps the rest area exactly. exp(E) is a traceless
// strain (det = 1) and T a shift, both area-neutral.
// The shader runs the inverse: q = Flow^-1(exp(-E) * (x - T)), then d = sdPill(q).
//
// Dynamics: three stiff, underdamped modes (brush lobe, body quadrupole, body shift) with
// surface-tension-like restoring springs: the grabbed lobe snaps back at ~9 Hz and hands its
// momentum to the whole body, which rings at ~6 Hz and settles in well under a second.

/**
 * @typedef {object} JellyWarp
 * @property {boolean} active
 * @property {number} cx brush center on the rest outline, px from the pill center (y down)
 * @property {number} cy
 * @property {number} nx brush frame: outward unit normal of the outline at the center
 * @property {number} ny
 * @property {number} dx brush displacement amplitude, px
 * @property {number} dy
 * @property {number} depth brush reach into the body along the normal, px
 * @property {number} span brush reach along the outline, px
 * @property {number} curl 0..1: share of the area kept locally by narrowing the flanks
 * @property {number} squeeze contraction rate toward the spine that returns the rest of the area
 * @property {number} spineX half length of the pill's spine (stadium centers), px
 * @property {number} spineY
 * @property {number} spineSoft rounding of the spine ends, px
 * @property {number} squeezeDepth squeeze falloff into the body, px
 * @property {number} squeezeSpan squeeze falloff along the outline, px
 * @property {number} strainC traceless strain [[c, s], [s, -c]]
 * @property {number} strainS
 * @property {number} shiftX whole-body shift, px
 * @property {number} shiftY
 */

/** Integration steps of the brush flow. The shader uses the same count. */
export const FLOW_STEPS = 4;

export function sdPill(x, y, hw, hh, r) {
  const qx = Math.abs(x) - hw + r;
  const qy = Math.abs(y) - hh + r;
  return Math.min(Math.max(qx, qy), 0) + Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) - r;
}

// Smooth clamp of v to [-half, half]; plain v - clamp would put a crease in the flow.
function softClamp(v, half, soft) {
  return 0.5 * (Math.hypot(v + half, soft) - Math.hypot(v - half, soft));
}

// Velocity of the warp at (px, py). The grab brush moves material along D under a Gaussian K that
// reaches `depth` into the body and `span` along the outline. Its `curl` share adds the curl of
// the stream function (D x r) * K, which is divergence-free: material beside the lobe converges
// on the pull axis, so the adjacent flanks narrow as the lobe stretches. The squeeze term pulls
// the outline toward the spine, mostly around the lobe, to give back the area the lobe still adds.
function warpVelocity(w, px, py, out) {
  const rx = px - w.cx;
  const ry = py - w.cy;
  const s = rx * w.nx + ry * w.ny; // along the normal
  const t = ry * w.nx - rx * w.ny; // along the outline
  const invA2 = 1 / (w.depth * w.depth);
  const invB2 = 1 / (w.span * w.span);
  const k = Math.exp(-0.5 * (s * s * invA2 + t * t * invB2));
  const cross = (w.dx * ry - w.dy * rx) * w.curl;
  // (D x r) * rot90(grad K) / K, written in the brush frame.
  const along = -t * invB2; // component on the normal
  const across = s * invA2; // component on the tangent (-ny, nx)
  const squeeze =
    w.squeeze *
    Math.exp(-0.5 * ((s * s) / (w.squeezeDepth * w.squeezeDepth) + (t * t) / (w.squeezeSpan * w.squeezeSpan)));
  const gx = px - softClamp(px, w.spineX, w.spineSoft);
  const gy = py - softClamp(py, w.spineY, w.spineSoft);
  out[0] = k * (w.dx + cross * (along * w.nx - across * w.ny)) - squeeze * gx;
  out[1] = k * (w.dy + cross * (along * w.ny + across * w.nx)) - squeeze * gy;
}

// Midpoint RK2 integration of the warp flow for time `sign` (1 forward, -1 inverse).
function flow(w, x, y, sign, steps) {
  const h = sign / steps;
  const v = new Float64Array(2);
  for (let i = 0; i < steps; i++) {
    warpVelocity(w, x, y, v);
    const mx = x + 0.5 * h * v[0];
    const my = y + 0.5 * h * v[1];
    warpVelocity(w, mx, my, v);
    x += h * v[0];
    y += h * v[1];
  }
  return [x, y];
}

// exp(k * E) applied to (x, y), with E = [[c, s], [s, -c]]: cosh(m) I + sinh(m) / m * E.
function applyStrain(w, x, y, k) {
  const m = Math.hypot(w.strainC, w.strainS);
  if (m < 1e-9) return [x, y];
  const ch = Math.cosh(m);
  const sh = (k * Math.sinh(m)) / m;
  return [ch * x + sh * (w.strainC * x + w.strainS * y), ch * y + sh * (w.strainS * x - w.strainC * y)];
}

/** Rest point to screen point. */
export function warpForward(w, x, y, steps = FLOW_STEPS) {
  const [bx, by] = flow(w, x, y, 1, steps);
  const [sx, sy] = applyStrain(w, bx, by, 1);
  return [sx + w.shiftX, sy + w.shiftY];
}

/** Screen point to rest point: exactly what the shader computes per pixel. */
export function warpBack(w, x, y, steps = FLOW_STEPS) {
  const [sx, sy] = applyStrain(w, x - w.shiftX, y - w.shiftY, -1);
  return flow(w, sx, sy, -1, steps);
}

function createSpring() {
  return { x: 0, y: 0, vx: 0, vy: 0 };
}

function stepSpring(s, tx, ty, hz, zeta, dt) {
  const omega = 2 * Math.PI * hz;
  const k = omega * omega;
  const c = 2 * zeta * omega;
  s.vx += (k * (tx - s.x) - c * s.vx) * dt;
  s.vy += (k * (ty - s.y) - c * s.vy) * dt;
  s.x += s.vx * dt;
  s.y += s.vy * dt;
}

function springEnergy(s) {
  return Math.abs(s.x) + Math.abs(s.y) + 0.02 * (Math.abs(s.vx) + Math.abs(s.vy));
}

function resetSpring(s) {
  s.x = s.y = s.vx = s.vy = 0;
}

// Tuning. Frequencies in Hz, damping ratios unitless, lengths as a share of the half height.
const DRAG_HZ = 10;
const DRAG_ZETA = 0.85;
const LOBE_HZ = 9;
const LOBE_ZETA = 0.2;
const BODY_HZ = 6;
const BODY_ZETA = 0.13;
const SHIFT_HZ = 7;
const SHIFT_ZETA = 0.55;
const MAX_PULL = 0.55; // surface tension caps the stretch
const BRUSH_DEPTH = 0.9;
const BRUSH_SPAN = 1.7;
const BRUSH_CURL = 0.25;
const SQUEEZE_DEPTH = 1.1;
const SQUEEZE_SPAN = 2.5;
const SEARCH_REACH = 1.25; // how far along the outline the stretch may slide to face the pointer
const PULL_SOFTNESS_PX = 56; // pointer travel where surface tension starts to win
const BODY_GIVE = 0.07; // share of the lobe pull the whole body follows
const PUSH_SHARE = 0.5; // pushing inward deforms less than pulling outward
const RELEASE_RING = 0.14; // body compression handed over on release, per unit lobe strain
const OUTLINE_SAMPLES = 192;

export class JellyBody {
  /** @type {JellyWarp} */
  warp = {
    active: false,
    cx: 0,
    cy: 0,
    nx: 0,
    ny: -1,
    dx: 0,
    dy: 0,
    depth: 20,
    span: 30,
    curl: BRUSH_CURL,
    squeeze: 0,
    spineX: 0,
    spineY: 0,
    spineSoft: 8,
    squeezeDepth: 26,
    squeezeSpan: 60,
    strainC: 0,
    strainS: 0,
    shiftX: 0,
    shiftY: 0,
  };

  #hw = 40;
  #hh = 24;
  #r = 24;
  #minHalf = 24;
  #outline = new Float64Array(OUTLINE_SAMPLES * 4); // x, y, nx, ny
  #restPolyArea = 1;
  #dragging = false;
  #grabX = 0;
  #grabY = 0;
  #centerTargetX = 0;
  #centerTargetY = 0;
  #pullTargetX = 0;
  #pullTargetY = 0;
  #lobe = createSpring();
  #body = createSpring();
  #shift = createSpring();

  constructor(width = 120, height = 48, radius = 24) {
    this.rebuild(width, height, radius);
  }

  rebuild(width, height, radius) {
    this.#hw = Math.max(8, width * 0.5);
    this.#hh = Math.max(8, height * 0.5);
    this.#r = Math.max(2, Math.min(radius, this.#hw, this.#hh));
    this.#minHalf = Math.min(this.#hw, this.#hh);
    const w = this.warp;
    w.depth = this.#minHalf * BRUSH_DEPTH;
    w.span = this.#minHalf * BRUSH_SPAN;
    w.spineX = this.#hw - this.#r;
    w.spineY = this.#hh - this.#r;
    w.spineSoft = this.#r * 0.35;
    w.squeezeDepth = this.#minHalf * SQUEEZE_DEPTH;
    w.squeezeSpan = this.#minHalf * SQUEEZE_SPAN;
    for (let i = 0; i < OUTLINE_SAMPLES; i++) {
      const a = (i / OUTLINE_SAMPLES) * 2 * Math.PI;
      const [x, y] = this.#rayExit(0, 0, Math.cos(a), Math.sin(a));
      const [nx, ny] = this.#outwardNormal(x, y);
      this.#outline.set([x, y, nx, ny], i * 4);
    }
    this.#restPolyArea = this.#outlineArea(false);
  }

  // Area of the rest outline polygon, optionally carried by the current flow (the shader draws
  // that same flowed shape).
  #outlineArea(flowed) {
    const outline = this.#outline;
    const point = (i) => {
      const x = outline[i * 4];
      const y = outline[i * 4 + 1];
      return flowed ? flow(this.warp, x, y, 1, FLOW_STEPS) : [x, y];
    };
    let sum = 0;
    let [px, py] = point(OUTLINE_SAMPLES - 1);
    for (let i = 0; i < OUTLINE_SAMPLES; i++) {
      const [x, y] = point(i);
      sum += px * y - x * py;
      px = x;
      py = y;
    }
    return Math.abs(sum) * 0.5;
  }

  // Newton solve of the squeeze rate that returns the flowed outline to the rest area.
  #solveSqueeze() {
    const w = this.warp;
    if (Math.hypot(w.dx, w.dy) < 1e-3) {
      w.squeeze = 0;
      return;
    }
    const probe = 0.004;
    for (let i = 0; i < 2; i++) {
      const base = w.squeeze;
      const err = this.#outlineArea(true) - this.#restPolyArea;
      w.squeeze = base + probe;
      const slope = (this.#outlineArea(true) - this.#restPolyArea - err) / probe;
      w.squeeze = slope < 0 ? base - err / slope : base;
    }
  }

  #sd(x, y) {
    return sdPill(x, y, this.#hw, this.#hh, this.#r);
  }

  #outwardNormal(x, y) {
    const e = 0.25;
    const gx = this.#sd(x + e, y) - this.#sd(x - e, y);
    const gy = this.#sd(x, y + e) - this.#sd(x, y - e);
    const len = Math.hypot(gx, gy) || 1;
    return [gx / len, gy / len];
  }

  #nearestOnOutline(x, y) {
    const [nx, ny] = this.#outwardNormal(x, y);
    const d = this.#sd(x, y);
    return [x - nx * d, y - ny * d];
  }

  // Where a ray from an inside point leaves the rest outline (sphere tracing on the SDF).
  #rayExit(x, y, dirX, dirY) {
    let t = 0;
    for (let i = 0; i < 48; i++) {
      const d = this.#sd(x + dirX * t, y + dirY * t);
      if (d > -0.01) break;
      t -= d;
    }
    return [x + dirX * t, y + dirY * t];
  }

  // The outline spot near (x, y) that best faces the pull direction, so a pull always stretches
  // the jelly outward toward the pointer instead of shearing the side sideways.
  #facingSpot(x, y, dirX, dirY) {
    const reach = SEARCH_REACH * this.#minHalf;
    const outline = this.#outline;
    let best = -Infinity;
    let bx = x;
    let by = y;
    for (let i = 0; i < OUTLINE_SAMPLES; i++) {
      const o = i * 4;
      const ox = outline[o];
      const oy = outline[o + 1];
      const dist = Math.hypot(ox - x, oy - y) / reach;
      const score = outline[o + 2] * dirX + outline[o + 3] * dirY - dist * dist;
      if (score > best) {
        best = score;
        bx = ox;
        by = oy;
      }
    }
    return [bx, by];
  }

  #setCenter(x, y) {
    const [nx, ny] = this.#outwardNormal(x, y);
    this.warp.cx = x;
    this.warp.cy = y;
    this.warp.nx = nx;
    this.warp.ny = ny;
  }

  /** Pointer down at (localX, localY), px from the pill center. */
  startGrab(localX, localY) {
    this.#dragging = true;
    this.#grabX = localX;
    this.#grabY = localY;
    const [nx, ny] = this.#nearestOnOutline(localX, localY);
    this.#centerTargetX = nx;
    this.#centerTargetY = ny;
    // Re-grabbing a still-ringing lobe keeps its center so the shape cannot jump.
    if (springEnergy(this.#lobe) < 0.05) this.#setCenter(nx, ny);
    this.#pullTargetX = 0;
    this.#pullTargetY = 0;
  }

  /** Pointer travel since the grab, px. */
  updatePull(rawDx, rawDy) {
    if (!this.#dragging) return;
    const len = Math.hypot(rawDx, rawDy);
    if (len < 0.01) {
      this.#pullTargetX = 0;
      this.#pullTargetY = 0;
      return;
    }
    const dirX = rawDx / len;
    const dirY = rawDy / len;

    // Grab near the edge: the nearby outline facing the pointer stretches. Grab deep inside: the
    // outline the pull is heading for stretches instead.
    const depth = Math.min(1, Math.max(0, -this.#sd(this.#grabX, this.#grabY) / this.#minHalf));
    const deep = depth * depth * (3 - 2 * depth);
    const [nx, ny] = this.#nearestOnOutline(this.#grabX, this.#grabY);
    const [fx, fy] = this.#facingSpot(nx, ny, dirX, dirY);
    const [ex, ey] = this.#rayExit(this.#grabX, this.#grabY, dirX, dirY);
    this.#centerTargetX = fx + (ex - fx) * deep;
    this.#centerTargetY = fy + (ey - fy) * deep;

    // Surface tension: the lobe follows the pointer less and less the further it is pulled.
    const reach = MAX_PULL * this.#minHalf * Math.tanh(len / PULL_SOFTNESS_PX);
    let px = dirX * reach;
    let py = dirY * reach;

    // Pushing into the body dents it less than pulling stretches it.
    const [onx, ony] = this.#outwardNormal(this.#centerTargetX, this.#centerTargetY);
    const outward = px * onx + py * ony;
    if (outward < 0) {
      px -= onx * outward * (1 - PUSH_SHARE);
      py -= ony * outward * (1 - PUSH_SHARE);
    }
    this.#pullTargetX = px;
    this.#pullTargetY = py;
  }

  release() {
    if (!this.#dragging) return;
    this.#dragging = false;
    this.#pullTargetX = 0;
    this.#pullTargetY = 0;

    const lx = this.#lobe.x;
    const ly = this.#lobe.y;
    const pull = Math.hypot(lx, ly);
    if (pull > 1.5) {
      // The retracting lobe carries the body past rest: it rings as a compression along the
      // pull axis (quadrupole axis 2 * theta), starting from zero displacement so nothing pops.
      const theta = Math.atan2(ly, lx);
      const reach = Math.hypot(this.#hw * Math.cos(theta), this.#hh * Math.sin(theta));
      const amp = RELEASE_RING * (pull / reach) * 2 * Math.PI * BODY_HZ;
      this.#body.vx -= amp * Math.cos(2 * theta);
      this.#body.vy -= amp * Math.sin(2 * theta);
    } else {
      this.poke();
    }
  }

  /** Keyboard activation: a poke on the top edge. */
  tap() {
    this.#setCenter(0, -this.#hh);
    this.poke();
  }

  /** A press at the brush center: the spot dimples inward and the body jiggles. */
  poke() {
    const { nx, ny } = this.warp;
    const kick = -MAX_PULL * this.#minHalf * 0.4 * 2 * Math.PI * LOBE_HZ;
    this.#lobe.vx += nx * kick;
    this.#lobe.vy += ny * kick;
    const theta = Math.atan2(ny, nx);
    const amp = 0.035 * 2 * Math.PI * BODY_HZ;
    this.#body.vx -= amp * Math.cos(2 * theta);
    this.#body.vy -= amp * Math.sin(2 * theta);
  }

  /**
   * Advance the simulation by frameDt seconds.
   * @returns {{active: boolean, energy: number, labelShiftX: number, labelShiftY: number}}
   */
  step(frameDt) {
    const dt = Math.min(frameDt, 0.032);
    const substeps = Math.max(1, Math.ceil(dt / 0.002));
    const h = dt / substeps;
    const dragging = this.#dragging;
    const lobeHz = dragging ? DRAG_HZ : LOBE_HZ;
    const lobeZeta = dragging ? DRAG_ZETA : LOBE_ZETA;
    const centerAlpha = 1 - Math.exp(-2 * Math.PI * 12 * dt);
    const lobe = this.#lobe;
    const body = this.#body;
    const shift = this.#shift;

    for (let i = 0; i < substeps; i++) {
      stepSpring(lobe, this.#pullTargetX, this.#pullTargetY, lobeHz, lobeZeta, h);
      stepSpring(body, 0, 0, BODY_HZ, BODY_ZETA, h);
      const giveX = dragging ? lobe.x * BODY_GIVE : 0;
      const giveY = dragging ? lobe.y * BODY_GIVE : 0;
      stepSpring(shift, giveX, giveY, SHIFT_HZ, SHIFT_ZETA, h);
    }
    const w = this.warp;
    if (dragging) {
      // Glide the brush along the outline (re-projected so it never leaves it).
      const [cx, cy] = this.#nearestOnOutline(
        w.cx + (this.#centerTargetX - w.cx) * centerAlpha,
        w.cy + (this.#centerTargetY - w.cy) * centerAlpha
      );
      this.#setCenter(cx, cy);
    }

    w.dx = lobe.x;
    w.dy = lobe.y;
    this.#solveSqueeze();
    w.strainC = body.x;
    w.strainS = body.y;
    w.shiftX = shift.x;
    w.shiftY = shift.y;

    const energy = springEnergy(lobe) + springEnergy(body) * this.#hw + springEnergy(shift);
    const active = dragging || energy > 0.02;
    w.active = active;
    if (!active) {
      resetSpring(lobe);
      resetSpring(body);
      resetSpring(shift);
      return { active, energy: 0, labelShiftX: 0, labelShiftY: 0 };
    }

    // The label rides the material point under the pill center; it only translates, never scales.
    const [lx, ly] = warpForward(w, 0, 0);
    return { active, energy: Math.min(1.6, energy / 18), labelShiftX: lx, labelShiftY: ly };
  }
}
