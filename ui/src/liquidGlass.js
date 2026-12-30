// Liquid Glass: one WebGL2 optical shader shared by every glass element on the page.
//
// The engine keeps a 2D mirror of the page behind the glass (the backdrop), uploads it as a
// texture once per change and draws each registered glass target with Snell refraction per RGB
// wavelength, a C2 superellipse dome meniscus, a Fresnel rim and a pointer glint. Two finishes:
//   clear: crystal glass that adapts to the surface (clear on light, luminous on dark).
//   white: porcelain-white translucent fill for calm reading on any surface, keeping the curved
//          refracting rim, the inner bounce line and the highlights.
// Interactive targets (the pill) read their silhouette through the jelly warp of jellyBody.js.

import { FLOW_STEPS, JellyBody } from "./jellyBody.js";

const FINISH_CODES = { clear: 0, white: 1 };
const BACKDROP_BLEED = 96; // CSS px painted beyond each viewport edge for refraction near borders
const ROW_SELECTOR = ".todo-row, .data-table tbody tr, [data-glass-row]";
const PENDING_SELECTOR = ".pending-delete, [data-pending-delete], [data-glass-pending]";
const DRAG_SUPPRESS_PX = 10;

const VERT_SRC = `#version 300 es
precision highp float;
void main() {
  vec2 pos = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;

#define FLOW_STEPS ${FLOW_STEPS}

uniform sampler2D u_bg;
uniform vec2 u_viewport;
uniform float u_bleed;
uniform vec4 u_rect;        // canvas x, y (top-left CSS px), w, h (includes u_pad bleed)
uniform float u_pad;        // extra transparent canvas bleed around the rest shape (CSS px)
uniform float u_dpr;
uniform float u_radius;     // corner radius in CSS px
uniform float u_bezel;      // meniscus width in CSS px
uniform float u_refraction; // optical thickness / bend multiplier
uniform float u_dispersion; // chromatic aberration (IOR spread)
uniform float u_frost;      // optical interior frost (CSS px, 0 = crystal clear)
uniform float u_scrim;      // adaptive interior darkening for text readability (clear finish)
uniform float u_finish;     // 0 = clear, 1 = plain white
uniform int u_warp;         // 1 = jelly warp active (see jellyBody.js), 0 = exact rest shape
uniform vec4 u_brushCN;     // brush center xy and outward normal zw, rest px from the center
uniform vec2 u_brushD;      // brush displacement, px
uniform vec4 u_brushShape;  // depth, span, curl share, squeeze rate
uniform vec3 u_spine;       // spine half lengths xy, end rounding z
uniform vec2 u_squeezeReach; // squeeze falloff into the body x and along the outline y
uniform vec2 u_strain;      // traceless body strain (c, s)
uniform vec2 u_shift;       // whole-body shift, px
uniform vec2 u_pointer;     // normalized 0..1 inside the rest element
uniform float u_hover;      // 0..1
uniform float u_press;      // 0..1

out vec4 outColor;

float sdRoundedBox(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + vec2(r);
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
}

// Mirror of warpVelocity / warpBack in jellyBody.js: keep the two in step.
float softClamp(float v, float halfLen, float soft) {
  return 0.5 * (length(vec2(v + halfLen, soft)) - length(vec2(v - halfLen, soft)));
}

vec2 warpVelocity(vec2 p) {
  vec2 r = p - u_brushCN.xy;
  vec2 n = u_brushCN.zw;
  float s = dot(r, n);
  float t = r.y * n.x - r.x * n.y;
  float invA2 = 1.0 / (u_brushShape.x * u_brushShape.x);
  float invB2 = 1.0 / (u_brushShape.y * u_brushShape.y);
  float k = exp(-0.5 * (s * s * invA2 + t * t * invB2));
  float cross = (u_brushD.x * r.y - u_brushD.y * r.x) * u_brushShape.z;
  vec2 curlDir = (-t * invB2) * n + (s * invA2) * vec2(-n.y, n.x);
  vec2 sq = vec2(s, t) / u_squeezeReach;
  float squeeze = u_brushShape.w * exp(-0.5 * dot(sq, sq));
  vec2 g = p - vec2(softClamp(p.x, u_spine.x, u_spine.z), softClamp(p.y, u_spine.y, u_spine.z));
  return k * (u_brushD + cross * curlDir) - squeeze * g;
}

// Screen point to rest point: undo the shift and strain, then run the smooth flow backward.
vec2 warpBack(vec2 p) {
  p -= u_shift;
  float m = length(u_strain);
  if (m > 1e-6) {
    float sh = -sinh(m) / m;
    p = cosh(m) * p + sh * vec2(u_strain.x * p.x + u_strain.y * p.y, u_strain.y * p.x - u_strain.x * p.y);
  }
  float h = -1.0 / float(FLOW_STEPS);
  for (int i = 0; i < FLOW_STEPS; i++) {
    vec2 v = warpVelocity(p);
    p += h * warpVelocity(p + 0.5 * h * v);
  }
  return p;
}

// Exact rounded-box (stadium) SDF of the rest shape, read through the jelly warp when it moves.
float sdGlass(vec2 p, vec2 halfSize, float r) {
  return sdRoundedBox(u_warp == 1 ? warpBack(p) : p, halfSize, r);
}

// C2-continuous superellipse dome heightfield over the live glass silhouette.
float glassHeightFromDist(float d, float bezel) {
  float edgeDist = clamp(-d, 0.0, bezel);
  float x = 1.0 - edgeDist / max(bezel, 1.0);
  float x2 = x * x;
  return pow(max(1.0 - x2 * x2, 0.0), 0.25);
}

vec3 glassNormal(vec2 p, vec2 halfSize, float r, float bezel, float heightScale) {
  float eps = 1.5;
  float hx = glassHeightFromDist(sdGlass(p + vec2(eps, 0.0), halfSize, r), bezel)
           - glassHeightFromDist(sdGlass(p - vec2(eps, 0.0), halfSize, r), bezel);
  float hy = glassHeightFromDist(sdGlass(p + vec2(0.0, eps), halfSize, r), bezel)
           - glassHeightFromDist(sdGlass(p - vec2(0.0, eps), halfSize, r), bezel);
  vec2 grad = vec2(hx, hy) / (2.0 * eps);
  return normalize(vec3(-grad * heightScale, 1.0));
}

vec3 tap(vec2 uv) {
  return texture(u_bg, clamp(uv, 0.001, 0.999)).rgb;
}

// 13-tap concentric Gaussian sample of the backdrop.
vec3 sampleBackdrop(vec2 uv, vec2 texel, float blurPx) {
  if (blurPx < 0.35) return tap(uv);
  vec3 acc = tap(uv) * 0.20;
  vec2 r1 = texel * blurPx * 0.42;
  vec2 r2 = texel * blurPx * 0.85;
  vec2 r3 = texel * blurPx * 1.22;
  acc += (tap(uv + vec2(1.0, 0.0) * r1) + tap(uv + vec2(-1.0, 0.0) * r1)
        + tap(uv + vec2(0.0, 1.0) * r1) + tap(uv + vec2(0.0, -1.0) * r1)) * 0.095;
  acc += (tap(uv + vec2(0.707, 0.707) * r2) + tap(uv + vec2(-0.707, 0.707) * r2)
        + tap(uv + vec2(0.707, -0.707) * r2) + tap(uv + vec2(-0.707, -0.707) * r2)) * 0.065;
  acc += (tap(uv + vec2(0.924, 0.383) * r3) + tap(uv + vec2(-0.924, -0.383) * r3)
        + tap(uv + vec2(-0.383, 0.924) * r3) + tap(uv + vec2(0.383, -0.924) * r3)) * 0.04;
  return acc;
}

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

void main() {
  vec2 localPx = vec2(gl_FragCoord.x / u_dpr, u_rect.w - gl_FragCoord.y / u_dpr);
  vec2 restSize = max(u_rect.zw - vec2(u_pad * 2.0), vec2(2.0));
  vec2 halfSize = restSize * 0.5;
  vec2 p = localPx - u_rect.zw * 0.5;

  float r = min(u_radius, min(halfSize.x, halfSize.y));
  float d = sdGlass(p, halfSize, r);
  // d is in rest units, which the optical dome follows as it stretches. dPx rescales it to screen
  // px so the antialiased edge and the 1px rim stay razor thin however far the jelly stretches.
  float gradLen = u_warp == 1 ? max(length(vec2(dFdx(d), dFdy(d))) * u_dpr, 0.25) : 1.0;
  float dPx = d / gradLen;

  // Soft contact shadow hugging the live soft-body blob when padded.
  float shadowAlpha = 0.0;
  if (u_pad > 1.0 && d > -1.0) {
    float dShadow = sdGlass(p - vec2(0.0, 6.0), halfSize, r);
    float shadowGain = mix(0.42, 0.26, u_finish);
    shadowAlpha = exp(-max(dShadow, 0.0) * 0.14) * shadowGain * smoothstep(u_pad - 2.0, 0.0, max(dShadow, 0.0));
  }

  float alpha = smoothstep(0.75, -0.65, dPx);
  if (alpha <= 0.001) {
    outColor = vec4(0.0, 0.0, 0.0, shadowAlpha);
    return;
  }

  float bezel = min(u_bezel, min(halfSize.x, halfSize.y));
  float edgeDist = clamp(-d, 0.0, bezel);
  float rimFactor = 1.0 - edgeDist / max(bezel, 1.0);
  float rim2 = rimFactor * rimFactor;
  float lineDist = clamp(-dPx, 0.0, bezel);

  float h = glassHeightFromDist(d, bezel);
  float heightScale = bezel * (0.48 + u_press * 0.08);
  // The flat center has a straight +Z normal: skip the finite-difference SDF calls there.
  vec3 N = edgeDist < bezel ? glassNormal(p, halfSize, r, bezel, heightScale) : vec3(0.0, 0.0, 1.0);

  // Snell refraction per RGB wavelength.
  vec3 I = vec3(0.0, 0.0, -1.0);
  float iorBase = 1.50;
  float spread = u_dispersion * 0.14;
  vec3 rayR = refract(I, N, 1.0 / max(1.05, iorBase - spread));
  vec3 rayG = refract(I, N, 1.0 / iorBase);
  vec3 rayB = refract(I, N, 1.0 / (iorBase + spread));

  float thickness = u_refraction * (0.36 + 0.64 * h);
  vec2 offR = (rayR.xy / max(-rayR.z, 0.22)) * thickness;
  vec2 offG = (rayG.xy / max(-rayG.z, 0.22)) * thickness;
  vec2 offB = (rayB.xy / max(-rayB.z, 0.22)) * thickness;

  vec2 domePull = -p * (0.018 + u_press * 0.01);
  vec2 bgDenom = u_viewport + vec2(u_bleed * 2.0);
  vec2 texel = 1.0 / bgDenom;
  vec2 screenPx = u_rect.xy + localPx + domePull + vec2(u_bleed);

  float sampleBlur = mix(10.5 + u_frost, max(2.0, u_frost * 0.22), rim2);
  vec3 glassCol = vec3(
    sampleBackdrop((screenPx + offR) / bgDenom, texel, sampleBlur).r,
    sampleBackdrop((screenPx + offG) / bgDenom, texel, sampleBlur).g,
    sampleBackdrop((screenPx + offB) / bgDenom, texel, sampleBlur).b
  );

  float luma = dot(glassCol, vec3(0.299, 0.587, 0.114));
  glassCol = mix(vec3(luma), glassCol, 1.24);
  float clearShare = 1.0 - u_finish;

  float interiorMask = 1.0 - rim2;
  float adaptiveDarken = u_scrim * mix(0.45, 1.0, smoothstep(0.12, 0.68, luma)) * interiorMask * clearShare;
  glassCol = glassCol * (mix(0.95, 1.18, rim2) * (1.0 - adaptiveDarken));

  // Studio dome reflection so clear glass still reads as a lit body over pitch-dark surfaces.
  float darkBg = 1.0 - smoothstep(0.02, 0.34, luma);
  float lightBg = smoothstep(0.68, 0.92, luma);
  float domeCurve = smoothstep(-0.7, 0.9, -N.y * 0.72 - N.x * 0.45);
  vec3 studioSky = mix(vec3(0.055, 0.068, 0.095), vec3(0.16, 0.14, 0.12), smoothstep(-0.4, 0.6, N.x + N.y));
  glassCol += studioSky * darkBg * (0.28 + 0.55 * rimFactor + 0.25 * domeCurve) * clearShare;

  // Plain white: porcelain fill over the interior, thinning toward the rim so the meniscus keeps
  // its refracted band of the surface behind it.
  vec3 porcelain = vec3(0.984, 0.981, 0.973);
  float whiteFill = mix(0.86, 0.34, rim2) * u_finish;
  glassCol = mix(glassCol, porcelain, whiteFill);

  // White glass needs its rim defined on every surface, like clear glass does on light paper.
  float edgeLight = max(lightBg, u_finish * 0.85);
  float innerShade = smoothstep(0.0, 2.0, lineDist) * smoothstep(8.0, 2.0, lineDist) * mix(0.16, 0.12, edgeLight);
  glassCol *= (1.0 - innerShade);

  float ndotv = clamp(N.z, 0.0, 1.0);
  float schlick = 0.04 + 0.96 * pow(max(1.0 - ndotv, 0.0001), 5.0);

  float rimHairline = smoothstep(1.65, 0.2, lineDist);
  float innerBounceLine = smoothstep(0.8, 2.2, lineDist) * smoothstep(4.2, 2.2, lineDist);
  vec2 nDir = length(N.xy) > 0.001 ? normalize(N.xy) : vec2(0.0, -1.0);

  float topLeftGlint = pow(max(dot(nDir, normalize(vec2(-0.52, -0.85))), 0.0), 2.2);
  float botRightGlint = pow(max(dot(nDir, normalize(vec2(0.45, 0.89))), 0.0), 2.5);

  vec2 ptrPx = vec2(u_pad) + u_pointer * restSize;
  vec2 toPtr = ptrPx - localPx;
  float ptrDist = length(toPtr) / max(min(restSize.x, restSize.y) * 1.1, 70.0);
  vec2 ptrDir = length(toPtr) > 0.5 ? normalize(toPtr) : vec2(0.0, -1.0);
  float ptrAlign = 0.45 + 0.55 * max(dot(nDir, ptrDir), 0.0);
  float ptrEdge = exp(-ptrDist * ptrDist * 2.2) * ptrAlign * u_hover;

  float edgeSpec = rimHairline * (0.14 + darkBg * 0.12 + topLeftGlint * 0.72 + botRightGlint * 0.30 + ptrEdge * 0.52);
  float bounceSpec = innerBounceLine * (botRightGlint * 0.22 + topLeftGlint * 0.12 * max(darkBg, u_finish));

  vec3 fresnelTint = mix(vec3(0.92, 0.96, 1.0), glassCol * 1.7 + 0.25, 0.48);
  float grain = (hash12(gl_FragCoord.xy) - 0.5) * 0.022;

  // Crisp subtle dark meniscus hairline on light surfaces so the glass edge stays defined.
  float lightEdgeShade = rimHairline * edgeLight * (0.18 - topLeftGlint * 0.12);

  vec3 finalColor =
    glassCol * (1.0 - lightEdgeShade) +
    fresnelTint * (schlick * (0.28 + darkBg * 0.24) + bounceSpec) +
    vec3(1.0) * edgeSpec * (1.0 - edgeLight * 0.45) +
    vec3(grain);

  float outA = alpha + shadowAlpha * (1.0 - alpha);
  outColor = vec4(clamp(finalColor, 0.0, 1.0) * alpha, outA);
}
`;

const UNIFORM_NAMES = [
  "u_bg", "u_viewport", "u_bleed", "u_rect", "u_pad", "u_dpr", "u_radius", "u_bezel",
  "u_refraction", "u_dispersion", "u_frost", "u_scrim", "u_finish", "u_warp", "u_brushCN",
  "u_brushD", "u_brushShape", "u_spine", "u_squeezeReach", "u_strain", "u_shift", "u_pointer",
  "u_hover", "u_press",
];

function finishCode(finish) {
  if (!(finish in FINISH_CODES)) throw new Error(`Unknown Liquid Glass finish: ${finish}`);
  return FINISH_CODES[finish];
}

function compileShader(gl, type, src) {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    console.error("[LiquidGlass] shader compile failed:", gl.getShaderInfoLog(shader));
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function linkProgram(gl) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
  const program = vs && fs ? gl.createProgram() : null;
  if (program) {
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
  }
  if (vs) gl.deleteShader(vs);
  if (fs) gl.deleteShader(fs);
  if (program && !gl.getProgramParameter(program, gl.LINK_STATUS)) {
    console.error("[LiquidGlass] program link failed:", gl.getProgramInfoLog(program));
    gl.deleteProgram(program);
    return null;
  }
  return program;
}

// ---------------------------------------------------------------------------------------------
// Backdrop mirror: paints what a host element shows behind the glass into a 2D canvas.

function isTransparent(color) {
  if (!color || color === "transparent") return true;
  return /rgba\([^)]*,\s*0\)$/.test(color) || /\/\s*0\)$/.test(color);
}

// Split on `sep` outside parentheses ("," for layers and stops, " " for tokens).
function splitTopLevel(text, sep) {
  const parts = [];
  let depth = 0;
  let current = "";
  for (const ch of text) {
    if (ch === "(") depth++;
    if (ch === ")") depth--;
    const isSep = sep === " " ? /\s/.test(ch) : ch === sep;
    if (isSep && depth === 0) {
      if (current.trim()) parts.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  if (current.trim()) parts.push(current.trim());
  return parts;
}

const LENGTH_RE = /^-?[\d.]+(%|px)?$/;

// Color stops as [{color, pos}] with pos in 0..1 along a gradient line of `lengthPx`.
function parseStops(args, lengthPx) {
  const stops = [];
  for (const arg of args) {
    const tokens = splitTopLevel(arg, " ");
    const positions = [];
    while (tokens.length > 1 && LENGTH_RE.test(tokens[tokens.length - 1])) positions.unshift(tokens.pop());
    if (tokens.length === 0 || LENGTH_RE.test(tokens[0])) continue; // color hint: skipped
    const color = tokens.join(" ");
    const toUnit = (t) => (t.endsWith("%") ? parseFloat(t) / 100 : parseFloat(t) / Math.max(1, lengthPx));
    if (positions.length === 0) stops.push({ color, pos: null });
    for (const p of positions) stops.push({ color, pos: toUnit(p) });
  }
  if (stops.length === 0) return stops;
  if (stops[0].pos === null) stops[0].pos = 0;
  if (stops[stops.length - 1].pos === null) stops[stops.length - 1].pos = 1;
  // Spread missing positions evenly between known neighbours, and keep them non-decreasing.
  for (let i = 1; i < stops.length; i++) {
    if (stops[i].pos !== null) {
      stops[i].pos = Math.max(stops[i].pos, stops[i - 1].pos);
      continue;
    }
    let j = i;
    while (stops[j].pos === null) j++;
    const from = stops[i - 1].pos;
    const to = Math.max(stops[j].pos, from);
    for (let k = i; k < j; k++) stops[k].pos = from + ((to - from) * (k - i + 1)) / (j - i + 1);
  }
  return stops;
}

function addStops(gradient, stops) {
  for (const { color, pos } of stops) gradient.addColorStop(Math.min(1, Math.max(0, pos)), color);
}

// shortcut: corner keywords map to 45 degree multiples, not the exact box diagonal; upgrade if a
// host relies on precise corner-to-corner gradients on very wide boxes.
const SIDE_ANGLES = {
  "to top": 0, "to right": 90, "to bottom": 180, "to left": 270,
  "to top right": 45, "to right top": 45, "to bottom right": 135, "to right bottom": 135,
  "to bottom left": 225, "to left bottom": 225, "to top left": 315, "to left top": 315,
};

function parseAngle(text) {
  if (text in SIDE_ANGLES) return SIDE_ANGLES[text];
  const m = /^(-?[\d.]+)(deg|turn|rad|grad)$/.exec(text);
  if (!m) return null;
  const v = parseFloat(m[1]);
  return { deg: v, turn: v * 360, rad: (v * 180) / Math.PI, grad: v * 0.9 }[m[2]];
}

function paintLinear(ctx, args, rect) {
  let angle = parseAngle(args[0]);
  const stopArgs = angle === null ? args : args.slice(1);
  if (angle === null) angle = 180;
  const a = (angle * Math.PI) / 180;
  const dirX = Math.sin(a);
  const dirY = -Math.cos(a);
  const len = Math.abs(rect.width * dirX) + Math.abs(rect.height * dirY);
  const cx = rect.left + rect.width / 2;
  const cy = rect.top + rect.height / 2;
  const g = ctx.createLinearGradient(cx - (dirX * len) / 2, cy - (dirY * len) / 2, cx + (dirX * len) / 2, cy + (dirY * len) / 2);
  addStops(g, parseStops(stopArgs, len));
  ctx.fillStyle = g;
  ctx.fillRect(rect.left, rect.top, rect.width, rect.height);
}

function positionComponent(token, size) {
  const keywords = { left: 0, top: 0, center: 0.5, right: 1, bottom: 1 };
  if (token in keywords) return keywords[token] * size;
  return token.endsWith("%") ? (parseFloat(token) / 100) * size : parseFloat(token);
}

function paintRadial(ctx, args, rect) {
  const w = rect.width;
  const h = rect.height;
  const head = args[0];
  const hasShape = !/(rgb|hsl|lab|lch|color|#)/.test(head) && /(circle|ellipse|closest|farthest|at |px|%)/.test(head);
  const stopArgs = hasShape ? args.slice(1) : args;
  let cx = w / 2;
  let cy = h / 2;
  let sizeTokens = [];
  let circle = false;
  if (hasShape) {
    const [shapePart, atPart] = head.split(/\bat\b/);
    const shapeTokens = splitTopLevel(shapePart, " ");
    circle = shapeTokens.includes("circle");
    sizeTokens = shapeTokens.filter((t) => t !== "circle" && t !== "ellipse");
    if (atPart) {
      const pos = splitTopLevel(atPart, " ");
      const first = pos[0] || "center";
      const second = pos[1] || "center";
      const swap = first === "top" || first === "bottom" || second === "left" || second === "right";
      cx = positionComponent(swap ? second : first, w);
      cy = positionComponent(swap ? first : second, h);
    }
  }
  const sideX = [cx, w - cx];
  const sideY = [cy, h - cy];
  const keyword = sizeTokens.find((t) => !LENGTH_RE.test(t)) || "farthest-corner";
  const lengths = sizeTokens.filter((t) => LENGTH_RE.test(t));
  let rx;
  let ry;
  if (lengths.length > 0) {
    rx = positionComponent(lengths[0], w);
    ry = lengths.length > 1 ? positionComponent(lengths[1], h) : rx;
  } else {
    const pick = keyword.startsWith("closest") ? Math.min : Math.max;
    rx = pick(...sideX);
    ry = pick(...sideY);
    if (circle) {
      const corner = keyword.endsWith("corner");
      rx = ry = corner ? Math.hypot(rx, ry) : pick(rx, ry);
    } else if (keyword.endsWith("corner")) {
      rx *= Math.SQRT2;
      ry *= Math.SQRT2;
    }
  }
  if (rx < 0.5 || ry < 0.5) return;
  const k = ry / rx;
  ctx.save();
  ctx.translate(rect.left + cx, rect.top + cy);
  ctx.scale(1, k);
  const g = ctx.createRadialGradient(0, 0, 0, 0, 0, rx);
  addStops(g, parseStops(stopArgs, rx));
  ctx.fillStyle = g;
  ctx.fillRect(-cx, -cy / k, w, h / k);
  ctx.restore();
}

// shortcut: background-size, -position and -repeat are ignored and every layer covers the box;
// upgrade if a host tiles small gradient layers.
function paintBackgroundImage(ctx, image, rect) {
  if (!image || image === "none") return;
  const layers = splitTopLevel(image, ",").reverse(); // the first CSS layer is on top
  for (const layer of layers) {
    const m = /^(?:repeating-)?(linear|radial)-gradient\(([\s\S]*)\)$/.exec(layer);
    if (!m) continue;
    try {
      const args = splitTopLevel(m[2], ",");
      if (m[1] === "linear") paintLinear(ctx, args, rect);
      else paintRadial(ctx, args, rect);
    } catch {
      // A color the 2D canvas cannot parse: skip this layer.
    }
  }
}

function roundedRectPath(ctx, rect, radius) {
  ctx.beginPath();
  if (ctx.roundRect && radius > 0) ctx.roundRect(rect.left, rect.top, rect.width, rect.height, radius);
  else ctx.rect(rect.left, rect.top, rect.width, rect.height);
}

function isGlassElement(el) {
  return Boolean(el.closest(".lg-shell, .musdk-widget"));
}

function paintCellText(ctx, cell) {
  const text = cell.textContent.replace(/\s+/g, " ").trim();
  if (!text) return;
  const cs = getComputedStyle(cell);
  const rect = cell.getBoundingClientRect();
  ctx.font = cs.font || `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  ctx.fillStyle = cs.color;
  ctx.textBaseline = "middle";
  const left = rect.left + (parseFloat(cs.paddingLeft) || 0);
  ctx.fillText(text, left, rect.top + rect.height / 2, Math.max(1, rect.right - left));
}

function paintRows(ctx, host, themeHint) {
  const hairline = themeHint === "dark" ? "rgba(255, 255, 255, 0.08)" : "rgba(20, 20, 24, 0.08)";
  for (const row of host.querySelectorAll(ROW_SELECTOR)) {
    if (isGlassElement(row)) continue;
    const rect = row.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) continue;
    const cs = getComputedStyle(row);
    if (!isTransparent(cs.backgroundColor)) {
      ctx.fillStyle = cs.backgroundColor;
      roundedRectPath(ctx, rect, parseFloat(cs.borderTopLeftRadius) || 0);
      ctx.fill();
    }
    const borderWidth = parseFloat(cs.borderBottomWidth) || 0;
    ctx.fillStyle = borderWidth > 0 && !isTransparent(cs.borderBottomColor) ? cs.borderBottomColor : hairline;
    ctx.fillRect(rect.left, rect.bottom - Math.max(1, borderWidth), rect.width, Math.max(1, borderWidth));
    const cells = row.cells ? [...row.cells] : row.children.length > 0 ? [...row.children] : [row];
    for (const cell of cells) paintCellText(ctx, cell);
  }
  for (const el of host.querySelectorAll(PENDING_SELECTOR)) {
    if (isGlassElement(el)) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width < 1 || rect.height < 1) continue;
    ctx.fillStyle = "rgba(214, 64, 52, 0.16)";
    roundedRectPath(ctx, rect, parseFloat(getComputedStyle(el).borderTopLeftRadius) || 0);
    ctx.fill();
    ctx.fillStyle = "rgba(214, 64, 52, 0.72)";
    ctx.fillRect(rect.left, rect.top, 3, rect.height);
  }
}

function paintHost(ctx, host, themeHint) {
  const rect = host.getBoundingClientRect();
  if (rect.width < 1 || rect.height < 1) return;
  const cs = getComputedStyle(host);
  ctx.save();
  roundedRectPath(ctx, rect, parseFloat(cs.borderTopLeftRadius) || 0);
  ctx.clip();
  if (!isTransparent(cs.backgroundColor)) {
    ctx.fillStyle = cs.backgroundColor;
    ctx.fillRect(rect.left, rect.top, rect.width, rect.height);
  }
  paintBackgroundImage(ctx, cs.backgroundImage, rect);
  paintRows(ctx, host, themeHint);
  ctx.restore();
}

function pageBaseColor() {
  for (const el of [document.body, document.documentElement]) {
    const color = el && getComputedStyle(el).backgroundColor;
    if (!isTransparent(color)) return color;
  }
  return "#ffffff";
}

function byDocumentOrder(a, b) {
  return a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1;
}

// ---------------------------------------------------------------------------------------------
// Engine

class LiquidGlassEngine {
  #glCanvas = null;
  #gl = null;
  #program = null;
  #texture = null;
  #uniforms = {};
  #targets = new Set();
  #initialized = false;
  #available = false;
  #backdrop = null; // 2D canvas, viewport plus bleed
  #backdropPainted = false;
  #backdropDirty = false;
  #viewportW = 1;
  #viewportH = 1;
  #hosts = new Map(); // host element -> theme hint
  #repaintRaf = 0;
  #onViewportChange = (event) => {
    // Scrolling inside glass (a chat message list) moves nothing behind it.
    if (event.target instanceof Element && isGlassElement(event.target)) return;
    if (this.#repaintRaf) return;
    this.#repaintRaf = requestAnimationFrame(() => {
      this.#repaintRaf = 0;
      this.#paintBackdrop();
      this.redraw();
    });
  };

  /** True when the WebGL2 shader is running (false means the CSS fallback is in use). */
  get available() {
    return this.#available;
  }

  #ensureInit() {
    if (this.#initialized) return this.#available;
    this.#initialized = true;
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl2", {
      alpha: true,
      antialias: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: true,
      powerPreference: "low-power",
      failIfMajorPerformanceCaveat: false,
    });
    const program = gl ? linkProgram(gl) : null;
    const texture = program ? gl.createTexture() : null;
    if (!texture) {
      if (program) gl.deleteProgram(program);
      return false;
    }
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    for (const name of UNIFORM_NAMES) this.#uniforms[name] = gl.getUniformLocation(program, name);

    this.#glCanvas = canvas;
    this.#gl = gl;
    this.#program = program;
    this.#texture = texture;
    this.#available = true;
    this.#backdropDirty = true;
    window.addEventListener("scroll", this.#onViewportChange, { capture: true, passive: true });
    window.addEventListener("resize", this.#onViewportChange);
    return true;
  }

  #teardown() {
    cancelAnimationFrame(this.#repaintRaf);
    this.#repaintRaf = 0;
    window.removeEventListener("scroll", this.#onViewportChange, { capture: true });
    window.removeEventListener("resize", this.#onViewportChange);
    if (this.#gl) {
      this.#gl.deleteTexture(this.#texture);
      this.#gl.deleteProgram(this.#program);
    }
    this.#gl = this.#glCanvas = this.#program = this.#texture = null;
    this.#initialized = false;
    this.#available = false;
  }

  /** Register a draw target. Returns false when WebGL2 is unavailable (use the CSS fallback). */
  register(target) {
    if (!this.#ensureInit()) return false;
    this.#targets.add(target);
    if (!this.#backdropPainted) this.#paintBackdrop();
    this.drawTarget(target);
    return true;
  }

  unregister(target) {
    this.#targets.delete(target);
    if (this.#targets.size === 0 && this.#initialized) this.#teardown();
  }

  /**
   * Mirror `hostEl` (background color and gradients, plus its rows, cells and pending-delete
   * highlights) into the backdrop the glass refracts, then redraw every target. `themeHint`
   * ("light" or "dark") picks the row hairline tone. Call again whenever the host's content moves.
   */
  paintBackdropFromHost(hostEl, themeHint = "light") {
    this.#hosts.set(hostEl, themeHint);
    if (!this.#available) return;
    this.#paintBackdrop();
    this.redraw();
  }

  /** Stop mirroring a host painted earlier. */
  forgetHost(hostEl) {
    if (!this.#hosts.delete(hostEl) || !this.#available) return;
    this.#paintBackdrop();
    this.redraw();
  }

  #paintBackdrop() {
    if (!this.#backdrop) this.#backdrop = document.createElement("canvas");
    const canvas = this.#backdrop;
    const vw = Math.max(1, window.innerWidth);
    const vh = Math.max(1, window.innerHeight);
    const b = BACKDROP_BLEED;
    canvas.width = vw + 2 * b;
    canvas.height = vh + 2 * b;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, b, b);
    ctx.fillStyle = pageBaseColor();
    ctx.fillRect(-b, -b, vw + 2 * b, vh + 2 * b);
    for (const host of [...this.#hosts.keys()].sort(byDocumentOrder)) {
      if (!host.isConnected) {
        this.#hosts.delete(host);
        continue;
      }
      paintHost(ctx, host, this.#hosts.get(host));
    }
    this.#viewportW = vw;
    this.#viewportH = vh;
    this.#backdropPainted = true;
    this.#backdropDirty = true;
  }

  /** Redraw every registered target. */
  redraw() {
    this.#render(this.#targets);
  }

  /** Redraw one target (animation frames of a single element). */
  drawTarget(target) {
    if (this.#targets.has(target)) this.#render([target]);
  }

  #render(targets) {
    const gl = this.#gl;
    const glCanvas = this.#glCanvas;
    if (!gl || !glCanvas || !this.#backdropPainted) return;

    const visible = [];
    for (const target of targets) {
      const rect = target.canvas.getBoundingClientRect();
      if (rect.width < 2 || rect.height < 2 || rect.bottom < -40 || rect.top > this.#viewportH + 40) continue;
      visible.push({ target, rect });
    }
    if (visible.length === 0) return;

    const u = this.#uniforms;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.#texture);
    if (this.#backdropDirty) {
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.#backdrop);
      this.#backdropDirty = false;
    }
    gl.useProgram(this.#program);
    gl.uniform1i(u.u_bg, 0);
    gl.uniform2f(u.u_viewport, this.#viewportW, this.#viewportH);
    gl.uniform1f(u.u_bleed, BACKDROP_BLEED);
    gl.uniform1f(u.u_dpr, dpr);

    for (const { target, rect } of visible) {
      const pxW = Math.max(2, Math.round(rect.width * dpr));
      const pxH = Math.max(2, Math.round(rect.height * dpr));
      if (target.canvas.width !== pxW || target.canvas.height !== pxH) {
        target.canvas.width = pxW;
        target.canvas.height = pxH;
      }
      if (glCanvas.width < pxW || glCanvas.height < pxH) {
        glCanvas.width = Math.max(glCanvas.width, pxW);
        glCanvas.height = Math.max(glCanvas.height, pxH);
      }

      gl.viewport(0, 0, pxW, pxH);
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, pxW, pxH);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.uniform4f(u.u_rect, rect.left, rect.top, rect.width, rect.height);
      gl.uniform1f(u.u_pad, target.pad);
      gl.uniform1f(u.u_radius, target.radius);
      gl.uniform1f(u.u_bezel, target.bezel);
      gl.uniform1f(u.u_refraction, target.refraction);
      gl.uniform1f(u.u_dispersion, target.dispersion);
      gl.uniform1f(u.u_frost, target.frost);
      gl.uniform1f(u.u_scrim, target.scrim);
      gl.uniform1f(u.u_finish, target.finish);
      const w = target.warp;
      if (w && w.active) {
        gl.uniform1i(u.u_warp, 1);
        gl.uniform4f(u.u_brushCN, w.cx, w.cy, w.nx, w.ny);
        gl.uniform2f(u.u_brushD, w.dx, w.dy);
        gl.uniform4f(u.u_brushShape, w.depth, w.span, w.curl, w.squeeze);
        gl.uniform3f(u.u_spine, w.spineX, w.spineY, w.spineSoft);
        gl.uniform2f(u.u_squeezeReach, w.squeezeDepth, w.squeezeSpan);
        gl.uniform2f(u.u_strain, w.strainC, w.strainS);
        gl.uniform2f(u.u_shift, w.shiftX, w.shiftY);
      } else {
        gl.uniform1i(u.u_warp, 0);
      }
      gl.uniform2f(u.u_pointer, target.pointerX, target.pointerY);
      gl.uniform1f(u.u_hover, target.hover);
      gl.uniform1f(u.u_press, target.press);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.disable(gl.SCISSOR_TEST);

      target.ctx.clearRect(0, 0, pxW, pxH);
      target.ctx.drawImage(glCanvas, 0, glCanvas.height - pxH, pxW, pxH, 0, 0, pxW, pxH);
    }
  }
}

/** A new engine: one WebGL2 context and one backdrop shared by all the targets it draws. */
export function createLiquidGlassEngine() {
  return new LiquidGlassEngine();
}

let sharedEngine = null;

/** The page-wide engine used when attachLiquidGlass gets no `engine` option. */
export function getSharedLiquidGlassEngine() {
  if (!sharedEngine) sharedEngine = createLiquidGlassEngine();
  return sharedEngine;
}

// ---------------------------------------------------------------------------------------------
// Element binding

const DEFAULT_OPTIONS = {
  engine: null,
  finish: "clear",
  radius: 24,
  bezel: 20,
  refraction: 84,
  dispersion: 0.42,
  frost: 1.2,
  scrim: 0.24,
  interactive: false,
  pad: 42,
  innerEl: null,
  onClick: null,
};

/**
 * Turn `shellEl` into Liquid Glass drawn into `canvasEl` (a child of the shell).
 * Interactive glass is a jelly body with a canvas bleed of `pad` px; rigid glass keeps its exact
 * shape and only follows the pointer glint.
 * @returns {{update(partial: object): void, redraw(): void, tap(): void, destroy(): void,
 *   readonly hasShader: boolean}}
 */
export function attachLiquidGlass(shellEl, canvasEl, options = {}) {
  const opts = { ...DEFAULT_OPTIONS, ...options };
  const engine = opts.engine || getSharedLiquidGlassEngine();
  const interactive = Boolean(opts.interactive);
  const pad = () => (interactive ? opts.pad : 0);
  const ctx = canvasEl.getContext("2d");
  let body = null;

  const target = {
    canvas: canvasEl,
    ctx,
    radius: opts.radius,
    bezel: opts.bezel,
    refraction: opts.refraction,
    dispersion: opts.dispersion,
    frost: opts.frost,
    scrim: opts.scrim,
    finish: finishCode(opts.finish),
    pad: pad(),
    warp: null,
    pointerX: 0.28,
    pointerY: 0.22,
    hover: 0,
    press: 0,
  };

  const sim = {
    hover: 0,
    hoverTarget: 0,
    press: 0,
    pressTarget: 0,
    rafId: 0,
    last: 0,
    dragging: false,
    pointerId: -1,
    movedFar: false,
    startX: 0,
    startY: 0,
  };

  function applyShellStyle() {
    shellEl.style.borderRadius = `${opts.radius}px`;
    shellEl.classList.toggle("lg-finish-clear", opts.finish === "clear");
    shellEl.classList.toggle("lg-finish-white", opts.finish === "white");
    const p = pad();
    canvasEl.style.inset = p > 0 ? `-${p}px` : "";
    canvasEl.style.width = p > 0 ? `calc(100% + ${p * 2}px)` : "";
    canvasEl.style.height = p > 0 ? `calc(100% + ${p * 2}px)` : "";
  }

  shellEl.classList.add("lg-shell");
  shellEl.classList.toggle("lg-interactive", interactive);
  canvasEl.classList.add("lg-canvas");
  canvasEl.setAttribute("aria-hidden", "true");
  applyShellStyle();

  const hasShader = Boolean(ctx) && engine.register(target);
  shellEl.classList.add(hasShader ? "lg-webgl" : "lg-fallback");
  if (hasShader && interactive) {
    body = new JellyBody(shellEl.offsetWidth || 120, shellEl.offsetHeight || 48, opts.radius);
    target.warp = body.warp;
  }
  if (opts.onClick && !shellEl.hasAttribute("role")) shellEl.setAttribute("role", "button");
  if (opts.onClick && !shellEl.hasAttribute("tabindex")) shellEl.tabIndex = 0;

  const draw = () => engine.drawTarget(target);

  const resizeObserver = new ResizeObserver(() => {
    if (body) body.rebuild(shellEl.offsetWidth || 120, shellEl.offsetHeight || 48, opts.radius);
    draw();
  });
  resizeObserver.observe(shellEl);

  function setLabelShift(x, y) {
    if (opts.innerEl) opts.innerEl.style.transform = `translate3d(${x.toFixed(2)}px, ${y.toFixed(2)}px, 0)`;
  }

  function tick(now) {
    const dt = Math.min((now - sim.last) / 1000, 0.032);
    sim.last = now;
    const lerpAlpha = 1 - Math.exp(-14 * dt);
    sim.hover += (sim.hoverTarget - sim.hover) * lerpAlpha;
    sim.press += (sim.pressTarget - sim.press) * lerpAlpha;

    let bodyActive = false;
    let energy = 0;
    if (body) {
      const res = body.step(dt);
      bodyActive = res.active;
      energy = res.energy;
      setLabelShift(res.labelShiftX, res.labelShiftY);
    }
    target.hover = sim.hover;
    target.press = Math.min(1.6, sim.press + energy * 0.65);
    draw();

    const uiActive = Math.abs(sim.hoverTarget - sim.hover) > 0.005 || Math.abs(sim.pressTarget - sim.press) > 0.005;
    sim.rafId = bodyActive || uiActive ? requestAnimationFrame(tick) : 0;
  }

  function startLoop() {
    if (!hasShader) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      target.hover = sim.hover = sim.hoverTarget;
      target.press = sim.press = sim.pressTarget;
      draw();
      return;
    }
    if (sim.rafId) return;
    sim.last = performance.now();
    sim.rafId = requestAnimationFrame(tick);
  }

  function onPointerMove(event) {
    const rect = shellEl.getBoundingClientRect();
    target.pointerX = Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(1, rect.width)));
    target.pointerY = Math.max(0, Math.min(1, (event.clientY - rect.top) / Math.max(1, rect.height)));
    sim.hoverTarget = 1;
    if (sim.dragging && body) {
      const rawDx = event.clientX - sim.startX;
      const rawDy = event.clientY - sim.startY;
      if (Math.hypot(rawDx, rawDy) > DRAG_SUPPRESS_PX) sim.movedFar = true;
      body.updatePull(rawDx, rawDy);
    }
    startLoop();
  }

  function onPointerDown(event) {
    if (!body || event.button > 0) return;
    const rect = shellEl.getBoundingClientRect();
    sim.dragging = true;
    sim.pointerId = event.pointerId;
    sim.movedFar = false;
    sim.startX = event.clientX;
    sim.startY = event.clientY;
    sim.pressTarget = 1;
    try {
      shellEl.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic events carry no capturable pointer.
    }
    body.startGrab(event.clientX - (rect.left + rect.width * 0.5), event.clientY - (rect.top + rect.height * 0.5));
    startLoop();
  }

  function onRelease() {
    if (sim.dragging) {
      sim.dragging = false;
      if (sim.pointerId !== -1) {
        try {
          shellEl.releasePointerCapture(sim.pointerId);
        } catch {
          // Already released.
        }
      }
      sim.pointerId = -1;
      body?.release();
    }
    sim.pressTarget = 0;
    startLoop();
  }

  function onPointerLeave() {
    if (sim.dragging) return;
    sim.hoverTarget = 0;
    sim.pressTarget = 0;
    startLoop();
  }

  function onClickEvent(event) {
    if (sim.movedFar) {
      // A drag of the jelly is play, not a press.
      sim.movedFar = false;
      event.preventDefault();
      event.stopImmediatePropagation();
      return;
    }
    opts.onClick?.(event);
  }

  function onKeyDown(event) {
    if (event.key !== "Enter" && event.key !== " ") return;
    if (event.target !== shellEl) return;
    body?.tap();
    startLoop();
    if (shellEl.tagName === "BUTTON") return; // a native button fires its own click
    event.preventDefault();
    opts.onClick?.(event);
  }

  const listeners = [["pointermove", onPointerMove], ["pointerleave", onPointerLeave]];
  if (interactive) {
    listeners.push(["pointerdown", onPointerDown], ["pointerup", onRelease], ["pointercancel", onRelease], ["keydown", onKeyDown]);
  }
  listeners.push(["click", onClickEvent]);
  for (const [type, fn] of listeners) shellEl.addEventListener(type, fn);

  return {
    get hasShader() {
      return hasShader;
    },

    /** Change glass options in place. `interactive`, `engine` and `innerEl` are fixed at attach. */
    update(partial) {
      const next = { ...partial };
      delete next.interactive;
      delete next.engine;
      delete next.innerEl;
      if ("finish" in next) finishCode(next.finish);
      Object.assign(opts, next);
      Object.assign(target, {
        radius: opts.radius,
        bezel: opts.bezel,
        refraction: opts.refraction,
        dispersion: opts.dispersion,
        frost: opts.frost,
        scrim: opts.scrim,
        finish: finishCode(opts.finish),
        pad: pad(),
      });
      applyShellStyle();
      if (body && "radius" in next) body.rebuild(shellEl.offsetWidth || 120, shellEl.offsetHeight || 48, opts.radius);
      draw();
    },

    redraw: draw,

    /** Play the keyboard tap jiggle (interactive glass only). */
    tap() {
      body?.tap();
      startLoop();
    },

    destroy() {
      for (const [type, fn] of listeners) shellEl.removeEventListener(type, fn);
      resizeObserver.disconnect();
      if (sim.rafId) cancelAnimationFrame(sim.rafId);
      sim.rafId = 0;
      if (hasShader) engine.unregister(target);
      setLabelShift(0, 0);
      shellEl.classList.remove("lg-shell", "lg-interactive", "lg-webgl", "lg-fallback", "lg-finish-clear", "lg-finish-white");
      ctx?.clearRect(0, 0, canvasEl.width, canvasEl.height);
    },
  };
}
