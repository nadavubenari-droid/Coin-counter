importScripts("refs.js?v=67", "mlp.js?v=67", "gbt.js?v=67", "detect.js?v=67");

/* ---------- trained model (model/coins.onnx), used automatically when present ---------- */
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const CLASSES = ["0.1", "0.5", "1", "2", "5", "10"];
const CLS = { "0.1": "G", "0.5": "G", "1": "S", "2": "S", "5": "S", "10": "B" };
const S = 640;
let ml = null, mc = null; // Promise<session|null> for the scene model and the engraving model

// several processor cores at once when the page allows it (cross-origin isolated); "?t=1" forces one core (the app's fallback)
const THREADS = self.crossOriginIsolated && new URL(self.location.href).searchParams.get("t") !== "1" ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
function ortReady() { if (!self.ort) { importScripts(ORT + "ort.min.js"); self.ort.env.wasm.wasmPaths = ORT; self.ort.env.wasm.numThreads = THREADS; } }
async function loadOnnx(url, minSize) {
  try {
    const r = await fetch(url, { cache: "no-cache" });
    if (!r.ok) return null;
    const buf = await r.arrayBuffer();
    if (buf.byteLength < minSize) return null;
    ortReady();
    return await self.ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  } catch (e) { return null; }
}
function loadModel() { return ml || (ml = loadOnnx("model/coins.onnx", 100000)); }
function loadCls() { return mc || (mc = loadOnnx("model/coin_cls.onnx", 50000)); }
let mr = null; function loadReal() { return mr || (mr = loadOnnx("model/coin_real.onnx", 50000)); }
let ma = null; function loadAll() { return ma || (ma = loadOnnx("model/coin_all.onnx", 50000)); }
let mb = null; function loadBlur() { return mb || (mb = loadOnnx("model/coin_blur.onnx", 50000)); }
let ms = null; function loadSilver() { return ms || (ms = loadOnnx("model/coin_silver.onnx", 50000)); }
let mg = null; function loadGold() { return mg || (mg = loadOnnx("model/coin_gold.onnx", 50000)); }
function rot90(c) { const o = new Uint8ClampedArray(c.length); for (let y = 0; y < CROP; y++) for (let x = 0; x < CROP; x++) { const s = (y * CROP + x) * 3, d = (x * CROP + (CROP - 1 - y)) * 3; o[d] = c[s]; o[d + 1] = c[s + 1]; o[d + 2] = c[s + 2]; } return o; }
// the blur expert: trained only on far / blurry coins. Its voice grows as the coin gets smaller in the photo
async function blurExpert(sess, res) {
  const A = await multiView(sess, res.coins);
  res.coins.forEach((c, i) => {
    const b = A[i]; if (!b || !c.engProbs) return;
    const R = c._R || 100, w = Math.max(0.1, Math.min(0.7, (90 - R) / 80)); // ~0.7 for tiny coins, 0.1 for big sharp ones
    const p = c.engProbs.map((v, k) => (1 - w) * v + w * (b[k] || 0));
    c.blurP = +Math.max(...b).toFixed(3); c.blurW = +w.toFixed(2);
    const top = p.indexOf(Math.max(...p)), d = CLASSES[top];
    c.engProbs = p; c.eng = d || c.eng; c.engP = p[top];
    if (d && d !== c.d && p[top] >= 0.6 && allowedLook(c, d)) { c.d = d; c.cls = CLS[d]; c.byBlur = true; }
  });
  return res;
}
// the silver expert (1 / 2 / 5 ₪): each silver coin judged from 4 turns; adds its opinion to the engraving model's
async function silverExpert(sess, res) {
  const SV = ["1", "2", "5"], idx = res.coins.map((c, i) => i).filter(i => SV.includes(res.coins[i].d));
  if (!idx.length) return res;
  const A = await multiView(sess, idx.map(i => res.coins[i]));
  idx.forEach((i, q) => {
    const c = res.coins[i], a = [0, 0, 0];
    for (let j = 0; j < 3; j++) a[j] = A[q][j];
    const e = c.engP != null && SV.includes(c.eng) ? SV.map(d => (d === c.eng ? c.engP : (1 - c.engP) / 2)) : [1 / 3, 1 / 3, 1 / 3];
    const s = a.map((v, j) => 0.6 * v + 0.4 * e[j]), j = s.indexOf(Math.max(...s));
    c.silver = SV[j]; c.silverP = +a[j].toFixed(3);
    if (s[j] >= 0.6 && SV[j] !== c.d) { c.d = SV[j]; c.bySilver = true; }
    if (s[j] >= 0.6) { c.eng = SV[j]; c.engP = Math.max(c.engP || 0, s[j]); } // the size check then respects it
  });
  return res;
}
// the brass expert (10 ag vs ½): each gold coin judged from 4 turns, then it decides when sure
async function goldExpert(sess, res, crops) {
  const idx = res.coins.map((c, i) => i).filter(i => res.coins[i].d === "0.1" || res.coins[i].d === "0.5");
  if (!idx.length) return res;
  const A = await multiView(sess, idx.map(i => res.coins[i]));
  // size is evidence too (½ = 26 mm, 10 ag = 22 mm): the photo's scale from all coins, when they agree on one
  const ks = res.coins.filter(c => MM[c.d]).map(c => c.r / MM[c.d]).sort((a, b) => a - b);
  let s = ks.length >= 3 ? ks[ks.length >> 1] : 0;
  if (s && ks.filter(v => Math.abs(v / s - 1) < 0.06).length < ks.length * 0.6) s = 0;
  idx.forEach((i, q) => {
    let a = A[q][0]; // P(10 ag) from the engraving, over all framings and turns
    const c = res.coins[i];
    let z = Math.log(Math.max(a, 1e-4) / Math.max(1 - a, 1e-4));
    // the deep engraving model's own 10 ag-vs-½ verdict counts as much as the brass expert's
    if (c.engProbs) { const p1 = c.engProbs[0], p5 = c.engProbs[1]; if (p1 + p5 > 0.3) z += Math.log(Math.max(p1, 1e-4) / Math.max(p5, 1e-4)); }
    // size helps, gently: a tilted camera makes far coins look smaller, so it must not outvote the engraving
    if (s) { const mm = c.r / s; z += 10 * (Math.abs(Math.log(mm / 26)) - Math.abs(Math.log(mm / 22))); }
    a = 1 / (1 + Math.exp(-z)); c.gold = +a.toFixed(3);
    const d = a >= 0.75 ? "0.1" : a <= 0.25 ? "0.5" : null;
    if (d && d !== c.d) { c.d = d; c.cls = "G"; c.byGold = true; }
  });
  return res;
}

/* ---------- close-ups: each coin cut from the FULL-resolution photo, so the engraving stays sharp ----------
   128 x 128 pixels, coin centred, its rim at 56 px from the centre (same framing for every photo size) */
const CROP = 128, RIM = 56;
function cropCoin(full, W, H, X, Y, R) {
  const out = new Uint8ClampedArray(CROP * CROP * 3), step = R / RIM, k = Math.max(1, Math.min(4, Math.ceil(step)));
  for (let j = 0; j < CROP; j++) for (let i = 0; i < CROP; i++) {
    let r = 0, g = 0, b = 0, n = 0;
    for (let v = 0; v < k; v++) for (let u = 0; u < k; u++) {
      const sx = Math.round(X + (i - CROP / 2 + (u + 0.5) / k) * step), sy = Math.round(Y + (j - CROP / 2 + (v + 0.5) / k) * step);
      if (sx < 0 || sy < 0 || sx >= W || sy >= H) { r += 114; g += 114; b += 114; } else { const o = (sy * W + sx) * 4; r += full[o]; g += full[o + 1]; b += full[o + 2]; }
      n++;
    }
    const o = (j * CROP + i) * 3; out[o] = r / n; out[o + 1] = g / n; out[o + 2] = b / n;
  }
  return out;
}
async function classify(sess, crops) {
  const n = crops.length, inp = new Float32Array(n * 3 * CROP * CROP), P = CROP * CROP;
  crops.forEach((c, q) => { for (let p = 0; p < P; p++) for (let ch = 0; ch < 3; ch++) inp[q * 3 * P + ch * P + p] = c[p * 3 + ch] / 255; });
  const feeds = {}; feeds[sess.inputNames[0]] = new self.ort.Tensor("float32", inp, [n, 3, CROP, CROP]);
  const o = (await sess.run(feeds))[sess.outputNames[0]].data, K = o.length / n, res = [];
  for (let q = 0; q < n; q++) { const z = Array.from(o.slice(q * K, q * K + K)), m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); res.push(e.map(v => v / s)); }
  return res;
}
// the engraving model's opinion joins the others; it decides when it is sure, within the colour / shape rules
function engraving(res, probs) {
  const drop = new Set();
  res.coins.forEach((c, q) => {
    let p = probs[q]; if (!p) return;
    if (p.length > CLASSES.length) { // the model can also say "not a coin"
      const px = p[CLASSES.length]; c.notCoin = +px.toFixed(3);
      // (dropping is left to the gatekeeper: under odd light the engraving model is too quick to say "not a coin")
      const s = p.slice(0, CLASSES.length).reduce((a, b) => a + b, 0) || 1; p = p.slice(0, CLASSES.length).map(v => v / s);
    }
    const S = {}; CLASSES.forEach((k, i) => (S[k] = 1.3 * p[i]));
    const hasP = c.gprob && Object.keys(c.gprob).length;
    if (hasP) for (const k in c.gprob) S[k] += 0.6 * c.gprob[k]; else S[c.d] += 0.5;
    if (c.both) S[c.d] += 0.25;
    const order = Object.entries(S).sort((a, b) => b[1] - a[1]).map(e => e[0]);
    // a very sure engraving outranks the outline test (12 corners are hard to see on small or tilted coins)
    const ok = k => allowedLook(c, k) || (k === "5" && p[4] >= 0.9 && allowedLook(Object.assign({}, c, { not12: false }), k));
    // switching between brass and silver (or to/from the two-tone 10) needs a very sure engraving: colour is strong evidence too
    const fam = k => CLS[k];
    const okFam = k => fam(k) === fam(c.d) || p[CLASSES.indexOf(k)] >= 0.95;
    // the engraving model has proven more reliable than the colour cues (a palm-side 10 ₪ can look plain brass): when it is clearly sure, it decides
    const top = p.indexOf(Math.max(...p));
    const d = p[top] >= 0.8 ? CLASSES[top] : (order.find(k => ok(k) && okFam(k)) || c.d);
    c.eng = CLASSES[p.indexOf(Math.max(...p))]; c.engP = Math.max(...p);
    c.engProbs = p;
    if (d !== c.d) { c.d = d; c.cls = CLS[d]; c.byEngraving = true; }
  });
  if (drop.size) { res.coins = res.coins.filter(c => !drop.has(c)); res.dropped = drop.size; }
  return res;
}

async function detectML(sess, rgba, w, h) {
  // letterbox into 640x640 (grey padding), bilinear resize
  const k = Math.min(S / w, S / h), nw = Math.round(w * k), nh = Math.round(h * k);
  const px = Math.floor((S - nw) / 2), py = Math.floor((S - nh) / 2);
  const inp = new Float32Array(3 * S * S).fill(114 / 255);
  for (let y = 0; y < nh; y++) {
    const sy = Math.min(h - 1, (y + 0.5) / k - 0.5), y0 = Math.max(0, Math.floor(sy)), y1 = Math.min(h - 1, y0 + 1), fy = Math.max(0, sy - y0);
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(w - 1, (x + 0.5) / k - 0.5), x0 = Math.max(0, Math.floor(sx)), x1 = Math.min(w - 1, x0 + 1), fx = Math.max(0, sx - x0);
      const o = (y + py) * S + x + px;
      for (let c = 0; c < 3; c++) {
        const v = (rgba[(y0 * w + x0) * 4 + c] * (1 - fx) + rgba[(y0 * w + x1) * 4 + c] * fx) * (1 - fy) +
                  (rgba[(y1 * w + x0) * 4 + c] * (1 - fx) + rgba[(y1 * w + x1) * 4 + c] * fx) * fy;
        inp[c * S * S + o] = v / 255;
      }
    }
  }
  const feeds = {}; feeds[sess.inputNames[0]] = new self.ort.Tensor("float32", inp, [1, 3, S, S]);
  const out = (await sess.run(feeds))[sess.outputNames[0]];
  const rows = out.dims[1], n = out.dims[2], d = out.data; // [1, 4 + classes, anchors]
  const boxes = [];
  for (let i = 0; i < n; i++) {
    let best = 0, bc = 0;
    for (let c = 4; c < rows; c++) { const v = d[c * n + i]; if (v > best) { best = v; bc = c - 4; } }
    if (best < 0.3) continue;
    boxes.push({ x: d[i], y: d[n + i], w: d[2 * n + i], h: d[3 * n + i], s: best, c: bc });
  }
  boxes.sort((a, b) => b.s - a.s);
  const iou = (a, b) => {
    const ix = Math.max(0, Math.min(a.x + a.w / 2, b.x + b.w / 2) - Math.max(a.x - a.w / 2, b.x - b.w / 2));
    const iy = Math.max(0, Math.min(a.y + a.h / 2, b.y + b.h / 2) - Math.max(a.y - a.h / 2, b.y - b.h / 2));
    return (ix * iy) / (a.w * a.h + b.w * b.h - ix * iy);
  };
  const keep = [];
  for (const b of boxes) if (keep.every(q => iou(q, b) < 0.45)) keep.push(b);
  const coins = keep.map(b => {
    const dd = CLASSES[b.c] || "1";
    return { x: (b.x - px) / k, y: (b.y - py) / k, r: (b.w + b.h) / 4 / k, d: dd, cls: CLS[dd], conf: b.s };
  }).filter(c => c.x >= 0 && c.y >= 0 && c.x <= w && c.y <= h);
  return { coins, uncertain: coins.some(c => c.conf < 0.5), ml: true };
}


/* ---------- thorough mode: more looks at every coin ---------- */
// precise radius from the full-resolution photo: edge search along rays + robust circle fit
// precise centre & rim of one coin on the full-resolution photo (edge search along rays + robust circle fit)
function refineHR(full, W, H, cx, cy, R, mode) {
  const L = (x, y) => { const x0 = Math.max(0, Math.min(W - 2, x | 0)), y0 = Math.max(0, Math.min(H - 2, y | 0)), fx = x - x0, fy = y - y0;
    const g = (xx, yy) => { const o = (yy * W + xx) * 4; return 0.3 * full[o] + 0.59 * full[o + 1] + 0.11 * full[o + 2]; };
    return (g(x0, y0) * (1 - fx) + g(x0 + 1, y0) * fx) * (1 - fy) + (g(x0, y0 + 1) * (1 - fx) + g(x0 + 1, y0 + 1) * fx) * fy; };
  const pts = [], N = 120;
  for (let k = 0; k < N; k++) {
    const a = 2 * Math.PI * k / N, ca = Math.cos(a), sa = Math.sin(a);
    const prof = []; for (let t = 0.78 * R; t <= 1.22 * R; t += 0.5) prof.push(L(cx + ca * t, cy + sa * t));
    let best = 0, bi = -1;
    for (let i = 2; i < prof.length - 2; i++) { const gr = Math.abs(prof[i + 2] + prof[i + 1] - prof[i - 1] - prof[i - 2]); if (gr > best) { best = gr; bi = i; } }
    if (mode === 'outer' && bi > 0) { for (let i = prof.length - 3; i > bi; i--) { const gr = Math.abs(prof[i + 2] + prof[i + 1] - prof[i - 1] - prof[i - 2]); if (gr > 0.45 * best) { bi = i; break; } } }
    if (bi > 0 && best > 12) pts.push([cx + ca * (0.78 * R + bi * 0.5), cy + sa * (0.78 * R + bi * 0.5), best]);
  }
  if (pts.length < 30) return null;
  let use = pts, fit = null;
  for (let it = 0; it < 3; it++) {
    let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sz = 0, sxz = 0, syz = 0, n = use.length;
    for (const [x, y] of use) { const z = x * x + y * y; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; sz += z; sxz += x * z; syz += y * z; }
    const A = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]], b = [sxz, syz, sz];
    const det = m => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(A); if (!D) return null;
    const sol = [0, 1, 2].map(j => det(A.map((r, i) => r.map((v, q) => (q === j ? b[i] : v)))) / D);
    const fx = sol[0] / 2, fy = sol[1] / 2, fr = Math.sqrt(sol[2] + fx * fx + fy * fy);
    fit = { x: fx, y: fy, r: fr };
    const res = pts.map(([x, y]) => Math.abs(Math.hypot(x - fx, y - fy) - fr)); const med = res.slice().sort((a, b) => a - b)[res.length >> 1];
    use = pts.filter((p, i) => res[i] <= Math.max(1, 2.5 * med));
  }
  if (Math.abs(fit.r / R - 1) > 0.18 || Math.hypot(fit.x - cx, fit.y - cy) > 0.2 * R) return null;
  return Object.assign(fit, { n: use.length / N });
}

// every close-up of a coin: 3 framings (slightly tighter / exact / looser) x 4 turns
function views(c) { const out = []; let x = c._crop; for (let k = 0; k < 4; k++) { out.push(x); x = rot90(x); } return out; } // 4 turns: measured as good as 12 views, 3x less work
async function runViews(sess, list) { const P = []; for (let s = 0; s < list.length; s += 48) P.push(...(await classify(sess, list.slice(s, s + 48)))); return P; }
// quick: one look first; only coins the model is not clearly sure about (top < 0.9, or any hint of "not a coin") get the 3 other turns.
// measured on 1,908 held-out video close-ups: same accuracy as always 4 turns (95.3% vs 95.2%), about 2/3 less work
async function multiView(sess, coins, quick) {
  const V = coins.map(c => views(c));
  if (!quick) {
    const all = [], own = []; V.forEach((vs, i) => vs.forEach(v => { all.push(v); own.push(i); }));
    const P = await runViews(sess, all), avg = coins.map(() => null), n = coins.map(() => 0);
    P.forEach((p, j) => { const i = own[j]; if (!avg[i]) avg[i] = p.map(() => 0); p.forEach((v, k) => (avg[i][k] += v)); n[i]++; });
    return avg.map((a, i) => (a ? a.map(v => v / n[i]) : null));
  }
  const first = await runViews(sess, V.map(v => v[0])), out = first.map(p => p.slice());
  const need = [];
  first.forEach((p, i) => { if (Math.max(...p.slice(0, CLASSES.length)) < 0.9 || (p.length > CLASSES.length && p[CLASSES.length] > 0.03)) need.push(i); });
  if (need.length) {
    const rest = [], own = []; need.forEach(i => V[i].slice(1).forEach(v => { rest.push(v); own.push(i); }));
    const P = await runViews(sess, rest), n = coins.map(() => 1);
    P.forEach((p, j) => { const i = own[j]; p.forEach((v, k) => (out[i][k] += v)); n[i]++; });
    need.forEach(i => { out[i] = out[i].map(v => v / n[i]); });
  }
  return out;
}
// the scene model also looks at the photo enlarged, in 4 overlapping quarters: small or far coins become clear
async function detectMLThorough(sess, full, w, h, tw, th) {
  const base = await detectML(sess, self.areaResize(full, w, h, tw, th), tw, th);
  const k = Math.min(2, Math.max(w, h) / Math.max(tw, th));
  if (k < 1.3) return base;
  const bw = Math.round(tw * k), bh = Math.round(th * k), big = self.areaResize(full, w, h, bw, bh);
  const Tw = Math.ceil(bw * 0.6), Th = Math.ceil(bh * 0.6), found = base.coins.map(c => Object.assign({}, c));
  for (const ox of [0, bw - Tw]) for (const oy of [0, bh - Th]) {
    const tile = new Uint8ClampedArray(Tw * Th * 4);
    for (let y = 0; y < Th; y++) tile.set(big.subarray(((oy + y) * bw + ox) * 4, ((oy + y) * bw + ox + Tw) * 4), y * Tw * 4);
    const t = await detectML(sess, tile, Tw, Th);
    for (const c of t.coins) {
      const cut = (c.x - c.r < 2 && ox > 0) || (c.y - c.r < 2 && oy > 0) || (c.x + c.r > Tw - 2 && ox + Tw < bw) || (c.y + c.r > Th - 2 && oy + Th < bh);
      if (!cut) found.push(Object.assign({}, c, { x: (c.x + ox) / k, y: (c.y + oy) / k, r: c.r / k }));
    }
  }
  found.sort((a, b) => b.conf - a.conf);
  const kept = [];
  for (const c of found) if (!kept.some(q => Math.hypot(q.x - c.x, q.y - c.y) < Math.max(q.r, c.r) * 0.5)) kept.push(c);
  return { coins: kept, uncertain: kept.some(c => c.conf < 0.5), ml: true };
}

// look again, closer: a "coin" whose circle was drawn too big looks like a small coin on a big background and the gatekeeper
// rejects it. Try tighter circles and keep the one that looks most like a coin (stress lab: glare, checked cloth, tilt).
async function reframe(sess, res, full, w, h) {
  const SC = [1, 0.85, 0.72, 0.6], crops = [];
  res.coins.forEach(c => SC.forEach(s => crops.push(cropCoin(full, w, h, c._X, c._Y, c._R * s))));
  const P = []; for (let s = 0; s < crops.length; s += 48) P.push(...(await classify(sess, crops.slice(s, s + 48))));
  res.coins.forEach((c, i) => {
    let bj = 0; SC.forEach((s, j) => { if (P[i * 4 + j][1] < P[i * 4 + bj][1]) bj = j; });
    if (bj > 0 && P[i * 4 + bj][1] < P[i * 4][1] - 0.25 && P[i * 4 + bj][1] < 0.5) {
      const k = SC[bj]; c._R *= k; c.r *= k; c.reframed = k;
      c._views = [0.94, 1, 1.06].map(s => cropCoin(full, w, h, c._X, c._Y, c._R * s)); c._crop = c._views[1];
    }
  });
  return res;
}

/* ---------- gatekeeper: is there really a coin, centred, in this circle? ---------- */
async function gatekeeper(sess, res) {
  const P = await multiView(sess, res.coins);
  res.coins = res.coins.filter((c, i) => {
    const pn = P[i][P[i].length - 1]; c.fake = +pn.toFixed(3); // last output = "not a coin" (gatekeeper or unified model)
    // with the unified coin model (training 18 super): a circle goes only when it says "not a coin" clearly (>= 0.5), or when the
    // old gatekeeper is sure AND the coin model also leans that way. Held-out video: 99.6% of coins found (gatekeeper alone: 92.7%), same false finds
    const nc = c.notCoin;
    if (nc != null) return !((pn >= 0.95 && nc >= 0.03) || nc >= 0.5);
    // the stress lab showed real coins under glare / colour casts / blur scoring up to ~0.9 here: only near-certain verdicts remove
    if (c.both) return pn < 0.995;       // both detectors saw it
    if (c.yoloOnly) return pn < 0.95;    // found by the coin finder
    return pn < 0.97;
  });
  return res;
}

/* ---------- doubtful finds: a "coin" only one detector saw, that the engraving model can't confirm ----------
   (both detectors see nearly every real coin; lone finds at the photo's edge are mostly shadows, objects, frames) */
function doubtful(res, w, h) {
  if (!res.ml) return res; // the scene model isn't loaded: nothing to cross-check
  res.coins = res.coins.filter(c => {
    if (c.both) return true;
    const sure = c.engP || 0, edge = Math.min(c.x, c.y, w - c.x, h - c.y) < c.r * 1.3;
    if (edge && sure < 0.6) return false;
    // a coin half hidden under others gets an unsure engraving verdict: only drop it when the model says "not a coin"
    if (c.notCoin != null ? c.notCoin >= 0.9 : (c.engP != null && sure < 0.5)) return false;
    return true;
  });
  return res;
}

/* ---------- size check: in one photo, coins of one type are one size ----------
   1 ₪ 18 mm, 2 ₪ 21.6 mm, 5 ₪ 24 mm (10 ag 22, ½ 26, 10 ₪ 23). The photo's scale (pixels per mm) comes from
   all coins together; a silver coin whose size fits another silver type far better than its label is relabelled. */
const MM = { "0.1": 22, "0.5": 26, "1": 18, "2": 21.6, "5": 24, "10": 23 };
function sizeCheck(res) {
  // coins lie side by side: one whose centre sits inside another is a double detection
  const rank = c => (c.yoloOnly ? 0 : 2) + (c.both ? 1 : 0) + c.r / 1e4;
  const keep = res.coins.slice().sort((a, b) => rank(b) - rank(a)), kept = [];
  for (const c of keep) if (!kept.some(k => Math.hypot(k.x - c.x, k.y - c.y) < Math.max(k.r, c.r) * 0.8)) kept.push(c);
  if (kept.length < res.coins.length) res.coins = res.coins.filter(c => kept.includes(c));
  const cs = res.coins.filter(c => !c.yoloOnly && MM[c.d]);
  if (cs.length < 4) return res;
  for (let pass = 0; pass < 2; pass++) {
    const k = cs.map(c => c.r / MM[c.d]).sort((a, b) => a - b), s = k[k.length >> 1]; // px per mm
    const near = k.filter(v => Math.abs(v / s - 1) < 0.06).length;
    if (near < cs.length * 0.6) return res; // sizes don't agree on one scale (tilted photo): don't touch
    if (pass === 0) {
      // no Israeli coin is smaller than 18 mm or bigger than 26 mm: a "coin" far outside that is a shadow,
      // a cable curve, a button... drop it. A coin only the scene model saw must also have its type's size.
      res.coins = res.coins.filter(c => {
        const mm = c.r / s;
        if (mm < 15.5 || mm > 30) return false;
        if (c.yoloOnly && !(c.engP >= 0.9) && Math.abs(Math.log(mm / MM[c.d])) > 0.18) return false; // a sure engraving vouches for it
        return true;
      });
      for (let i = cs.length - 1; i >= 0; i--) if (!res.coins.includes(cs[i])) cs.splice(i, 1);
    }
    for (const c of cs) {
      if (c.cls === "G" || c.d === "10" || (c.d === "5" && c.is12) || (c.eng === c.d && c.engP >= 0.6)) continue; // the engraving outranks size (2 ₪ and 5 ₪ differ by only 11% in size) // 12 corners seen: that is a 5, whatever the size
      const mm = c.r / s, err = d => Math.abs(Math.log(mm / MM[d]));
      const fits = ["1", "2", "5"].filter(d => !(d === "5" && c.not12 && !c.is12));
      const best = fits.sort((a, b) => err(a) - err(b))[0];
      if (best !== c.d && err(c.d) > 0.1 && err(best) < 0.05) { c.d = best; c.cls = "S"; c.resized = true; }
    }
  }
  return res;
}

/* ---------- fusion: the built-in detector and the YOLO model each vote on every coin ---------- */
function fuse(base, yolo, w, h) {
  const used = new Set(), out = [], allowed = allowedLook;
  return fuseWith(base, yolo, used, out, allowed);
}
function allowedLook(c, d) { return LOOK(c, d); }
const LOOK = (c, d) => {
    if (d === "10" && c.twoTone === false) return false;                       // 10 sheqel = gold core in a silver ring
    if (d !== "10" && c.twoTone && (c.bIn - c.bRing) > 14) return false;
    if ((d === "0.1" || d === "0.5") && c.gam != null && c.gam < 0.08 && c.bIn < 4 && !c.twoTone) return false; // plainly grey: not brass
    if ((d === "1" || d === "2" || d === "5") && c.gam != null && c.gam > 0.92) return false;       // yellow coin is not silver
    if (d === "5" && c.is12 === false && c.not12) return false;                // round outline: not the 12-sided 5
    return true;
};
function fuseWith(base, yolo, used, out, allowed) {
  const ratios = []; // how the scene model's box size relates to the measured rim, in this photo
  for (const c of base.coins) {
    let bi = -1, bd = 1e9;
    yolo.coins.forEach((y, j) => {
      if (used.has(j)) return;
      const dd = Math.hypot(c.x - y.x, c.y - y.y);
      if (dd < Math.max(c.r, y.r) * 0.5 && dd < bd) { bd = dd; bi = j; }
    });
    if (bi < 0) { out.push(c); continue; }
    used.add(bi);
    const y = yolo.coins[bi]; ratios.push(c.r / y.r);
    if (y.d === c.d) { out.push(Object.assign({}, c, { both: true })); continue; }
    // disagreement: add up the evidence for every type and keep the best one the coin's look allows
    const P = Object.assign({ "0.1": 0, "0.5": 0, "1": 0, "2": 0, "5": 0, "10": 0 }, c.gprob || {});
    const hasP = c.gprob && Object.keys(c.gprob).length;
    if (!hasP) P[c.d] += 0.6; // classical decision without model probabilities: trust it like a confident vote
    P[c.d] += 0.15 * (c.agree || 1);  // the built-in pipeline's vote across its 3 looks
    P[y.d] += 0.7 * y.conf;
    const order = Object.entries(P).sort((a, b) => b[1] - a[1]).map(e => e[0]);
    const d = order.find(k => allowed(c, k)) || c.d;
    out.push(Object.assign({}, c, { d, cls: CLS[d], fused: true }));
  }
  // coins only YOLO saw: keep them when it is sure and they don't sit inside / on top of a known coin
  yolo.coins.forEach((y, j) => {
    if (used.has(j) || y.conf < 0.6) return;
    if (out.some(c => Math.hypot(c.x - y.x, c.y - y.y) < (c.r + y.r) * 0.7)) return;
    const fam = out.length ? out.map(c => c.r).sort((a, b) => a - b)[out.length >> 1] : y.r;
    if (y.r < fam / 1.8 || y.r > fam * 1.8) return; // a coin can't be half or double the others' size
    const k = ratios.length >= 3 ? ratios.slice().sort((a, b) => a - b)[ratios.length >> 1] : 1;
    out.push(Object.assign({}, y, { r: y.r * k, yoloOnly: true }));
  });
  return { coins: out, messy: base.messy, uncertain: base.uncertain || out.some(c => c.yoloOnly), tta: base.tta, ml: true };
}

self.onmessage = async e => {
  const { id, buf, extra, probe, mine } = e.data;
  let { w, h } = e.data;
  if (probe) { const s = await loadModel(), u = await loadAll(), k = u ? null : await loadCls(); self.postMessage({ id, ok: true, res: { model: !!s, all: !!u, cls: !!k, real: !u && !!(await loadReal()), threads: THREADS } }); return; }
  try {
    const full = new Uint8ClampedArray(buf), tw = e.data.tw || w, th = e.data.th || h;
    // built-in detector: several looks at the photo (sizes and rotations), then a vote per coin
    const say = t => self.postMessage({ id, progress: t });
    // measured: the coin finder (scanned whole + in 4 enlarged quarters) alone finds more coins than together with the
    // older hand-made detector, with no more false finds, and is far faster. The hand-made one is the fallback.
    let r = null;
    const sess = await loadModel();
    if (sess) {
      say("סורק את התמונה בהגדלה…");
      try { r = await detectMLThorough(sess, full, w, h, tw, th); r.coins.forEach(c => { c.yoloOnly = true; }); } catch (err) { r = null; }
    }
    if (!r) { r = self.detectCoinsTTA(full, w, h, tw, th, { wantB64: true, extraRefs: extra, mine }); r.coins.forEach(c => { delete c.tm; delete c.desc; }); }
    // close-ups from the full-resolution photo, each coin re-centred on its sharp rim first
    const S = w / tw;
    r.coins.forEach(c => {
      let X = c.x * S, Y = c.y * S, R = c.r * S;
      try { const f = refineHR(full, w, h, X, Y, R); if (f && f.n >= 0.5 && Math.abs(f.r / R - 1) < 0.12) { X = f.x; Y = f.y; R = f.r; } } catch {}
      c._crop = cropCoin(full, w, h, X, Y, R); c._R = R; c._X = X; c._Y = Y; // also kept with the photo for training
    });
    // measured in the stress lab + on your photos (see training/lab): the silver / brass / blur experts, the extra framings
    // and the look-again step cost time without improving results, so they are not run. One coin model + the gatekeeper.
    const all = await loadAll();                       // the unified model (type + "not a coin"), when it exists
    const cls = all || await loadCls();
    const real = all || await loadReal();
    say(`בוחן ${r.coins.length} מטבעות מ-4 כיוונים…`);
    if (cls && r.coins.length) { try { r = engraving(r, await multiView(cls, r.coins, true)); } catch (err) { /* keep */ } }
    if (real && r.coins.length) { say("מוודא שכל עיגול הוא מטבע…"); try { r = await gatekeeper(real, r); } catch (err) { /* keep */ } }
    r = doubtful(r, tw, th);
    r = sizeCheck(r); // may drop coins: keep each close-up with its own coin
    // coins whose final type the coin model is not sure about (< 0.8): measured on held-out video frames, this flags ~4% of coins and catches ~80% of the wrong ones
    r.unsureN = 0;
    r.coins.forEach(c => { const p = c.engProbs; if (!p) return; const i = CLASSES.indexOf(c.d), s = p.slice(0, 6).reduce((a, b) => a + b, 0);
      if (!(i >= 0 && s > 0 && p[i] / s >= 0.8)) { c.unsure = true; r.unsureN++; } });
    // maybe not a coin at all: the gatekeeper or the coin model leans towards "object" but not enough to remove it
        r.coins.forEach(c => { if (c.notCoin != null ? (((c.fake || 0) >= 0.6 && c.notCoin >= 0.01) || c.notCoin >= 0.2) : (c.fake || 0) >= 0.6) c.maybeNot = true; }); // held-out video: 2% of real coins flagged (was 21%)
    r.crops = r.coins.map(c => { const b = c._crop.buffer; delete c._crop; delete c._R; delete c._X; delete c._Y; return b; }); r.crop = CROP;
    self.postMessage({ id, ok: true, res: r }, r.crops);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
