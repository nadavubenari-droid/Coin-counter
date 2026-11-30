importScripts("refs.js?v=49", "mlp.js?v=49", "gbt.js?v=49", "detect.js?v=49");

/* ---------- trained model (model/coins.onnx), used automatically when present ---------- */
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const CLASSES = ["0.1", "0.5", "1", "2", "5", "10"];
const CLS = { "0.1": "G", "0.5": "G", "1": "S", "2": "S", "5": "S", "10": "B" };
const S = 640;
let ml = null, mc = null; // Promise<session|null> for the scene model and the engraving model

function ortReady() { if (!self.ort) { importScripts(ORT + "ort.min.js"); self.ort.env.wasm.wasmPaths = ORT; self.ort.env.wasm.numThreads = 1; } }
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
let ms = null; function loadSilver() { return ms || (ms = loadOnnx("model/coin_silver.onnx", 50000)); }
let mg = null; function loadGold() { return mg || (mg = loadOnnx("model/coin_gold.onnx", 50000)); }
function rot90(c) { const o = new Uint8ClampedArray(c.length); for (let y = 0; y < CROP; y++) for (let x = 0; x < CROP; x++) { const s = (y * CROP + x) * 3, d = (x * CROP + (CROP - 1 - y)) * 3; o[d] = c[s]; o[d + 1] = c[s + 1]; o[d + 2] = c[s + 2]; } return o; }
// the silver expert (1 / 2 / 5 ₪): each silver coin judged from 4 turns; adds its opinion to the engraving model's
async function silverExpert(sess, res) {
  const SV = ["1", "2", "5"], idx = res.coins.map((c, i) => i).filter(i => SV.includes(res.coins[i].d));
  if (!idx.length) return res;
  const batch = []; for (const i of idx) { let c = res.coins[i]._crop; for (let k = 0; k < 4; k++) { batch.push(c); c = rot90(c); } }
  const P = await classify(sess, batch);
  idx.forEach((i, q) => {
    const c = res.coins[i], a = [0, 0, 0];
    for (let k = 0; k < 4; k++) for (let j = 0; j < 3; j++) a[j] += P[q * 4 + k][j] / 4;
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
  const batch = []; for (const i of idx) { let c = crops[i]; for (let k = 0; k < 4; k++) { batch.push(c); c = rot90(c); } }
  const P = await classify(sess, batch);
  // size is evidence too (½ = 26 mm, 10 ag = 22 mm): the photo's scale from all coins, when they agree on one
  const ks = res.coins.filter(c => MM[c.d]).map(c => c.r / MM[c.d]).sort((a, b) => a - b);
  let s = ks.length >= 3 ? ks[ks.length >> 1] : 0;
  if (s && ks.filter(v => Math.abs(v / s - 1) < 0.06).length < ks.length * 0.6) s = 0;
  idx.forEach((i, q) => {
    let a = 0; for (let k = 0; k < 4; k++) a += P[q * 4 + k][0] / 4; // P(10 ag) from the engraving
    const c = res.coins[i];
    let z = Math.log(Math.max(a, 1e-4) / Math.max(1 - a, 1e-4));
    if (s) { const mm = c.r / s; z += 25 * (Math.abs(Math.log(mm / 26)) - Math.abs(Math.log(mm / 22))); }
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
      if (px >= 0.85 && !c.both) { drop.add(c); return; }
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

/* ---------- gatekeeper: is there really a coin, centred, in this circle? ---------- */
async function gatekeeper(sess, res) {
  const P = await classify(sess, res.coins.map(c => c._crop));
  res.coins = res.coins.filter((c, i) => {
    const pn = P[i][1]; c.fake = +pn.toFixed(3);
    if (c.both) return pn < 0.99;        // both detectors saw it: only an overwhelming verdict removes it
    if (c.yoloOnly) return pn < 0.5;     // only the scene model saw it: it must look like a coin
    return pn < 0.9;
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
    if (edge && sure < 0.9) return false;
    // a coin half hidden under others gets an unsure engraving verdict: only drop it when the model says "not a coin"
    if (c.notCoin != null ? c.notCoin >= 0.5 : (c.engP != null && sure < 0.5)) return false;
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
  if (probe) { const s = await loadModel(), k = await loadCls(); self.postMessage({ id, ok: true, res: { model: !!s, cls: !!k, gold: !!(await loadGold()), real: !!(await loadReal()), silver: !!(await loadSilver()) } }); return; }
  try {
    const full = new Uint8ClampedArray(buf), tw = e.data.tw || w, th = e.data.th || h;
    // built-in detector: several looks at the photo (sizes and rotations), then a vote per coin
    let r = self.detectCoinsTTA(full, w, h, tw, th, { wantB64: true, extraRefs: extra, mine });
    r.coins.forEach(c => { delete c.tm; delete c.desc; });
    const sess = await loadModel();
    if (sess) {
      try { r = fuse(r, await detectML(sess, self.areaResize(full, w, h, tw, th), tw, th), tw, th); } catch (err) { /* keep built-in result */ }
    }
    // close-ups from the full-resolution photo: for the engraving model, and kept with the photo for training
    const S = w / tw, crops = r.coins.map(c => cropCoin(full, w, h, c.x * S, c.y * S, c.r * S));
    r.coins.forEach((c, i) => (c._crop = crops[i])); // each close-up travels with its coin
    const cls = await loadCls();
    if (cls && crops.length) { try { r = engraving(r, await classify(cls, crops)); } catch (err) { /* keep */ } }
    const silver = await loadSilver();
    if (silver && r.coins.length) { try { r = await silverExpert(silver, r); } catch (err) { /* keep */ } }
    const gold = await loadGold();
    if (gold && r.coins.length) { try { r = await goldExpert(gold, r, r.coins.map(c => c._crop)); } catch (err) { /* keep */ } }
    const real = await loadReal();
    if (real && r.coins.length) { try { r = await gatekeeper(real, r); } catch (err) { /* keep */ } }
    r = doubtful(r, tw, th);
    r = sizeCheck(r); // may drop coins: keep each close-up with its own coin
    r.crops = r.coins.map(c => { const b = c._crop.buffer; delete c._crop; return b; }); r.crop = CROP;
    self.postMessage({ id, ok: true, res: r }, r.crops);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
