importScripts("refs.js?v=30", "mlp.js?v=30", "gbt.js?v=30", "detect.js?v=30");

/* ---------- trained model (model/coins.onnx), used automatically when present ---------- */
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const CLASSES = ["0.1", "0.5", "1", "2", "5", "10"];
const CLS = { "0.1": "G", "0.5": "G", "1": "S", "2": "S", "5": "S", "10": "B" };
const S = 640;
let ml = null; // Promise<session|null>

function loadModel() {
  if (ml) return ml;
  ml = (async () => {
    try {
      const r = await fetch("model/coins.onnx", { cache: "no-cache" });
      if (!r.ok) return null;
      const buf = await r.arrayBuffer();
      if (buf.byteLength < 100000) return null;
      importScripts(ORT + "ort.min.js");
      self.ort.env.wasm.wasmPaths = ORT;
      self.ort.env.wasm.numThreads = 1;
      return await self.ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
    } catch (e) {
      return null;
    }
  })();
  return ml;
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

/* ---------- size check: in one photo, coins of one type are one size ----------
   1 ₪ 18 mm, 2 ₪ 21.6 mm, 5 ₪ 24 mm (10 ag 22, ½ 26, 10 ₪ 23). The photo's scale (pixels per mm) comes from
   all coins together; a silver coin whose size fits another silver type far better than its label is relabelled. */
const MM = { "0.1": 22, "0.5": 26, "1": 18, "2": 21.6, "5": 24, "10": 23 };
function sizeCheck(res) {
  const cs = res.coins.filter(c => !c.yoloOnly && MM[c.d]);
  if (cs.length < 4) return res;
  for (let pass = 0; pass < 2; pass++) {
    const k = cs.map(c => c.r / MM[c.d]).sort((a, b) => a - b), s = k[k.length >> 1]; // px per mm
    const near = k.filter(v => Math.abs(v / s - 1) < 0.06).length;
    if (near < cs.length * 0.6) return res; // sizes don't agree on one scale (tilted photo): don't touch
    for (const c of cs) {
      if (c.cls === "G" || c.d === "10") continue;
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
  const used = new Set(), out = [];
  const allowed = (c, d) => {
    if (d === "10" && c.twoTone === false) return false;                       // 10 sheqel = gold core in a silver ring
    if (d !== "10" && c.twoTone && (c.bIn - c.bRing) > 14) return false;
    if ((d === "0.1" || d === "0.5") && c.gam != null && c.gam < 0.15 && !c.twoTone) return false; // grey coin is not brass
    if ((d === "1" || d === "2" || d === "5") && c.gam != null && c.gam > 0.85) return false;       // yellow coin is not silver
    if (d === "5" && c.is12 === false && c.not12) return false;                // round outline: not the 12-sided 5
    return true;
  };
  for (const c of base.coins) {
    let bi = -1, bd = 1e9;
    yolo.coins.forEach((y, j) => {
      if (used.has(j)) return;
      const dd = Math.hypot(c.x - y.x, c.y - y.y);
      if (dd < Math.max(c.r, y.r) * 0.5 && dd < bd) { bd = dd; bi = j; }
    });
    if (bi < 0) { out.push(c); continue; }
    used.add(bi);
    const y = yolo.coins[bi];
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
    out.push(Object.assign({}, y, { yoloOnly: true }));
  });
  return { coins: out, messy: base.messy, uncertain: base.uncertain || out.some(c => c.yoloOnly), tta: base.tta, ml: true };
}

self.onmessage = async e => {
  const { id, buf, extra, probe, mine } = e.data;
  let { w, h } = e.data;
  if (probe) { const s = await loadModel(); self.postMessage({ id, ok: true, res: { model: !!s } }); return; }
  try {
    const full = new Uint8ClampedArray(buf), tw = e.data.tw || w, th = e.data.th || h;
    // built-in detector: several looks at the photo (sizes and rotations), then a vote per coin
    let r = self.detectCoinsTTA(full, w, h, tw, th, { wantB64: true, extraRefs: extra, mine });
    r.coins.forEach(c => { delete c.tm; delete c.desc; });
    const sess = await loadModel();
    if (sess) {
      try { r = fuse(r, await detectML(sess, self.areaResize(full, w, h, tw, th), tw, th), tw, th); } catch (err) { /* keep built-in result */ }
    }
    r = sizeCheck(r);
    self.postMessage({ id, ok: true, res: r });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
