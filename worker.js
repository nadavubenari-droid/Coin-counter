importScripts("refs.js?v=25", "mlp.js?v=25", "gbt.js?v=25", "detect.js?v=25");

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

// exact area-averaging resize (matches OpenCV INTER_AREA used for training)
function areaResize(src, W, H, tw, th) {
  if (tw === W && th === H) return src;
  const sx = W / tw, sy = H / th, tmp = new Float32Array(tw * H * 3), out = new Uint8ClampedArray(tw * th * 4);
  for (let x = 0; x < tw; x++) {
    const a = x * sx, b = a + sx;
    for (let X = Math.floor(a); X < Math.min(W, Math.ceil(b)); X++) {
      const wgt = Math.min(b, X + 1) - Math.max(a, X); if (wgt <= 0) continue;
      for (let y = 0; y < H; y++) { const i = (y * W + X) * 4, o = (y * tw + x) * 3; tmp[o] += src[i] * wgt; tmp[o + 1] += src[i + 1] * wgt; tmp[o + 2] += src[i + 2] * wgt; }
    }
  }
  const acc = new Float32Array(3);
  for (let y = 0; y < th; y++) {
    const a = y * sy, b = a + sy;
    for (let x = 0; x < tw; x++) {
      acc[0] = acc[1] = acc[2] = 0;
      for (let Y = Math.floor(a); Y < Math.min(H, Math.ceil(b)); Y++) {
        const wgt = Math.min(b, Y + 1) - Math.max(a, Y); if (wgt <= 0) continue;
        const o = (Y * tw + x) * 3; acc[0] += tmp[o] * wgt; acc[1] += tmp[o + 1] * wgt; acc[2] += tmp[o + 2] * wgt;
      }
      const q = (y * tw + x) * 4, n = sx * sy;
      out[q] = acc[0] / n + 0.5; out[q + 1] = acc[1] / n + 0.5; out[q + 2] = acc[2] / n + 0.5; out[q + 3] = 255;
    }
  }
  return out;
}

self.onmessage = async e => {
  const { id, buf, extra, probe, mine } = e.data;
  let { w, h } = e.data;
  if (probe) { const s = await loadModel(); self.postMessage({ id, ok: true, res: { model: !!s } }); return; }
  try {
    let rgba = new Uint8ClampedArray(buf);
    if (e.data.tw && (e.data.tw !== w || e.data.th !== h)) { rgba = areaResize(rgba, w, h, e.data.tw, e.data.th); w = e.data.tw; h = e.data.th; }
    const sess = await loadModel();
    let r = null;
    if (sess) { try { r = await detectML(sess, rgba, w, h); } catch (err) { r = null; } }
    if (!r) {
      r = self.detectCoins(rgba, w, h, { wantB64: true, extraRefs: extra, mine });
      r.coins.forEach(c => { delete c.tm; delete c.desc; });
    }
    self.postMessage({ id, ok: true, res: r });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
