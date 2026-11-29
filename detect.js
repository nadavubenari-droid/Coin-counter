/* Coin detector — runs fully on the device, no network, no AI.
   detectCoins(rgba, w, h) -> {coins:[{x,y,r,d,cls}], uncertain}
   x,y,r in pixels of the given image. d = denomination key, cls = G/S/B colour class. */
(function (root) {
  const MM = { "0.1": 22, "0.5": 26, "1": 18, "2": 21.6, "5": 24, "10": 23 };
  const ALLOWED = { G: ["0.1", "0.5"], S: ["1", "2", "5"], B: ["10"] };

  function boxBlur(src, w, h, rad) {
    const tmp = new Float32Array(src.length), out = new Float32Array(src.length), n = 2 * rad + 1;
    for (let y = 0; y < h; y++) {
      let s = 0;
      for (let x = -rad; x <= rad; x++) s += src[y * w + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) {
        tmp[y * w + x] = s / n;
        s += src[y * w + Math.min(w - 1, x + rad + 1)] - src[y * w + Math.max(0, x - rad)];
      }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let y = -rad; y <= rad; y++) s += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) {
        out[y * w + x] = s / n;
        s += tmp[Math.min(h - 1, y + rad + 1) * w + x] - tmp[Math.max(0, y - rad) * w + x];
      }
    }
    return out;
  }
  // separable square max/min filter on Uint8 mask or Float32 field
  function filt(src, w, h, rad, isMax, Ctor) {
    const tmp = new Ctor(src.length), out = new Ctor(src.length);
    const pick = isMax ? (a, b) => (a > b ? a : b) : (a, b) => (a < b ? a : b);
    for (let y = 0; y < h; y++) {
      const o = y * w;
      for (let x = 0; x < w; x++) {
        let v = src[o + x];
        const a = Math.max(0, x - rad), b = Math.min(w - 1, x + rad);
        for (let k = a; k <= b; k++) v = pick(v, src[o + k]);
        tmp[o + x] = v;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        let v = tmp[y * w + x];
        const a = Math.max(0, y - rad), b = Math.min(h - 1, y + rad);
        for (let k = a; k <= b; k++) v = pick(v, tmp[k * w + x]);
        out[y * w + x] = v;
      }
    }
    return out;
  }
  function otsu(vals) {
    const hist = new Float64Array(256);
    for (let i = 0; i < vals.length; i++) hist[vals[i]]++;
    const total = vals.length;
    let sum = 0;
    for (let i = 0; i < 256; i++) sum += i * hist[i];
    let sumB = 0, wB = 0, best = 0, t = 0;
    for (let i = 0; i < 256; i++) {
      wB += hist[i]; if (!wB) continue;
      const wF = total - wB; if (!wF) break;
      sumB += i * hist[i];
      const mB = sumB / wB, mF = (sum - sumB) / wF, v = wB * wF * (mB - mF) * (mB - mF);
      if (v > best) { best = v; t = i; }
    }
    return t;
  }
  // exact Euclidean distance transform (Felzenszwalb) of foreground pixels
  function edt(mask, w, h) {
    const INF = 1e12, f = new Float64Array(Math.max(w, h)), d = new Float64Array(w * h);
    const v = new Int32Array(Math.max(w, h)), z = new Float64Array(Math.max(w, h) + 1), g = new Float64Array(Math.max(w, h));
    function pass(n) {
      let k = 0; v[0] = 0; z[0] = -INF; z[1] = INF;
      for (let q = 1; q < n; q++) {
        let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
        while (s <= z[k]) { k--; s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); }
        k++; v[k] = q; z[k] = s; z[k + 1] = INF;
      }
      k = 0;
      for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; g[q] = (q - v[k]) * (q - v[k]) + f[v[k]]; }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) f[y] = mask[y * w + x] ? INF : 0;
      pass(h);
      for (let y = 0; y < h; y++) d[y * w + x] = g[y];
    }
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) f[x] = d[y * w + x];
      pass(w);
      for (let x = 0; x < w; x++) out[y * w + x] = Math.sqrt(g[x]);
    }
    return out;
  }
  function toLab(r, g, b) {
    const lin = c => { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
    const R = lin(r), G = lin(g), B = lin(b);
    let X = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047, Y = R * 0.2126 + G * 0.7152 + B * 0.0722, Z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
    const fn = t => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    X = fn(X); Y = fn(Y); Z = fn(Z);
    return [116 * Y - 16, 500 * (X - Y), 200 * (Y - Z)];
  }
  const median = a => { if (!a.length) return 0; const s = Float64Array.from(a).sort(); return s[s.length >> 1]; };

  function detectCoins(rgba, w, h) {
    const N = w * h;
    let R = new Float32Array(N), G = new Float32Array(N), B = new Float32Array(N);
    for (let i = 0; i < N; i++) { R[i] = rgba[4 * i]; G[i] = rgba[4 * i + 1]; B[i] = rgba[4 * i + 2]; }
    R = boxBlur(R, w, h, 2); G = boxBlur(G, w, h, 2); B = boxBlur(B, w, h, 2);
    const L = new Float32Array(N), A = new Float32Array(N), Bb = new Float32Array(N), gray = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const lab = toLab(R[i], G[i], B[i]); L[i] = lab[0] * 2.55; A[i] = lab[1]; Bb[i] = lab[2];
      gray[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];
    }
    // background colour from the border
    const bw = Math.max(4, Math.round(Math.min(w, h) * 0.01)), bl = [], ba = [], bb = [];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (x >= bw && x < w - bw && y >= bw && y < h - bw) continue;
      if ((x + y) % 3) continue;
      const i = y * w + x; bl.push(L[i]); ba.push(A[i]); bb.push(Bb[i]);
    }
    const bgL = median(bl), bgA = median(ba), bgB = median(bb);
    const d8 = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      const dl = L[i] - bgL, da = A[i] - bgA, db = Bb[i] - bgB;
      d8[i] = Math.min(255, Math.sqrt(dl * dl + da * da + db * db) * 2);
    }
    const t = Math.max(18, otsu(d8));
    let mask = new Uint8Array(N);
    for (let i = 0; i < N; i++) mask[i] = d8[i] > t ? 1 : 0;
    // edges (Sobel on gray)
    const edge = new Uint8Array(N);
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = gray[i - w + 1] + 2 * gray[i + 1] + gray[i + w + 1] - gray[i - w - 1] - 2 * gray[i - 1] - gray[i + w - 1];
      const gy = gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1] - gray[i - w - 1] - 2 * gray[i - w] - gray[i - w + 1];
      if (Math.abs(gx) + Math.abs(gy) > 90) edge[i] = 1;
    }
    const s = Math.min(w, h) / 600; // scale morphology to image size
    const ed = filt(edge, w, h, Math.max(1, Math.round(2 * s)), true, Uint8Array);
    for (let i = 0; i < N; i++) mask[i] |= ed[i];
    // close
    const rc = Math.max(2, Math.round(4 * s));
    mask = filt(filt(mask, w, h, rc, true, Uint8Array), w, h, rc, false, Uint8Array);
    // fill holes: flood background from border
    const outside = new Uint8Array(N), stack = [];
    const push = i => { if (!mask[i] && !outside[i]) { outside[i] = 1; stack.push(i); } };
    for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); }
    for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
    while (stack.length) {
      const i = stack.pop(), x = i % w;
      if (x > 0) push(i - 1); if (x < w - 1) push(i + 1); if (i >= w) push(i - w); if (i < N - w) push(i + w);
    }
    for (let i = 0; i < N; i++) mask[i] = outside[i] ? 0 : 1;
    // open (removes thin bridges & specks)
    const ro = Math.max(3, Math.round(7 * s));
    mask = filt(filt(mask, w, h, ro, false, Uint8Array), w, h, ro, true, Uint8Array);
    // if almost everything is "foreground", the background guess failed
    let fg = 0; for (let i = 0; i < N; i++) fg += mask[i];
    const dt = edt(mask, w, h);
    // components → typical radius
    const lbl = new Int32Array(N), rads = [];
    let n = 0;
    for (let i = 0; i < N; i++) {
      if (!mask[i] || lbl[i]) continue;
      n++; let mx = 0; stack.length = 0; stack.push(i); lbl[i] = n;
      while (stack.length) {
        const j = stack.pop(), x = j % w; if (dt[j] > mx) mx = dt[j];
        const nb = [x > 0 ? j - 1 : -1, x < w - 1 ? j + 1 : -1, j - w, j + w];
        for (const k of nb) if (k >= 0 && k < N && mask[k] && !lbl[k]) { lbl[k] = n; stack.push(k); }
      }
      rads.push(mx);
    }
    if (!rads.length) return { coins: [], uncertain: false, failed: fg > N * 0.9 };
    const rmax = Math.max(...rads);
    const Rt = median(rads.filter(r => r > 0.45 * rmax));
    const mf = filt(dt, w, h, Math.max(1, Math.round(Rt * 0.4)), true, Float32Array);
    const cand = [];
    for (let i = 0; i < N; i++) if (dt[i] > Rt * 0.5 && dt[i] >= mf[i] - 1e-3) cand.push(i);
    cand.sort((a, b) => dt[b] - dt[a]);
    const coins = [];
    for (const i of cand) {
      const x = i % w, y = (i / w) | 0, r = dt[i];
      let ok = true;
      for (const c of coins) if (Math.hypot(x - c.x, y - c.y) < Math.max(r, c.r) * 1.1) { ok = false; break; }
      if (ok) coins.push({ x, y, r });
    }
    // colour features
    for (const c of coins) {
      const inn = [], ring = [], st = Math.max(1, Math.round(c.r / 12));
      for (let yy = -c.r; yy <= c.r; yy += st) for (let xx = -c.r; xx <= c.r; xx += st) {
        const px = Math.round(c.x + xx), py = Math.round(c.y + yy);
        if (px < 0 || py < 0 || px >= w || py >= h) continue;
        const dd = Math.hypot(xx, yy) / c.r, i = py * w + px;
        if (dd < 0.5) inn.push(Bb[i]); else if (dd > 0.78 && dd < 0.95) ring.push(Bb[i]);
      }
      c.bIn = median(inn); c.bRing = median(ring);
      c.cls = c.bRing < 8 && c.bIn - c.bRing > 9 ? "B" : (c.bIn + c.bRing) / 2 > 19 ? "G" : "S";
    }
    // size: find px-per-mm scale that best explains all radii given colour classes
    const rs = coins.map(c => c.r);
    const lo = Math.min(...rs) / 15, hi = Math.max(...rs) / 8;
    const costs = [];
    for (let k = 0; k <= 300; k++) {
      const sc = lo * Math.pow(hi / lo, k / 300);
      let cost = 0;
      const lab = coins.map(c => {
        let best = 1e9, bd = null;
        for (const d of ALLOWED[c.cls]) { const e = Math.abs(Math.log(c.r / (sc * MM[d] / 2))); if (e < best) { best = e; bd = d; } }
        cost += best; return bd;
      });
      costs.push({ cost, lab: lab.join(","), arr: lab });
    }
    costs.sort((a, b) => a.cost - b.cost);
    const best = costs[0];
    coins.forEach((c, i) => (c.d = best.arr[i]));
    const tol = 0.012 * coins.length + 0.01;
    const uncertain = costs.some(c => c.cost <= best.cost + tol && c.lab !== best.lab) || coins.every(c => c.cls === "S") || coins.every(c => c.cls === "G");
    return { coins: coins.map(c => ({ x: c.x, y: c.y, r: c.r, d: c.d, cls: c.cls, bIn: c.bIn, bRing: c.bRing })), uncertain };
  }
  root.detectCoins = detectCoins;
  if (typeof module !== "undefined") module.exports = { detectCoins };
})(typeof self !== "undefined" ? self : this);
