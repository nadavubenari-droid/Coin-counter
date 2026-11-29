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
  // separable square max/min filter (van Herk / Gil-Werman: cost independent of radius)
  function filt(src, w, h, rad, isMax, Ctor) {
    const tmp = new Ctor(src.length), out = new Ctor(src.length);
    const pick = isMax ? (a, b) => (a > b ? a : b) : (a, b) => (a < b ? a : b);
    const K = 2 * rad + 1, n = Math.max(w, h), L = n + 2 * rad + K;
    const buf = new Float64Array(L), g = new Float64Array(L), hh = new Float64Array(L);
    const pad = isMax ? -Infinity : Infinity;
    function line(get, set, len) {
      const tot = len + 2 * rad, tl = Math.ceil(tot / K) * K;
      for (let i = 0; i < tl; i++) { const j = i - rad; buf[i] = j >= 0 && j < len ? get(j) : pad; }
      for (let s0 = 0; s0 < tl; s0 += K) {
        g[s0] = buf[s0]; for (let i = s0 + 1; i < s0 + K; i++) g[i] = pick(g[i - 1], buf[i]);
        hh[s0 + K - 1] = buf[s0 + K - 1]; for (let i = s0 + K - 2; i >= s0; i--) hh[i] = pick(hh[i + 1], buf[i]);
      }
      for (let j = 0; j < len; j++) set(j, pick(hh[j], g[j + K - 1]));
    }
    for (let y = 0; y < h; y++) { const o = y * w; line(j => src[o + j], (j, v) => { tmp[o + j] = v; }, w); }
    for (let x = 0; x < w; x++) line(j => tmp[j * w + x], (j, v) => { out[j * w + x] = v; }, h);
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
  const LIN = new Float64Array(2561);
  for (let i = 0; i <= 2560; i++) { const c = i / 2560; LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
  function toLab(r, g, b) {
    const lin = c => LIN[Math.max(0, Math.min(2560, Math.round(c * 10.0392)))];
    const R = lin(r), G = lin(g), B = lin(b);
    let X = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047, Y = R * 0.2126 + G * 0.7152 + B * 0.0722, Z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
    const fn = t => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    X = fn(X); Y = fn(Y); Z = fn(Z);
    return [116 * Y - 16, 500 * (X - Y), 200 * (Y - Z)];
  }
  const median = a => { if (!a.length) return 0; const s = Float64Array.from(a).sort(); return s[s.length >> 1]; };

  // ---- engraving templates: rotation-free match of the coin's relief pattern (polar unwrap + circular correlation)
  const NA = 72, NR = 20;
  const COS = new Float64Array(NA * NA), SIN = new Float64Array(NA * NA);
  for (let k = 0; k < NA; k++) for (let j = 0; j < NA; j++) { COS[k * NA + j] = Math.cos((2 * Math.PI * k * j) / NA); SIN[k * NA + j] = Math.sin((2 * Math.PI * k * j) / NA); }
  function polarDesc(field, w, h, x, y, r) {
    const p = new Float32Array(NR * NA);
    for (let i = 0; i < NR; i++) {
      const rr = r * (0.15 + (0.7 * i) / (NR - 1));
      let m = 0;
      for (let j = 0; j < NA; j++) {
        const a = (2 * Math.PI * j) / NA, cx = x + rr * Math.cos(a), cy = y + rr * Math.sin(a), o = r * 0.03;
        let v = 0;
        for (const [ox, oy] of [[0, 0], [o, 0], [-o, 0], [0, o], [0, -o], [o, o], [-o, -o], [o, -o], [-o, o]]) {
          const fx = cx + ox, fy = cy + oy;
          const x0 = Math.max(0, Math.min(w - 2, Math.floor(fx))), y0 = Math.max(0, Math.min(h - 2, Math.floor(fy))), ax = Math.max(0, Math.min(1, fx - x0)), ay = Math.max(0, Math.min(1, fy - y0));
          const i0 = y0 * w + x0;
          v += (field[i0] * (1 - ax) + field[i0 + 1] * ax) * (1 - ay) + (field[i0 + w] * (1 - ax) + field[i0 + w + 1] * ax) * ay;
        }
        p[i * NA + j] = v; m += v;
      }
      m /= NA; for (let j = 0; j < NA; j++) p[i * NA + j] -= m;
    }
    let ss = 0; for (let i = 0; i < p.length; i++) ss += p[i] * p[i];
    const sd = Math.sqrt(ss / p.length) + 1e-6; for (let i = 0; i < p.length; i++) p[i] /= sd;
    return p;
  }
  function rowsDFT(p) { // -> [re, im] per row, NA bins
    const re = new Float64Array(NR * NA), im = new Float64Array(NR * NA);
    for (let i = 0; i < NR; i++) for (let k = 0; k < NA; k++) {
      let sr = 0, si = 0; const o = i * NA, ko = k * NA;
      for (let j = 0; j < NA; j++) { const v = p[o + j]; sr += v * COS[ko + j]; si -= v * SIN[ko + j]; }
      re[o + k] = sr; im[o + k] = si;
    }
    return { re, im };
  }
  function corrMax(Q, R) {
    const cr = new Float64Array(NA), ci = new Float64Array(NA);
    for (let i = 0; i < NR; i++) for (let k = 0; k < NA; k++) {
      const o = i * NA + k; // Q * conj(R)
      cr[k] += Q.re[o] * R.re[o] + Q.im[o] * R.im[o]; ci[k] += Q.im[o] * R.re[o] - Q.re[o] * R.im[o];
    }
    let best = -1e9;
    for (let j = 0; j < NA; j++) { let v = 0; for (let k = 0; k < NA; k++) v += cr[k] * COS[k * NA + j] - ci[k] * SIN[k * NA + j]; if (v > best) best = v; }
    return best / (NA * NA * NR);
  }
  let REFS = null, EXTRA = null, EXTRA_KEY = "";
  const decode = ([d, b64]) => {
      const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
      const p = new Float32Array(NR * NA); for (let i = 0; i < p.length; i++) p[i] = ((bin.charCodeAt(i) << 24) >> 24) / 32;
      return { d, F: rowsDFT(p) };
  };
  function refs(extra) {
    if (!REFS && root.COIN_REFS) REFS = root.COIN_REFS.map(decode);
    const key = extra && extra.length ? extra.length + ":" + extra[extra.length - 1][1].slice(0, 24) : "";
    if (key !== EXTRA_KEY) { EXTRA_KEY = key; EXTRA = extra && extra.length ? extra.filter(e => MM[e[0]] && typeof e[1] === "string").map(decode) : null; }
    const all = (REFS || []).concat(EXTRA || []);
    return all.length ? all : null;
  }
  function gbtProba(E, z) {
    const raw = E.base.slice(), nc = E.nc;
    for (let k = 0; k < E.trees.length; k++) {
      const t = E.trees[k]; let i = 0;
      while (t.f[i] !== -1) i = z[t.f[i]] <= t.t[i] ? t.l[i] : t.r[i];
      raw[k % nc] += t.v[i];
    }
    const mx = Math.max(...raw), e = raw.map(x => Math.exp(x - mx)), se = e.reduce((p, q) => p + q, 0);
    return e.map(x => x / se);
  }
  function mlpForward(M, f) {
    let v = f.map((x, i) => (x - M.mu[i]) / M.sd[i]);
    for (let l = 0; l < M.W.length; l++) {
      const Wl = M.W[l], bl = M.b[l], out = new Array(bl.length);
      for (let j = 0; j < bl.length; j++) { let s = bl[j]; for (let i = 0; i < v.length; i++) s += v[i] * Wl[i * bl.length + j]; out[j] = l < M.W.length - 1 ? Math.max(0, s) : s; }
      v = out;
    }
    const mx = Math.max(...v), e = v.map(x => Math.exp(x - mx)), se = e.reduce((p, q) => p + q, 0);
    return e.map(x => x / se);
  }
  function enc(p) { let s = ""; for (let i = 0; i < p.length; i++) s += String.fromCharCode(Math.max(-127, Math.min(127, Math.round(p[i] * 32))) & 255); return typeof btoa === "function" ? btoa(s) : Buffer.from(s, "binary").toString("base64"); }

  function detectCoins(rgba, w, h, opts) {
    opts = opts || {};
    const N = w * h;
    let R = new Float32Array(N), G = new Float32Array(N), B = new Float32Array(N);
    for (let i = 0; i < N; i++) { R[i] = rgba[4 * i]; G[i] = rgba[4 * i + 1]; B[i] = rgba[4 * i + 2]; }
    R = boxBlur(R, w, h, 2); G = boxBlur(G, w, h, 2); B = boxBlur(B, w, h, 2);
    const L = new Float32Array(N), A = new Float32Array(N), Bb = new Float32Array(N), gray = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const lab = toLab(R[i], G[i], B[i]); L[i] = lab[0] * 2.55; A[i] = lab[1]; Bb[i] = lab[2];
      gray[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];
    }
    // background: global guess from the border, then a smooth local model (handles uneven light, glare, vignetting)
    const bw = Math.max(4, Math.round(Math.min(w, h) * 0.01)), bl = [], ba = [], bb = [];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (x >= bw && x < w - bw && y >= bw && y < h - bw) continue;
      if ((x + y) % 3) continue;
      const i = y * w + x; bl.push(L[i]); ba.push(A[i]); bb.push(Bb[i]);
    }
    const BG = [median(bl), median(ba), median(bb)];
    const d8 = new Uint8Array(N);
    const distTo = (gl, ga, gb) => {
      for (let i = 0; i < N; i++) {
        let dl = L[i] - gl(i); const da = A[i] - ga(i), db = Bb[i] - gb(i);
        if (dl < 0 && da * da + db * db < 36) dl *= 0.55; // smooth darkening with no colour change = shadow
        d8[i] = Math.min(255, Math.sqrt(dl * dl + 1.6 * (da * da + db * db)) * 2);
      }
    };
    distTo(() => BG[0], () => BG[1], () => BG[2]);
    let t0 = Math.max(18, otsu(d8));
    // local model on a coarse grid, using pixels that look like background
    const GX = 16, GY = Math.max(6, Math.round(16 * h / w)), cw = w / GX, ch = h / GY;
    const grid = [[], [], []], have = [];
    for (let gy = 0; gy < GY; gy++) for (let gx = 0; gx < GX; gx++) {
      const sl = [], sa = [], sb = [];
      const x0 = Math.floor(gx * cw), x1 = Math.floor((gx + 1) * cw), y0 = Math.floor(gy * ch), y1 = Math.floor((gy + 1) * ch);
      for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) {
        const i = y * w + x; if (d8[i] <= t0 * 0.8) { sl.push(L[i]); sa.push(A[i]); sb.push(Bb[i]); }
      }
      let ok = sl.length > ((x1 - x0) * (y1 - y0)) / 4 * 0.12;
      if (!ok) { // smooth cell (glare, shading) with no texture: it is background too
        const al = [], aa = [], ab = [];
        for (let y = y0; y < y1; y += 3) for (let x = x0; x < x1; x += 3) { const i = y * w + x; al.push(L[i]); aa.push(A[i]); ab.push(Bb[i]); }
        const so = Float64Array.from(al).sort(), iqr = so[(so.length * 0.85) | 0] - so[(so.length * 0.15) | 0];
        if (iqr < 14) { ok = true; sl.push(...al); sa.push(...aa); sb.push(...ab); }
      }
      have.push(ok); grid[0].push(ok ? median(sl) : 0); grid[1].push(ok ? median(sa) : 0); grid[2].push(ok ? median(sb) : 0);
    }
    if (have.some(Boolean)) {
      // fill missing cells from nearest known cells
      for (let c = 0; c < 3; c++) {
        const g = grid[c];
        for (let i = 0; i < g.length; i++) if (!have[i]) {
          const gx = i % GX, gy = (i / GX) | 0; let sw = 0, sv = 0;
          for (let j = 0; j < g.length; j++) if (have[j]) {
            const dd = (j % GX - gx) ** 2 + (((j / GX) | 0) - gy) ** 2, wt = 1 / (dd * dd);
            sw += wt; sv += wt * g[j];
          }
          g[i] = sv / sw;
        }
      }
      const samp = c => i => {
        const x = (i % w) / cw - 0.5, y = ((i / w) | 0) / ch - 0.5;
        const x0 = Math.max(0, Math.min(GX - 1, Math.floor(x))), y0 = Math.max(0, Math.min(GY - 1, Math.floor(y)));
        const x1 = Math.min(GX - 1, x0 + 1), y1 = Math.min(GY - 1, y0 + 1);
        const fx = Math.max(0, Math.min(1, x - x0)), fy = Math.max(0, Math.min(1, y - y0)), g = grid[c];
        return (g[y0 * GX + x0] * (1 - fx) + g[y0 * GX + x1] * fx) * (1 - fy) + (g[y1 * GX + x0] * (1 - fx) + g[y1 * GX + x1] * fx) * fy;
      };
      distTo(samp(0), samp(1), samp(2));
    }
    const t = Math.max(16, otsu(d8));
    let mask = new Uint8Array(N);
    for (let i = 0; i < N; i++) mask[i] = d8[i] > t ? 1 : 0;
    // edges (Sobel on gray)
    const edge = new Uint8Array(N), gm = new Float32Array(N), SX = new Float32Array(N), SY = new Float32Array(N), gh = new Uint32Array(1024);
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = gray[i - w + 1] + 2 * gray[i + 1] + gray[i + w + 1] - gray[i - w - 1] - 2 * gray[i - 1] - gray[i + w - 1];
      const gy = gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1] - gray[i - w - 1] - 2 * gray[i - w] - gray[i - w + 1];
      gm[i] = Math.abs(gx) + Math.abs(gy); SX[i] = gx; SY[i] = gy; gh[Math.min(1023, gm[i] | 0)]++;
    }
    let acc = 0, p97 = 1023;
    for (let v = 0; v < 1024; v++) { acc += gh[v]; if (acc > N * 0.97) { p97 = v; break; } }
    const et = Math.max(60, Math.min(160, p97 * 0.45));
    for (let i = 0; i < N; i++) if (gm[i] > et) edge[i] = 1;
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
    // fill only holes that look like part of a coin (not empty patches of a patterned surface, e.g. a grid mat)
    const hl = new Int32Array(N);
    let hn = 0;
    for (let i = 0; i < N; i++) {
      if (mask[i] || outside[i] || hl[i]) continue;
      hn++; const pix = []; let sd = 0, se = 0; stack.length = 0; stack.push(i); hl[i] = hn;
      while (stack.length) {
        const j = stack.pop(), x = j % w; pix.push(j); sd += d8[j]; if (gm[j] > et * 0.5) se++;
        const nb = [x > 0 ? j - 1 : -1, x < w - 1 ? j + 1 : -1, j - w, j + w];
        for (const k of nb) if (k >= 0 && k < N && !mask[k] && !outside[k] && !hl[k]) { hl[k] = hn; stack.push(k); }
      }
      const fill = pix.length < N * 0.0015 || sd / pix.length / t + 2 * se / pix.length > 0.26;
      if (fill) for (const j of pix) mask[j] = 1;
    }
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
    const rbig = rads.filter(r => r >= 0.3 * rmax).sort((p, q) => p - q);
    let Rt = rbig[Math.floor((rbig.length - 1) * 0.4)];
    const mf = filt(dt, w, h, Math.max(1, Math.round(Rt * 0.4)), true, Float32Array);
    const cand = [];
    for (let i = 0; i < N; i++) if (dt[i] > Rt * 0.5 && dt[i] >= mf[i] - 1e-3) cand.push(i);
    cand.sort((a, b) => dt[b] - dt[a]);
    const coins = [];
    for (const i of cand) {
      const x = i % w, y = (i / w) | 0, r = dt[i];
      if (r > Rt * 1.9) continue;
      let ok = true;
      for (const c of coins) if (Math.hypot(x - c.x, y - c.y) < Math.max(r, c.r) * 1.1) { ok = false; break; }
      if (ok) coins.push({ x, y, r });
    }
    // if coins merged into one blob, the per-blob size is too big: take it from the individual peaks instead
    if (coins.length >= 3) { const mr = median(coins.map(c => c.r)); if (mr < Rt * 0.8) Rt = mr; }
    // circle evidence (gradient Hough): splits touching coins that merged into one blob and finds coins the
    // colour mask missed (e.g. silver on a light surface)
    {
      const r0 = Math.max(6, Math.round(Rt * 0.65)), r1 = Math.round(Rt * 1.45);
      const acc = new Float32Array(N);
      for (let y = 2; y < h - 2; y += 1) for (let x = 2; x < w - 2; x += 1) {
        const i = y * w + x; if (gm[i] < et) continue;
        const gl = Math.hypot(SX[i], SY[i]); if (!gl) continue;
        const dx = SX[i] / gl, dy = SY[i] / gl;
        const rs = Math.max(1, Math.round(Rt / 40));
        for (let r = r0; r <= r1; r += rs) {
          const wv = rs / r;
          let cx = Math.round(x + dx * r), cy = Math.round(y + dy * r);
          if (cx >= 0 && cy >= 0 && cx < w && cy < h) acc[cy * w + cx] += wv;
          cx = Math.round(x - dx * r); cy = Math.round(y - dy * r);
          if (cx >= 0 && cy >= 0 && cx < w && cy < h) acc[cy * w + cx] += wv;
        }
      }
      const as = boxBlur(boxBlur(acc, w, h, 2), w, h, 2), am = filt(as, w, h, Math.max(2, Math.round(Rt * 0.5)), true, Float32Array);
      // support: share of the rim with a strong, radial gradient
      const support = (x, y) => {
        let best = 0, br = 0;
        for (let r = r0; r <= r1; r += Math.max(1, Math.round(Rt / 60))) {
          let hit = 0;
          for (let k = 0; k < 48; k++) {
            const a = (k / 48) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
            const px = Math.round(x + ca * r), py = Math.round(y + sa * r);
            if (px < 1 || py < 1 || px >= w - 1 || py >= h - 1) continue;
            let ok = false;
            for (let dd = -1; dd <= 1 && !ok; dd++) {
              const j = (py + Math.round(sa * dd)) * w + px + Math.round(ca * dd);
              const g = gm[j]; if (g < et * 0.6) continue;
              const gl = Math.hypot(SX[j], SY[j]); if (Math.abs((SX[j] * ca + SY[j] * sa) / gl) > 0.75) ok = true;
            }
            if (ok) hit++;
          }
          if (hit > best) { best = hit; br = r; }
        }
        return { s: best / 48, r: br };
      };
      const cands = [];
      for (let y = 0; y < h; y += 1) for (let x = 0; x < w; x += 1) { const i = y * w + x; if (as[i] > 0 && as[i] >= am[i]) cands.push(i); }
      cands.sort((a, b) => as[b] - as[a]);
      const hc = [];
      for (const i of cands.slice(0, 400)) {
        const x = i % w, y = (i / w) | 0;
        if (hc.some(c => Math.hypot(x - c.x, y - c.y) < Rt * 1.1)) continue;
        const sp = support(x, y);
        if (sp.s >= 0.42) hc.push({ x, y, r: sp.r, s: sp.s });
        if (hc.length > 300) break;
      }
      // merge: drop oversized blob-coins that Hough splits; add Hough coins nobody covers
      const keep = [];
      for (const c of coins) {
        const inside = hc.filter(q => Math.hypot(q.x - c.x, q.y - c.y) < c.r);
        if (c.r > Rt * 1.3 && inside.length >= 2) continue;
        if (c.r > Rt * 1.3 && inside.length === 1) { keep.push({ x: inside[0].x, y: inside[0].y, r: inside[0].r * 0.95, hough: true }); continue; }
        keep.push(c);
      }
      for (const q of hc) {
        if (keep.some(c => Math.hypot(q.x - c.x, q.y - c.y) < (c.r * 1.05 + q.r) * 0.72)) continue;
        // centre must look like a coin, not bare surface: inside the colour mask, or very strong rim support
        if (mask[q.y * w + q.x] ? q.s < 0.55 : q.s < 0.75) continue;
        keep.push({ x: q.x, y: q.y, r: q.r * 0.95, hough: true });
      }
      coins.length = 0; coins.push(...keep);
    }
    // sanity check: does every reported coin have a real rim? If not, the photo is too busy to trust
    let messy = false, relief = null;
    const coinFeatures = (c, rim) => {
      const { x, y } = c, r = c.r;
      const t = rim(x, y, Math.max(4, Math.round(r * 0.85)), Math.round(r * 1.15));
      const rr = t.r || r;
      const zone = (a, b) => { const l = [], A2 = [], B2 = []; let ge = 0, n = 0;
        const st = Math.max(1, Math.round(rr / 10));
        for (let yy = -rr * b; yy <= rr * b; yy += st) for (let xx = -rr * b; xx <= rr * b; xx += st) {
          const d = Math.hypot(xx, yy) / rr; if (d < a || d > b) continue;
          const px = Math.round(x + xx), py = Math.round(y + yy); if (px < 0 || py < 0 || px >= w || py >= h) continue;
          const i = py * w + px; l.push(L[i] / 2.55); A2.push(A[i]); B2.push(Bb[i]); ge += relief ? relief[i] : gm[i]; n++;
        }
        const ml = median(l), sd = l.length ? Math.sqrt(l.reduce((p, q) => p + (q - ml) * (q - ml), 0) / l.length) : 0;
        return [ml / 100, median(A2) / 50, median(B2) / 50, sd / 50, n ? ge / n / (et * 4) : 0];
      };
      const zi = zone(0, 0.45), zr = zone(0.62, 0.88), zo = zone(1.15, 1.45);
      let ct = 0, ctn = 0, de = 0;
      for (let k = 0; k < 32; k++) {
        const ca = Math.cos((k / 32) * Math.PI * 2), sa = Math.sin((k / 32) * Math.PI * 2);
        const xi = Math.round(x + ca * rr * 0.75), yi = Math.round(y + sa * rr * 0.75), xo = Math.round(x + ca * rr * 1.25), yo = Math.round(y + sa * rr * 1.25);
        if (xo < 0 || yo < 0 || xo >= w || yo >= h || xi < 0 || yi < 0 || xi >= w || yi >= h) continue;
        const i = yi * w + xi, j = yo * w + xo, dl = (L[i] - L[j]) / 2.55, da = A[i] - A[j], db = Bb[i] - Bb[j], e = Math.sqrt(dl * dl + da * da + db * db);
        ctn++; de += e; if (e > 9) ct++;
      }
      // relief pattern, rotation-free: per radial band, magnitudes of the first angular harmonics
      const P = polarDesc(relief || gm, w, h, x, y, rr), rel = [];
      for (let b = 0; b < 5; b++) for (let k = 1; k <= 8; k++) {
        let re = 0, im = 0;
        for (let i = b * 4; i < b * 4 + 4; i++) for (let j = 0; j < NA; j++) { const v = P[i * NA + j]; re += v * COS[k * NA + j]; im += v * SIN[k * NA + j]; }
        rel.push(Math.hypot(re, im) / (4 * NA));
      }
      // 12-fold outline ripple (5-sheqel)
      let a12 = 0, a9 = 0;
      { const K = 48, ext = [];
        for (let k = 0; k < K; k++) { const ca = Math.cos((k / K) * Math.PI * 2), sa = Math.sin((k / K) * Math.PI * 2); let bg2 = 0, bd = rr;
          for (let d = rr * 0.9; d < rr * 1.12; d += 0.5) { const p1 = Math.round(y + sa * (d - 1)) * w + Math.round(x + ca * (d - 1)), p2 = Math.round(y + sa * (d + 1)) * w + Math.round(x + ca * (d + 1)); if (p1 < 0 || p2 < 0 || p1 >= N || p2 >= N) continue; const g = Math.abs(L[p1] - L[p2]); if (g > bg2) { bg2 = g; bd = d; } }
          ext.push(bd); }
        const m = ext.reduce((p, q) => p + q, 0) / K;
        const amp = f => { let re = 0, im = 0; for (let k = 0; k < K; k++) { re += ext[k] * Math.cos((2 * Math.PI * f * k) / K); im += ext[k] * Math.sin((2 * Math.PI * f * k) / K); } return (2 * Math.hypot(re, im)) / K / m; };
        a12 = amp(12) * 50; a9 = (amp(9) + amp(10) + amp(14)) / 3 * 50; }
      c.r = rr;
      return [t.s, ctn ? ct / ctn : 0, ctn ? de / ctn / 50 : 0, ...zi, ...zr, ...zo, zi[2] - zr[2], zi[2] - zo[2], zi[0] - zo[0], a12, a9, Math.min(3, rr / 60), ...rel];
    };
    {
      const rim = (x, y, ra, rb) => {
        let best = 0, br = ra; const st = Math.max(1, Math.round(ra / 25));
        for (let r = ra; r <= rb; r += st) {
          let hit = 0;
          for (let k = 0; k < 48; k++) {
            const ca = Math.cos((k / 48) * Math.PI * 2), sa = Math.sin((k / 48) * Math.PI * 2);
            const px = Math.round(x + ca * r), py = Math.round(y + sa * r);
            if (px < 1 || py < 1 || px >= w - 1 || py >= h - 1) continue;
            for (let dd = -1; dd <= 1; dd++) {
              const j = (py + Math.round(sa * dd)) * w + px + Math.round(ca * dd);
              if (gm[j] < et * 0.6) continue;
              const gl = Math.hypot(SX[j], SY[j]); if (Math.abs((SX[j] * ca + SY[j] * sa) / gl) > 0.75) { hit++; break; }
            }
          }
          if (hit > best) { best = hit; br = r; }
        }
        return { s: best / 48, r: br };
      };
      const rimA = coins.map(c => rim(c.x, c.y, Math.round(c.r * 0.85), Math.round(c.r * 1.35)).s);
      const broken = coins.length === 0 || rimA.some((v, i) => v < 0.4 && coins[i].r > Rt * 1.25) || rimA.filter(v => v < 0.45).length > coins.length * 0.3;
      messy = broken;
      for (let i = coins.length - 1; i >= 0; i--) if (rimA[i] < 0.4 && coins[i].r > Rt * 1.25) coins.splice(i, 1); // a 'coin' made of several coins
      // ---- learned verifier: candidates from every source, scored by a small neural net (mlp.js) ----
      const MLP = root.COIN_MLP;
      // the trained model learned from photos with many coins; for close-ups of a few big coins the
      // colour/shape pipeline is already reliable, so keep it there
      const closeUp = !messy && coins.length > 0 && coins.length <= 12 && median(coins.map(c => c.r)) >= 55;
      const GBT = closeUp && !root.CC_FORCE_GBT ? null : root.COIN_GBT;
      if (opts.candidates || GBT || (MLP && messy)) {
        relief = new Float32Array(N);
        {
          const g0 = new Float32Array(N);
          for (let i = 0; i < N; i++) g0[i] = 0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2];
          for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
            const i = y * w + x;
            const gx = g0[i - w + 1] + 2 * g0[i + 1] + g0[i + w + 1] - g0[i - w - 1] - 2 * g0[i - 1] - g0[i + w - 1];
            const gy = g0[i + w - 1] + 2 * g0[i + w] + g0[i + w + 1] - g0[i - w - 1] - 2 * g0[i - w] - g0[i - w + 1];
            relief[i] = Math.sqrt(gx * gx + gy * gy);
          }
        }
        const band = (ra, rb) => {
          const f = Math.max(1, Math.floor(ra / 9)), W = Math.ceil(w / f), H = Math.ceil(h / f), acc = new Float32Array(W * H);
          const st = Math.max(1, Math.round(f / 2));
          for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
            const i = y * w + x; if (gm[i] < et) continue;
            const gl = Math.hypot(SX[i], SY[i]); if (!gl) continue;
            const dx = SX[i] / gl, dy = SY[i] / gl;
            for (let r = ra; r <= rb; r += st) {
              const wv = st / r;
              let cx = Math.round((x + dx * r) / f), cy = Math.round((y + dy * r) / f);
              if (cx >= 0 && cy >= 0 && cx < W && cy < H) acc[cy * W + cx] += wv;
              cx = Math.round((x - dx * r) / f); cy = Math.round((y - dy * r) / f);
              if (cx >= 0 && cy >= 0 && cx < W && cy < H) acc[cy * W + cx] += wv;
            }
          }
          const as = boxBlur(acc, W, H, 1), am = filt(as, W, H, Math.max(1, Math.round((ra * 0.45) / f)), true, Float32Array);
          const cand = [];
          for (let i = 0; i < W * H; i++) if (as[i] > 0 && as[i] >= am[i]) cand.push(i);
          cand.sort((a, b) => as[b] - as[a]);
          const out = [];
          for (const i of cand.slice(0, 250)) {
            const x = (i % W) * f + f / 2, y = ((i / W) | 0) * f + f / 2;
            if (out.some(c => Math.hypot(x - c.x, y - c.y) < Math.max(c.r, ra) * 0.5)) continue;
            const t = rim(x, y, ra, rb);
            if (t.s >= 0.35) out.push({ x, y, r: t.r, src: 1 });
          }
          return out;
        };
        let cands = coins.map(c => ({ x: c.x, y: c.y, r: c.r * 1.05, src: 0 }));
        for (let ra = Math.max(7, Math.min(w, h) / 50); ra < Math.min(w, h) / 3; ra *= 1.3) cands = cands.concat(band(Math.round(ra), Math.round(ra * 1.5)));
        // relative size: compared with the strongest-rimmed candidates
        const feats = cands.map(c => coinFeatures(c, rim));
        const strong = cands.filter((c, i) => feats[i][0] > 0.7).map(c => c.r);
        const refR = strong.length ? median(strong) : median(cands.map(c => c.r));
        feats.forEach((f, i) => { f.push(Math.log(cands[i].r / refR), cands[i].src); });
        if (opts.candidates) return { candidates: cands.map((c, i) => ({ x: c.x, y: c.y, r: c.r, f: feats[i] })) };
        if (GBT) {
          // two-stage boosted trees trained on real photos: (1) coin or not + type, (2) type again using the photo's other coins
          const P = feats.map(f => gbtProba(GBT.s1, f.map((x, i) => (x - GBT.mu[i]) / GBT.sd[i])));
          const order = P.map((p, i) => [1 - p[0], i]).sort((a, b) => b[0] - a[0]);
          const pk = [];
          for (const [pc, i] of order) {
            if (pc < GBT.thr) break;
            const c = cands[i];
            if (pk.some(j => Math.hypot(cands[j].x - c.x, cands[j].y - c.y) < Math.max(cands[j].r, c.r) * 0.75)) continue;
            pk.push(i);
          }
          const KEYS = ["0.1", "0.5", "1", "2", "5", "10"];
          const MINE = (opts.mine || []).filter(m => Array.isArray(m) && Array.isArray(m[1]) && m[1].length === 38);
          const lr = pk.map(i => Math.log(cands[i].r)), mlr = median(lr);
          const med = GBT.rel.map(k => median(pk.map(i => feats[i][k])));
          coins.length = 0;
          pk.forEach((i, n) => {
            const p1 = P[i], f = feats[i];
            const z = [...p1.slice(1), lr[n] - mlr, ...GBT.rel.map((k, q) => f[k] - med[q]), ...f.slice(0, 24)];
            const p2 = gbtProba(GBT.s2, z);
            let b1 = 1; for (let k = 2; k < 7; k++) if (p1[k] > p1[b1]) b1 = k;
            let b2 = 0; for (let k = 1; k < p2.length; k++) if (p2[k] > p2[b2]) b2 = k;
            let d = KEYS[GBT.s2.classes[b2]];
            if ((b1 === 4 || b1 === 6) && p1[b1] > 0.5) d = KEYS[b1 - 1]; // types missing from the real training photos
            // instant learning: the user's own corrected coins (nearest neighbours) can overrule the model
            let drop = false;
            if (MINE.length >= 3) {
              const sc = z.map((_, q) => (q < 6 ? 0.3 : q === 6 ? 0.08 : q < 14 ? GBT.sd[GBT.rel[q - 7]] : GBT.sd[q - 14]) || 1);
              const nn = MINE.map(m => { let s2 = 0; for (let q = 0; q < z.length; q++) { const t = (z[q] - m[1][q]) / sc[q]; s2 += t * t; } return [Math.sqrt(s2 / z.length), m[0]]; }).sort((a, b) => a[0] - b[0]).slice(0, 5);
              const close = nn.filter(o => o[0] < 0.55);
              if (close.length >= 2) {
                const vote = {}; for (const [dd, lab] of close) vote[lab] = (vote[lab] || 0) + 1 / (dd + 0.05);
                const top = Object.entries(vote).sort((a, b) => b[1] - a[1])[0];
                const tot = Object.values(vote).reduce((p, q) => p + q, 0);
                if (top[1] / tot > 0.6) { if (top[0] === "x") drop = true; else d = top[0]; }
              }
            }
            const gprob = {}; KEYS.forEach((k, q) => (gprob[k] = 0.3 * p1[q + 1])); GBT.s2.classes.forEach((ci, q) => (gprob[KEYS[ci]] += 0.7 * p2[q]));
            if (!drop) coins.push({ x: cands[i].x, y: cands[i].y, r: cands[i].r * 0.95, hough: true, gd: d, gp: 1 - p1[0], gprob, fv: z.slice(0, 38).map(v => +v.toFixed(4)) });
          });
          const lowC = coins.filter(c => c.gp < 0.75).length;
          messy = coins.length > 0 && lowC > coins.length * 0.2;
        } else {
        // score with the net, keep confident coins, no coin inside another
        const sc = cands.map((c, i) => ({ c, p: mlpForward(MLP, feats[i]) }));
        sc.forEach(o => (o.pc = 1 - o.p[0]));
        sc.sort((a, b) => b.pc - a.pc);
        const pick = [];
        for (const o of sc) {
          if (o.pc < MLP.thr) break;
          if (pick.some(q => Math.hypot(q.c.x - o.c.x, q.c.y - o.c.y) < Math.max(q.c.r, o.c.r) * 0.75)) continue;
          pick.push(o);
        }
        // dominant size family (coins in one photo differ by at most ~1.6x)
        if (pick.length >= 3) {
          const rs = pick.map(o => o.c.r).sort((p, q) => p - q);
          let bestN = 0, lo = rs[0];
          for (const r of rs) { const n = rs.filter(v => v >= r && v <= r * 1.6).length; if (n > bestN) { bestN = n; lo = r; } }
          for (let i = pick.length - 1; i >= 0; i--) if (pick[i].c.r < lo || pick[i].c.r > lo * 1.6) pick.splice(i, 1);
        }
        coins.length = 0;
        for (const o of pick) coins.push({ x: o.c.x, y: o.c.y, r: o.c.r * 0.95, hough: true, mp: o.p });
        messy = true; // still tell the user: busy photo, check the result
        }
      }
    }
    // better radius: walk rays out from the centre until leaving the coin (or entering a neighbour's half)
    for (const c of coins) {
      const ex = [];
      for (let k = 0; k < 24; k++) {
        const ang = (k / 24) * Math.PI * 2, dx = Math.cos(ang), dy = Math.sin(ang);
        let d = c.r * 0.6;
        for (; d < c.r * 2.2; d += 0.75) {
          const px = Math.round(c.x + dx * d), py = Math.round(c.y + dy * d);
          if (px < 0 || py < 0 || px >= w || py >= h || !mask[py * w + px]) break;
          let near = false;
          for (const o of coins) if (o !== c && Math.hypot(px - o.x, py - o.y) * c.r < d * o.r) { near = true; break; }
          if (near) { d = -1; break; }
        }
        if (d > 0) ex.push(d);
      }
      if (c.hough) c.rr = c.r / 0.95 * 1.05;
      else if (ex.length >= 6) { const so = ex.slice().sort((p, q) => p - q); c.rr = so[Math.floor(so.length * 0.3)]; } else c.rr = c.r * 1.05;
    }
    // refine centre + radius: strongest brightness edge along each ray, then a robust circle fit
    const gAt = (x, y) => { const px = Math.max(0, Math.min(w - 1, Math.round(x))), py = Math.max(0, Math.min(h - 1, Math.round(y))); return gray[py * w + px]; };
    const idx = (x, y) => Math.max(0, Math.min(h - 1, Math.round(y))) * w + Math.max(0, Math.min(w - 1, Math.round(x)));
    const cdiff = (x1, y1, x2, y2) => { const i = idx(x1, y1), j = idx(x2, y2), dl = L[i] - L[j], da = A[i] - A[j], db = Bb[i] - Bb[j]; return Math.sqrt(dl * dl + 2 * (da * da + db * db)); };
    const medRR = median(coins.map(c => c.rr));
    for (const c of coins) {
      const pts = [], small = c.rr < medRR * 0.8, hiR = small ? 1.75 : 1.35;
      for (let k = 0; k < 32; k++) {
        const ang = (k / 32) * Math.PI * 2, dx = Math.cos(ang), dy = Math.sin(ang);
        let best = 0, bd = -1;
        for (let d = c.rr * 0.6; d < c.rr * hiR; d += 0.7) {
          const g = cdiff(c.x + dx * (d + 1.5), c.y + dy * (d + 1.5), c.x + dx * (d - 1.5), c.y + dy * (d - 1.5));
          if (g > best) { best = g; bd = d; }
        }
        if (bd > 0 && best > 6) pts.push([c.x + dx * bd, c.y + dy * bd]);
      }
      if (pts.length < 12) continue;
      let fit = null, use = pts;
      for (let it = 0; it < 3; it++) {
        // Kasa algebraic circle fit
        let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sxz = 0, syz = 0, sz = 0; const n = use.length;
        for (const [x, y] of use) { const z = x * x + y * y; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; sxz += x * z; syz += y * z; sz += z; }
        const M = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]], v = [sxz, syz, sz];
        const det = m => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        const D0 = det(M); if (Math.abs(D0) < 1e-9) break;
        const col = (j) => M.map((row, i) => row.map((val, k) => (k === j ? v[i] : val)));
        const A = det(col(0)) / D0, B = det(col(1)) / D0, C = det(col(2)) / D0;
        const cx = A / 2, cy = B / 2, r = Math.sqrt(C + cx * cx + cy * cy);
        if (!isFinite(r)) break;
        fit = { cx, cy, r };
        const res = pts.map(p => Math.abs(Math.hypot(p[0] - cx, p[1] - cy) - r)), mr = median(res);
        use = pts.filter((p, i) => res[i] <= Math.max(1.5, mr * 2));
        if (use.length < 10) break;
      }
      if (fit && fit.r > c.rr * 0.85 && fit.r < c.rr * (small ? 1.65 : 1.2) && Math.hypot(fit.cx - c.x, fit.cy - c.y) < c.rr * (small ? 0.6 : 0.3)) {
        c.x = fit.cx; c.y = fit.cy; c.fr = fit.r;
        if (fit.r > c.rr * 1.2) c.rr = fit.r * 1.1; // coin was under-segmented (colour close to the surface)
      }
    }
    // refinement can pull two candidates onto the same coin: keep one
    for (let i = coins.length - 1; i >= 0; i--) {
      const a = coins[i];
      for (let j = 0; j < i; j++) { const b = coins[j]; if (Math.hypot(a.x - b.x, a.y - b.y) < Math.max(a.fr || a.rr, b.fr || b.rr) * 0.6) { if ((a.gp || 0) > (b.gp || 0)) coins[j] = a; coins.splice(i, 1); break; } }
    }
    // a coin is a solid disc: no "coin" can sit inside another one, and the coins of one photo are of
    // similar size (largest/smallest real ratio is 26/18 mm, plus some perspective)
    {
      const R = c => c.fr || c.rr;
      coins.sort((a, b) => R(b) - R(a));
      const keep = [];
      for (const c of coins) {
        if (keep.some(b => Math.hypot(c.x - b.x, c.y - b.y) + 0.4 * R(c) < R(b) && R(c) < 0.8 * R(b))) continue;
        keep.push(c);
      }
      if (keep.length >= 2) {
        const rs = keep.map(R);
        let best = -1, lo = rs[rs.length - 1];
        for (const r of rs) { const s2 = rs.filter(v => v >= r && v <= r * 1.7).reduce((p, v) => p + v * v, 0); if (s2 > best) { best = s2; lo = r; } }
        for (let i = keep.length - 1; i >= 0; i--) if (R(keep[i]) < lo * 0.999 || R(keep[i]) > lo * 1.7) keep.splice(i, 1);
      }
      coins.length = 0; coins.push(...keep);
    }
    // shape: 5-sheqel coins are 12-sided — look for a 12-fold ripple in the outline (rotation-free, via DFT)
    for (const c of coins) {
      const R0 = c.fr || c.rr, K = 96, prof = [];
      let pol = 0;
      for (let k = 0; k < K; k++) {
        const ang = (k / K) * Math.PI * 2, dx = Math.cos(ang), dy = Math.sin(ang), row = [];
        for (let d = R0 * 0.9; d < R0 * 1.12; d += 0.25) {
          const g = gAt(c.x + dx * (d - 1), c.y + dy * (d - 1)) - gAt(c.x + dx * (d + 1), c.y + dy * (d + 1));
          row.push([d, g]); pol += g;
        }
        prof.push(row);
      }
      const sgn = pol >= 0 ? 1 : -1, raw = prof.map(row => { let b = -1e9, bd = R0; for (const [d, g] of row) if (g * sgn > b) { b = g * sgn; bd = d; } return bd; });
      const ext = raw.map((v, k) => { const a = [raw[(k + K - 1) % K], v, raw[(k + 1) % K]].sort((p, q) => p - q); return a[1]; });
      const mean = ext.reduce((p, q) => p + q, 0) / K;
      const amp = f => { let re = 0, im = 0; for (let k = 0; k < K; k++) { re += ext[k] * Math.cos((2 * Math.PI * f * k) / K); im += ext[k] * Math.sin((2 * Math.PI * f * k) / K); } return (2 * Math.hypot(re, im)) / K / mean; };
      const a12 = amp(12), bgA = (amp(9) + amp(10) + amp(14) + amp(15)) / 4;
      c.poly = a12; c.polyBg = bgA;
      c.is12 = R0 >= 26 && a12 > 0.0038 && a12 > bgA * 2.3;
      c.not12 = R0 >= 30 && a12 < 0.0025 && a12 < bgA * 1.6;
    }
    // colour features
    for (const c of coins) {
      const inn = [], ring = [], innA = [], innL = [], ringL = [], st = Math.max(1, Math.round(c.rr / 12));
      for (let yy = -c.rr; yy <= c.rr; yy += st) for (let xx = -c.rr; xx <= c.rr; xx += st) {
        const px = Math.round(c.x + xx), py = Math.round(c.y + yy);
        if (px < 0 || py < 0 || px >= w || py >= h) continue;
        const dd = Math.hypot(xx, yy) / c.rr, i = py * w + px;
        if (dd < 0.45) { inn.push(Bb[i]); innA.push(A[i]); innL.push(L[i]); } else if (dd > 0.66 && dd < 0.86) { ring.push(Bb[i]); ringL.push(L[i]); }
      }
      c.bIn = median(inn); c.bRing = median(ring); c.aIn = median(innA); c.LIn = median(innL) / 2.55; c.LRing = median(ringL) / 2.55; c.bm = (c.bIn + c.bRing) / 2;
    }
    // gold vs silver. Phones white-balance, so silver comes out near-neutral and brass (even worn, dull or dark)
    // keeps a clear yellow hue. Correct for the surface's cast only when the surface itself looks neutral.
    const off = Math.abs(BG[1]) < 10 && Math.abs(BG[2]) < 12 ? BG[2] * 0.6 : 0;
    for (const c of coins) {
      const b = c.bIn - off, hue = Math.atan2(b, c.aIn) * 180 / Math.PI, ring = c.bRing - off;
      const twoTone = (c.bIn - c.bRing > 8 && ring < 8) || (c.rr >= 22 && c.bIn - c.bRing > 12 && c.bRing < c.bIn * 0.58);
      const gold = b > 30 || (b > 11 && hue > 62);
      c.cls = twoTone ? "B" : gold ? "G" : "S";
      c.twoTone = twoTone;
      c.gam = Math.max(0, Math.min(1, (b - 5) / 16)) * Math.max(0, Math.min(1, (hue - 45) / 25)); // how gold the coin looks, 0..1
    }
    // engraving match per coin (only where the coin is big enough to show its relief)
    const R0s = refs(opts.extraRefs);
    let gsm = null;
    if (R0s || opts.wantDesc || opts.wantB64) { // relief field from the un-blurred image
      const g0 = new Float32Array(N); gsm = new Float32Array(N);
      for (let i = 0; i < N; i++) g0[i] = 0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2];
      for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        const gx = g0[i - w + 1] + 2 * g0[i + 1] + g0[i + w + 1] - g0[i - w - 1] - 2 * g0[i - 1] - g0[i + w - 1];
        const gy = g0[i + w - 1] + 2 * g0[i + w] + g0[i + w + 1] - g0[i - w - 1] - 2 * g0[i - w] - g0[i - w + 1];
        gsm[i] = Math.sqrt(gx * gx + gy * gy);
      }
    }
    for (const c of coins) {
      const r = c.fr || c.rr / 1.1;
      if (opts.wantDesc) c.desc = polarDesc(gsm, w, h, c.x, c.y, r);
      if (opts.wantB64 && r >= 45) c.db = enc(polarDesc(gsm, w, h, c.x, c.y, r));
      if (!R0s || r < 45) continue;
      const tb = {};
      for (const s of [0.92, 1, 1.08]) {
        const Q = rowsDFT(polarDesc(gsm, w, h, c.x, c.y, r * s));
        for (const rf of R0s) { const v = corrMax(Q, rf.F); if (!(v <= tb[rf.d])) tb[rf.d] = v; }
      }
      c.tm = tb;
    }
    // size: find px-per-mm scale that best explains all radii given colour classes
    const rs = coins.map(c => c.rr);
    const lo = Math.min(...rs) / 15, hi = Math.max(...rs) / 8;
    const costs = [];
    const grads = coins.length >= 8 ? [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4] : [0];
    for (const gq of grads) for (let k = 0; k <= 240; k++) {
      const sc = lo * Math.pow(hi / lo, k / 240);
      let cost = Math.abs(gq) * 0.02 * coins.length;
      const lab = coins.map(c => {
        const sl = sc * (1 + gq * (c.y / h - 0.5));
        let best = 1e9, bd = null;
        // every coin is judged against the spec of every coin type: diameter, colour, shape, engraving.
        // Colour is a soft cost (dull brass can look grey), the 12-sided outline and the two-tone 10 are firm.
        const silver = c.is12 ? ["5"] : c.not12 ? ["1", "2"] : ["1", "2", "5"];
        const opts2 = c.cls === "B" ? ["10"] : ["0.1", "0.5", ...silver];
        const tmax = c.tm ? Math.max(...opts2.map(d => c.tm[d] || 0)) : 0;
        const g = c.gam == null ? (c.cls === "G" ? 1 : 0) : c.gam;
        for (const d of opts2) {
          const colour = d === "0.1" || d === "0.5" ? 0.3 * (1 - g) : 0.3 * g;
          const e = 3 * Math.abs(Math.log(c.rr / (sl * MM[d] / 2))) + colour + (c.tm ? 0.6 * (tmax - (c.tm[d] || 0)) : 0);
          if (e < best) { best = e; bd = d; }
        }
        cost += best; return bd;
      });
      costs.push({ cost, lab: lab.join(","), arr: lab });
    }
    costs.sort((a, b) => a.cost - b.cost);
    const best = costs[0];
    coins.forEach((c, i) => { c.d = best.arr[i]; c.cls = c.d === "10" ? "B" : c.d === "0.1" || c.d === "0.5" ? "G" : "S"; });
    for (const c of coins) if (c.gd) c.d = c.gd;
    // firm physical rules: what a coin must show to be a given type. They undo the confusions a learned
    // model makes between look-alike coins (dull brass vs silver, round vs 12-sided, plain vs two-tone).
    for (const c of coins) {
      const P = c.gprob || null;
      const allowed = d => {
        if (d === "10" && !c.twoTone) return false;                 // a 10 sheqel always shows a silver ring around gold
        if (c.twoTone && d !== "10" && (c.bIn - c.bRing) > 14) return false; // a clear two-tone coin is a 10 sheqel
        if ((d === "0.1" || d === "0.5") && c.gam != null && c.gam < 0.08 && c.bIn < 4) return false; // plainly grey: not brass
        if ((d === "1" || d === "2" || d === "5") && c.gam != null && c.gam > 0.92) return false;      // plainly yellow: not silver
        return true;
      };
      if (!allowed(c.d)) {
        const order = P ? Object.entries(P).sort((a, b) => b[1] - a[1]).map(e => e[0]) : ["0.1", "0.5", "1", "2", "5", "10"];
        const alt = order.find(allowed);
        if (alt) c.d = alt;
      }
      c.cls = c.d === "10" ? "B" : c.d === "0.1" || c.d === "0.5" ? "G" : "S";
    }
    const tol = 0.012 * coins.length + 0.01;
    // engraving evidence can settle what size alone cannot (e.g. a photo of only gold coins)
    const mg = coins.filter(c => c.tm && ALLOWED[c.cls].length > 1).map(c => { const o = ALLOWED[c.cls].filter(d => d !== c.d).map(d => c.tm[d] || 0); return (c.tm[c.d] || 0) - Math.max(...o); });
    const tmSure = mg.length > 0 && mg.reduce((p, q) => p + q, 0) / mg.length > 0.12 && Math.min(...mg) > -0.03;
    const uncertain = (costs.some(c => c.cost <= best.cost + tol && c.lab !== best.lab) && !tmSure) || (coins.every(c => c.cls === "S") && !coins.every(c => c.is12) && !tmSure) || (coins.every(c => c.cls === "G") && !tmSure);

    return { messy, coins: coins.map(c => ({ x: c.x, y: c.y, r: c.fr || c.rr / 1.1, d: c.d, cls: c.cls, bIn: c.bIn, bRing: c.bRing, aIn: c.aIn, LIn: c.LIn, LRing: c.LRing, poly: c.poly, polyBg: c.polyBg, is12: c.is12, tm: c.tm, desc: c.desc, db: c.db, fv: c.fv, gprob: c.gprob, gp: c.gp, twoTone: c.twoTone, gam: c.gam, not12: c.not12 })), uncertain };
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

  function rotate90(src, w, h) { // clockwise; output is h x w
    const out = new Uint8ClampedArray(src.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4, nx = h - 1 - y, ny = x, o = (ny * h + nx) * 4;
      out[o] = src[i]; out[o + 1] = src[i + 1]; out[o + 2] = src[i + 2]; out[o + 3] = 255;
    }
    return out;
  }
  // test-time augmentation: run the detector on several versions of the photo and vote
  function detectCoinsTTA(full, W, H, tw, th, opts) {
    const looks = [{ k: 1, rot: false }, { k: 1, rot: true }, { k: 1.2, rot: false }];
    const base = areaResize(full, W, H, tw, th);
    const runs = [];
    for (const L of looks) {
      const sw = Math.round(tw * L.k), sh = Math.round(th * L.k);
      let img = L.k === 1 ? base : areaResize(full, W, H, sw, sh), iw = sw, ih = sh;
      if (L.rot) { img = rotate90(img, iw, ih); [iw, ih] = [ih, iw]; }
      const r = detectCoins(img, iw, ih, opts);
      // back to the base frame
      r.coins.forEach(c => {
        let x = c.x, y = c.y;
        if (L.rot) { const ox = y, oy = sh - 1 - x; x = ox; y = oy; }
        c.x = x / L.k; c.y = y / L.k; c.r = c.r / L.k;
      });
      runs.push(r);
    }
    const all = [];
    runs.forEach((r, ri) => r.coins.forEach(c => all.push({ c, ri })));
    all.sort((a, b) => (b.ri === 0) - (a.ri === 0)); // base run first: its coins anchor the clusters
    const groups = [];
    for (const it of all) {
      const g = groups.find(g => !g.runs.has(it.ri) && Math.hypot(g.x - it.c.x, g.y - it.c.y) < Math.max(g.r, it.c.r) * 0.5);
      if (g) { g.items.push(it); g.runs.add(it.ri); }
      else groups.push({ x: it.c.x, y: it.c.y, r: it.c.r, items: [it], runs: new Set([it.ri]) });
    }
    const need = Math.ceil(looks.length / 2), coins = [];
    for (const g of groups) {
      if (g.items.length < need) continue;
      const vote = {};
      for (const it of g.items) vote[it.c.d] = (vote[it.c.d] || 0) + 1 + (it.ri === 0 ? 0.1 : 0);
      const d = Object.entries(vote).sort((a, b) => b[1] - a[1])[0][0];
      const b = (g.items.find(it => it.ri === 0) || g.items[0]).c;
      const n = g.items.length;
      const gprob = {};
      for (const it of g.items) if (it.c.gprob) for (const k in it.c.gprob) gprob[k] = (gprob[k] || 0) + it.c.gprob[k] / n;
      coins.push(Object.assign({}, b, { d, gprob, agree: (vote[d] | 0) / looks.length, cls: d === "10" ? "B" : d === "0.1" || d === "0.5" ? "G" : "S",
        x: g.items.reduce((p, it) => p + it.c.x, 0) / n, y: g.items.reduce((p, it) => p + it.c.y, 0) / n, r: g.items.reduce((p, it) => p + it.c.r, 0) / n }));
    }
    return { coins, messy: runs[0].messy, uncertain: runs.some(r => r.uncertain), tta: looks.length };
  }
  root.areaResize = areaResize;
  root.detectCoinsTTA = detectCoinsTTA;
  root.detectCoins = detectCoins;
  if (typeof module !== "undefined") module.exports = { detectCoins, detectCoinsTTA, areaResize };
})(typeof self !== "undefined" ? self : globalThis);
