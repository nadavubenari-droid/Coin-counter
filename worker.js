importScripts("refs.js?v=10", "detect.js?v=10");
self.onmessage = e => {
  const { id, buf, w, h, extra } = e.data;
  try {
    const r = self.detectCoins(new Uint8ClampedArray(buf), w, h, { wantB64: true, extraRefs: extra });
    r.coins.forEach(c => { delete c.tm; delete c.desc; });
    self.postMessage({ id, ok: true, res: r });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
