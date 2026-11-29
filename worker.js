importScripts("detect.js?v=6");
self.onmessage = e => {
  const { id, buf, w, h } = e.data;
  try {
    const r = self.detectCoins(new Uint8ClampedArray(buf), w, h);
    self.postMessage({ id, ok: true, res: r });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
