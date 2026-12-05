const V = "cc-v68";
const FILES = ["./", "index.html", "app.js?v=68", "detect.js?v=68", "refs.js?v=68", "mlp.js?v=68", "gbt.js?v=68", "worker.js?v=68", "manifest.webmanifest", "icon.svg", "icon-192.png", "icon-512.png", "img/note20.jpg", "img/note50.jpg", "img/note100.jpg", "img/note200.jpg"];
self.addEventListener("install", e => { e.waitUntil(caches.open(V).then(c => c.addAll(FILES.map(f => new Request(f, { cache: "reload" })))).then(() => self.skipWaiting())); });
self.addEventListener("activate", e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
// network first, bypassing the HTTP cache, so updates show up right away; cache is the offline fallback
// the app's own pages get "cross-origin isolated" headers (GitHub Pages can't set them): this lets the recognition use several processor cores
function isolate(r) {
  if (!r || r.status === 0) return r;
  const h = new Headers(r.headers);
  h.set("Cross-Origin-Embedder-Policy", "credentialless"); h.set("Cross-Origin-Opener-Policy", "same-origin");
  return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
}
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  if (new URL(e.request.url).hostname === "api.github.com") return; // backup traffic: never cached
  const same = new URL(e.request.url).origin === location.origin;
  const req = same ? new Request(e.request, { cache: "no-cache" }) : (e.request.mode === "no-cors" ? new Request(e.request, { credentials: "omit" }) : e.request);
  e.respondWith(fetch(req).then(r => {
    if (r.ok && (same || e.request.url.includes("fonts.g") || e.request.url.includes("onnxruntime-web"))) { const cp = r.clone(); caches.open(V).then(c => c.put(e.request, cp)); }
    return same ? isolate(r) : r;
  }).catch(() => caches.match(e.request).then(r => r || caches.match("index.html")).then(r => (same ? isolate(r) : r))));
});
