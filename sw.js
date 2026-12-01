const V = "cc-v60";
const FILES = ["./", "index.html", "app.js?v=60", "detect.js?v=60", "refs.js?v=60", "mlp.js?v=60", "gbt.js?v=60", "worker.js?v=60", "manifest.webmanifest", "icon.svg", "icon-192.png", "icon-512.png"];
self.addEventListener("install", e => { e.waitUntil(caches.open(V).then(c => c.addAll(FILES.map(f => new Request(f, { cache: "reload" })))).then(() => self.skipWaiting())); });
self.addEventListener("activate", e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
// network first, bypassing the HTTP cache, so updates show up right away; cache is the offline fallback
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  if (new URL(e.request.url).hostname === "api.github.com") return; // backup traffic: never cached
  const same = new URL(e.request.url).origin === location.origin;
  e.respondWith(fetch(same ? new Request(e.request, { cache: "no-cache" }) : e.request).then(r => {
    if (r.ok && (same || e.request.url.includes("fonts.g") || e.request.url.includes("onnxruntime-web"))) { const cp = r.clone(); caches.open(V).then(c => c.put(e.request, cp)); }
    return r;
  }).catch(() => caches.match(e.request).then(r => r || caches.match("index.html"))));
});
