"use strict";
{
const D = [
  { k: "0.1", a: 10, n: "10 אגורות", t: "10אג", c: "c01", cls: "G" },
  { k: "0.5", a: 50, n: "½ שקל", t: "½", c: "c05", cls: "G" },
  { k: "1", a: 100, n: "1 שקל", t: "1", c: "c1", cls: "S" },
  { k: "2", a: 200, n: "2 שקלים", t: "2", c: "c2", cls: "S" },
  { k: "5", a: 500, n: "5 שקלים", t: "5", c: "c5", cls: "S" },
  { k: "10", a: 1000, n: "10 שקלים", t: "10", c: "c10", cls: "B" }];
const by = Object.fromEntries(D.map(d => [d.k, d]));
// banknotes are typed in by hand (no photo): count per note, kept with the current count
const NOTES = [{ k: "20", a: 2000, n: "20 שקלים" }, { k: "50", a: 5000, n: "50 שקלים" }, { k: "100", a: 10000, n: "100 שקלים" }, { k: "200", a: 20000, n: "200 שקלים" }];
let notes = {}; try { notes = JSON.parse(localStorage.getItem("cc-notes") || "{}"); } catch {}
const saveNotes = () => { try { localStorage.setItem("cc-notes", JSON.stringify(notes)); } catch {} };
const notesSum = () => NOTES.reduce((s, b) => s + (notes[b.k] || 0) * b.a, 0);
const notesCount = () => NOTES.reduce((s, b) => s + (notes[b.k] || 0), 0);
const noteImgs = Object.fromEntries(NOTES.map(b => { const im = new Image(); im.src = `img/note${b.k}.jpg`; return [b.k, im]; }));
const $ = id => document.getElementById(id);
const money = a => (a / 100).toFixed(2) + " ₪";
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sumA = coins => coins.reduce((s, c) => s + by[c.d].a, 0);
const counts = coins => { const n = {}; D.forEach(d => (n[d.k] = 0)); coins.forEach(c => n[c.d]++); return n; };

/* ---------- storage (IndexedDB, falls back to memory) ---------- */
let db = null;
function openDB() {
  return new Promise(res => {
    try {
      const r = indexedDB.open("coin-counter", 2);
      r.onupgradeneeded = () => {
        if (!r.result.objectStoreNames.contains("photos")) r.result.createObjectStore("photos", { keyPath: "id" });
        if (!r.result.objectStoreNames.contains("kv")) r.result.createObjectStore("kv");
      };
      r.onsuccess = () => res(r.result);
      r.onerror = () => res(null);
    } catch { res(null); }
  });
}
const tx = (mode, fn) => new Promise(res => {
  if (!db) return res(null);
  const t = db.transaction("photos", mode), st = t.objectStore("photos"), out = fn(st);
  t.oncomplete = () => res(out && out.result); t.onerror = () => res(null);
});
const dbAll = () => tx("readonly", s => s.getAll());
const dbPut = p => tx("readwrite", s => s.put(p));
const dbDel = id => tx("readwrite", s => s.delete(id));
const dbClear = () => tx("readwrite", s => s.clear());
let lastChoice = {};
try { lastChoice = JSON.parse(localStorage.getItem("cc-last") || "{}"); } catch {}
const saveLast = () => { try { localStorage.setItem("cc-last", JSON.stringify(lastChoice)); } catch {} persistLearning(); };

let photos = [];
const urls = new Map();
const urlOf = p => { if (!urls.has(p.id)) urls.set(p.id, URL.createObjectURL(p.blob)); return urls.get(p.id); };

/* ---------- views ---------- */
function show(v, push) {
  for (const s of ["home", "review", "report"]) $(s).classList.toggle("hide", s !== v);
  $("fHome").classList.toggle("hide", v !== "home");
  $("fReview").classList.toggle("hide", v !== "review");
  $("fReport").classList.toggle("hide", v !== "report");
  if (push && v !== "home") history.pushState({ v }, "");
  scrollTo(0, 0);
}
addEventListener("popstate", () => { stopCamera(); cur = null; show("home"); renderHome(); });
function toast(t) {
  const el = document.createElement("div"); el.className = "toast"; el.textContent = t;
  document.body.append(el); setTimeout(() => el.remove(), 2400);
}

// a photo being analysed shows right away as a skeleton card (its own picture, shimmering), replaced by the result
let pendingCards = [];
const skels = () => pendingCards.map(q => `<div class="card skel" aria-busy="true"><div class="sk-img">${q.url ? `<img src="${q.url}" alt="">` : ""}<i class="sk-scan"></i></div><div><div class="sk-line w40"></div><div class="sk-line w70"></div><div class="sk-line w55"></div><div class="sk-txt">${esc(q.txt || "מזהה מטבעות…")}</div></div><div></div></div>`).join("");
// a photo with coins the system is not sure about stays locked: no amount until you checked those coins
const needsCheck = p => p.coins.some(c => c.u || c.n);
function renderHome() {
  const all = photos.flatMap(p => p.coins), wait = photos.filter(needsCheck).length;
  const nn = notesCount();
  $("hAmt").textContent = wait ? "❗" : money(sumA(all) + notesSum());
  $("hSub").textContent = wait ? `${wait === 1 ? "תמונה אחת ממתינה" : wait + " תמונות ממתינות"} לבדיקה – הסכום יופיע אחריה`
    : !photos.length && !nn ? "עוד לא צולמו מטבעות" : [photos.length ? `${all.length} מטבעות ב־${photos.length} תמונות` : "", nn ? `${nn} שטרות` : ""].filter(Boolean).join(" · ");
  $("mkReport").disabled = !all.length && !nn;
  $("newCount").disabled = !photos.length && !nn;
  renderNotes();
  $("list").innerHTML = photos.length ? photos.map((p, i) => {
    const n = counts(p.coins);
    const lines = D.filter(d => n[d.k]).map(d => `${n[d.k]} × ${d.n}`).join(" · ") || "אין מטבעות";
    if (needsCheck(p)) return `<div class="card locked"><img src="${urlOf(p)}" alt=""><div><b>❗ ממתין לבדיקה</b><div class="ln">תמונה ${i + 1} · ${p.coins.length} עיגולים</div><span class="chk">⚠ ${checkMsg(p.coins)}</span></div>
    <div class="acts"><button type="button" class="pri" data-ed="${p.id}">בדוק</button><button type="button" data-del="${p.id}">מחק</button></div></div>`;
    return `<div class="card"><img src="${urlOf(p)}" alt=""><div><b>${money(sumA(p.coins))}</b><div class="ln">תמונה ${i + 1} · ${p.coins.length} מטבעות<br>${esc(lines)}</div>${p.check ? `<span class="chk">⚠ ${checkMsg(p.coins) || "בדקו את סוג המטבעות"}</span>` : ""}</div>
    <div class="acts"><button type="button" data-ed="${p.id}">ערוך</button><button type="button" data-del="${p.id}">מחק</button></div></div>`;
  }).join("") + skels()
    : (pendingCards.length ? skels() : `<div class="empty">התמונות שתצלמו יופיעו כאן, והסכום יתעדכן אחרי כל תמונה.</div>`);
  if (pendingCards.length) $("hSub").textContent += ` · מזהה ${pendingCards.length}…`;
}
function addPending(blob, txt) { const q = { id: Math.random().toString(36).slice(2), url: blob ? URL.createObjectURL(blob) : "", txt }; pendingCards.push(q); renderHome(); return q; }
function donePending(q) { pendingCards = pendingCards.filter(x => x !== q); if (q.url) setTimeout(() => URL.revokeObjectURL(q.url), 5000); renderHome(); }
let homeJobs = Promise.resolve();
function analyseInBackground(blob, forced, txt) {
  const q = addPending(blob, txt);
  homeJobs = homeJobs.then(async () => {
    try { const o = await analyzeFile(blob, forced, t => { q.txt = t; renderHome(); }); const coins = await savePhoto(o); donePending(q); toast(coins.some(c => c.u || c.n) ? `נוסף: ${checkMsg(coins)} לפני שיוצג הסכום` : `נוסף: ${coins.length} מטבעות, ${money(sumA(coins))}`); }
    catch { donePending(q); toast("לא הצלחתי לזהות את התמונה"); }
  });
}
$("list").addEventListener("click", async e => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.del) {
    if (!confirm("למחוק את התמונה מהספירה?")) return;
    photos = photos.filter(p => p.id !== b.dataset.del); await dbDel(b.dataset.del); renderHome();
  }
  if (b.dataset.ed) {
    const p = photos.find(p => p.id === b.dataset.ed);
    cur = { id: p.id, blob: p.blob, url: urlOf(p), w: p.w, h: p.h, coins: p.coins.map(c => ({ ...c })), isNew: false, uncertain: false };
    const ds = new Set(cur.coins.map(c => c.d)); cur.mode = ds.size === 1 ? [...ds][0] : "auto";
    if (cur.coins.some(c => c.u || c.n)) cur.uNote = true;
    hist = []; openReview(); renderReview();
  }
});
$("newCount").onclick = async () => {
  if (!confirm("להתחיל ספירה חדשה? כל התמונות והשטרות הנוכחיים יימחקו.")) return;
  photos = []; notes = {}; saveNotes(); await dbClear(); renderHome();
};
function renderNotes() {
  const el = $("notes"); if (!el || (document.activeElement && document.activeElement.matches("#notes input"))) return; // don't redraw while typing
  el.innerHTML = NOTES.map(b => `<div class="nrow"><img class="bn" src="img/note${b.k}.jpg" alt="₪${b.k}"><div class="nm">${b.n}</div>
    <div class="stp"><button type="button" data-nb="${b.k}" data-d="-1" aria-label="פחות">−</button><input type="number" inputmode="numeric" min="0" data-nk="${b.k}" value="${notes[b.k] || 0}"><button type="button" data-nb="${b.k}" data-d="1" aria-label="עוד">+</button></div>
    <div class="nv">${money((notes[b.k] || 0) * b.a)}</div></div>`).join("");
}
// + / − react on touch-down (no wait for a click), and redraw only that row's number and sum
$("notes").addEventListener("pointerdown", e => {
  const b = e.target.closest("button[data-nb]"); if (!b) return;
  e.preventDefault();
  const k = b.dataset.nb, nb = NOTES.find(x => x.k === k);
  notes[k] = Math.max(0, (notes[k] || 0) + +b.dataset.d); saveNotes();
  const row = b.closest(".nrow"); row.querySelector("input").value = notes[k]; row.querySelector(".nv").textContent = money(notes[k] * nb.a);
  b.classList.add("hit"); setTimeout(() => b.classList.remove("hit"), 120);
  if (navigator.vibrate) navigator.vibrate(8);
  renderHome();
});
$("notes").addEventListener("input", e => {
  const i = e.target.closest("input[data-nk]"); if (!i) return;
  notes[i.dataset.nk] = Math.max(0, Math.floor(+i.value || 0)); saveNotes();
  const row = i.closest(".nrow"), b = NOTES.find(x => x.k === i.dataset.nk); row.querySelector(".nv").textContent = money(notes[b.k] * b.a);
  const keep = document.activeElement; renderHome(); if (keep) keep.focus();
});
$("notes").addEventListener("focusout", () => setTimeout(renderNotes, 0));

/* ---------- capture & detection ---------- */
let worker = null, reqId = 0;
const pending = new Map();
function getWorker() {
  if (worker) return worker;
  let one = false; try { one = localStorage.getItem("cc-onecore") === "1"; } catch {}
  worker = new Worker("worker.js?v=68" + (one ? "&t=1" : ""));
  worker.onmessage = e => { const p = pending.get(e.data.id); if (p && e.data.progress) { if (p.prog) p.prog(e.data.progress); return; } if (p) { pending.delete(e.data.id); e.data.ok ? p.res(e.data.res) : p.rej(new Error(e.data.error)); } };
  worker.onerror = e => { for (const p of pending.values()) p.rej(e); pending.clear(); worker = null; };
  return worker;
}
// instant learning: coins the user reviewed (type confirmed/corrected, or deleted as "not a coin")
let myCoins = [];
try { myCoins = JSON.parse(localStorage.getItem("cc-mine") || "[]"); } catch {}
function showLearned() { const el = document.getElementById("learned"); if (el) el.textContent = myCoins.length ? `למידה מיידית: ${myCoins.length} מטבעות שבדקתם משפרים את הזיהוי בטלפון הזה` : "למידה מיידית: כל תמונה שתתקנו תשפר מיד את הזיהוי"; }
function learnCoins(list) {
  if (!list.length) return;
  myCoins = myCoins.concat(list).slice(-500);
  try { localStorage.setItem("cc-mine", JSON.stringify(myCoins)); } catch { myCoins = myCoins.slice(-200); try { localStorage.setItem("cc-mine", JSON.stringify(myCoins)); } catch {} }
  showLearned(); persistLearning();
}
// coins the user labelled (or confirmed by picking a type) teach the engraving matcher
let myRefs = [];
try { myRefs = JSON.parse(localStorage.getItem("cc-refs") || "[]"); } catch {}
function learn(list) {
  if (!list.length) return;
  myRefs = myRefs.concat(list).slice(-80);
  try { localStorage.setItem("cc-refs", JSON.stringify(myRefs)); } catch { myRefs = myRefs.slice(-30); try { localStorage.setItem("cc-refs", JSON.stringify(myRefs)); } catch {} }
  persistLearning();
}
/* ---------- keeping the learning safe: IndexedDB copy + automatic backup to a private GitHub gist ---------- */
const GIST_FILE = "coin-counter-learning.json";
const kvGet = k => new Promise(res => { if (!db) return res(null); try { const q = db.transaction("kv").objectStore("kv").get(k); q.onsuccess = () => res(q.result || null); q.onerror = () => res(null); } catch { res(null); } });
const kvPut = (k, v) => new Promise(res => { if (!db) return res(); try { const t = db.transaction("kv", "readwrite"); t.objectStore("kv").put(v, k); t.oncomplete = t.onerror = () => res(); } catch { res(); } });
const learningData = () => ({ v: 1, t: Date.now(), coins: myCoins, refs: myRefs, last: lastChoice });
function mergeLearning(d) {
  if (!d || typeof d !== "object") return false;
  const before = myCoins.length + myRefs.length;
  const keyC = m => m[0] + ":" + (m[1] || []).slice(0, 12).join(",");
  const seen = new Set(myCoins.map(keyC));
  for (const m of (Array.isArray(d.coins) ? d.coins : [])) if (Array.isArray(m) && Array.isArray(m[1]) && !seen.has(keyC(m))) { myCoins.push(m); seen.add(keyC(m)); }
  const seenR = new Set(myRefs.map(m => m[1]));
  for (const m of (Array.isArray(d.refs) ? d.refs : [])) if (Array.isArray(m) && typeof m[1] === "string" && !seenR.has(m[1])) { myRefs.push(m); seenR.add(m[1]); }
  if (d.last && typeof d.last === "object") for (const k of Object.keys(d.last)) if (!lastChoice[k]) lastChoice[k] = d.last[k];
  myCoins = myCoins.slice(-500); myRefs = myRefs.slice(-80);
  try { localStorage.setItem("cc-mine", JSON.stringify(myCoins)); localStorage.setItem("cc-refs", JSON.stringify(myRefs)); localStorage.setItem("cc-last", JSON.stringify(lastChoice)); } catch {}
  return myCoins.length + myRefs.length !== before;
}
let syncTimer = null, syncState = "";
function persistLearning() {
  kvPut("learning", learningData());
  clearTimeout(syncTimer); syncTimer = setTimeout(pushGist, 3000);
}
const ghToken = () => { try { return localStorage.getItem("cc-gh-token") || ""; } catch { return ""; } };
const ghHeaders = () => ({ Authorization: "Bearer " + ghToken(), Accept: "application/vnd.github+json", "Content-Type": "application/json" });
function showSync(t) { syncState = t; const el = document.getElementById("syncState"); if (el) el.textContent = t; }
async function findGist() {
  let id = ""; try { id = localStorage.getItem("cc-gist") || ""; } catch {}
  if (id) return id;
  const r = await fetch("https://api.github.com/gists?per_page=100", { headers: ghHeaders() });
  if (!r.ok) throw new Error(r.status);
  const g = (await r.json()).find(x => x.files && x.files[GIST_FILE]);
  if (g) { try { localStorage.setItem("cc-gist", g.id); } catch {} return g.id; }
  return "";
}
async function pullGist() {
  if (!ghToken()) return;
  try {
    const id = await findGist(); if (!id) return;
    const r = await fetch("https://api.github.com/gists/" + id, { headers: ghHeaders(), cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    const f = (await r.json()).files[GIST_FILE];
    let txt = f && f.content;
    if (f && f.truncated && f.raw_url) txt = await (await fetch(f.raw_url)).text();
    if (txt && mergeLearning(JSON.parse(txt))) { showLearned(); kvPut("learning", learningData()); }
    showSync("גיבוי לגיטהאב: מחובר ✓");
  } catch (e) { showSync("גיבוי לגיטהאב: שגיאה בחיבור (" + (e.message || e) + ")"); }
}
async function pushGist() {
  if (!ghToken()) return;
  try {
    const body = { files: { [GIST_FILE]: { content: JSON.stringify(learningData()) } } };
    let id = await findGist(), r;
    if (id) r = await fetch("https://api.github.com/gists/" + id, { method: "PATCH", headers: ghHeaders(), body: JSON.stringify(body) });
    else { r = await fetch("https://api.github.com/gists", { method: "POST", headers: ghHeaders(), body: JSON.stringify({ ...body, public: false, description: "Coin-counter: instant learning backup" }) }); }
    if (!r.ok) throw new Error(r.status);
    const j = await r.json(); try { localStorage.setItem("cc-gist", j.id); } catch {}
    showSync("גיבוי לגיטהאב: נשמר " + new Date().toLocaleTimeString("he-IL", { hour: "2-digit", minute: "2-digit" }) + " ✓");
  } catch (e) { showSync("גיבוי לגיטהאב: לא נשמר (" + (e.message || e) + "), ינסה שוב בשמירה הבאה"); }
}
async function restoreLearning() {
  try { if (navigator.storage && navigator.storage.persist) await navigator.storage.persist(); } catch {}
  const d = await kvGet("learning");          // survives even if localStorage was wiped
  if (d && mergeLearning(d)) showLearned();
  // shared learning kept in the site itself (updated with each training round): every phone starts from it
  try { const r = await fetch("model/learning.json", { cache: "no-cache" }); if (r.ok && mergeLearning(await r.json())) { showLearned(); persistLearning(); } } catch {}
  await pullGist();                           // survives clearing the browser / a new phone
  if (ghToken()) pushGist();
}

const runDetect = (data, w, h, tw, th, prog) => new Promise((res, rej) => {
  const id = ++reqId; pending.set(id, { res, rej, prog });
  getWorker().postMessage({ id, buf: data.buffer, w, h, tw: tw || w, th: th || h, extra: myRefs, mine: myCoins }, [data.buffer]);
});
async function loadBitmap(file) {
  try { return await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none" }); }
  catch {
    const img = new Image(); img.src = URL.createObjectURL(file);
    await img.decode(); return img;
  }
}
// area-style downscaling (halve step by step): the detector's model was trained on properly averaged pixels
function drawScaled(bm, max) {
  const W = bm.width, H = bm.height, k = Math.min(1, max / Math.max(W, H));
  const tw = Math.round(W * k), th = Math.round(H * k);
  let src = bm, sw = W, sh = H;
  while (sw / 2 >= tw * 1.0001 && sh / 2 >= th) {
    const c = document.createElement("canvas"); c.width = Math.round(sw / 2); c.height = Math.round(sh / 2);
    const x = c.getContext("2d"); x.imageSmoothingQuality = "high"; x.drawImage(src, 0, 0, c.width, c.height);
    src = c; sw = c.width; sh = c.height;
  }
  const cv = document.createElement("canvas"); cv.width = tw; cv.height = th;
  const x = cv.getContext("2d"); x.imageSmoothingQuality = "high"; x.drawImage(src, 0, 0, tw, th); return cv;
}

// which recognition engines this phone has loaded, with the training each came from (model/models.json)
async function showEngines(r) {
  let m = {}; try { const q = await fetch("model/models.json", { cache: "no-cache" }); if (q.ok) m = await q.json(); } catch {}
  const rows = [];
  if (r && r.model) rows.push(m.yolo || "מאתר מטבעות (YOLO)"); else rows.push("מודל מובנה (עצים מאומנים על התמונות שלך)"); // the built-in one only runs when the coin finder is missing
  if (r && r.all) rows.push(m.all || "מודל מאוחד: סוג המטבע + \"זה לא מטבע\"");
  if (r && r.cls) rows.push(m.cls || "זיהוי חריטות");
  if (r && r.real) rows.push(m.real || "שומר סף");
  const el = $("engine"); el.textContent = "";
  const h = document.createElement("b"); h.textContent = `מנועי זיהוי פעילים (${rows.length}):`; el.append(h);
  const ul = document.createElement("ul"); ul.className = "eng"; rows.forEach(t => { const li = document.createElement("li"); li.textContent = "✓ " + t; ul.append(li); }); el.append(ul);
  if (r && r.threads) { const s = document.createElement("div"); s.textContent = r.threads > 1 ? `רץ על ${r.threads} ליבות במקביל` : "רץ על ליבה אחת"; el.append(s); }
}
// sharp close-ups of each coin (cut by the worker from the full-resolution photo), kept as small JPEGs
async function cropBlobs(bufs, S, coins) {
  const out = {}, cv = document.createElement("canvas"); cv.width = cv.height = S; const x = cv.getContext("2d");
  for (let i = 0; i < bufs.length && i < coins.length; i++) {
    const rgb = new Uint8Array(bufs[i]), im = x.createImageData(S, S);
    for (let p = 0, q = 0; p < S * S; p++, q += 3) { im.data[p * 4] = rgb[q]; im.data[p * 4 + 1] = rgb[q + 1]; im.data[p * 4 + 2] = rgb[q + 2]; im.data[p * 4 + 3] = 255; }
    x.putImageData(im, 0, 0);
    out[coins[i].cid] = await new Promise(res => cv.toBlob(res, "image/jpeg", 0.93));
  }
  return out;
}

let cur = null, hist = [], popAt = null, queue = [], qTotal = 0;

// detect coins in an image file; returns a review object (cur-shaped)
async function analyzeFile(f, forced, prog) {
  const bm = await loadBitmap(f);
  const store = drawScaled(bm, 1400);
  const blob = await new Promise(r => store.toBlob(r, "image/jpeg", 0.85));
  const o = { id: null, blob, url: URL.createObjectURL(blob), w: store.width, h: store.height, coins: [], isNew: true, uncertain: false, mode: "auto", note: "" };
  try {
    // full-resolution pixels go to the worker, which shrinks them by exact area averaging (same as training)
    let src = bm, sw = bm.width, sh = bm.height;
    while (sw * sh > 16e6) { const c = document.createElement("canvas"); c.width = Math.round(sw / 2); c.height = Math.round(sh / 2); c.getContext("2d").drawImage(src, 0, 0, c.width, c.height); src = c; sw = c.width; sh = c.height; }
    const full = document.createElement("canvas"); full.width = sw; full.height = sh;
    const fx = full.getContext("2d"); fx.drawImage(src, 0, 0);
    const im = fx.getImageData(0, 0, sw, sh);
    const k = Math.min(1, 800 / Math.max(sw, sh)), cvw = Math.round(sw * k), cvh = Math.round(sh * k);
    const r = await runDetect(im.data, sw, sh, cvw, cvh, prog);
    const cv = { width: cvw, height: cvh };
    o.coins = r.coins.map(c => ({ x: c.x / cv.width, y: c.y / cv.height, r: c.r / cv.width, d: c.d, a: c.d, cls: c.cls, db: c.db || null, fv: c.fv || null, cid: Math.random().toString(36).slice(2, 10), u: !!c.unsure, n: !!c.maybeNot }));
    o.crops = await cropBlobs(r.crops || [], r.crop || 128, o.coins);
    o.uncertain = r.uncertain;
    const cl = new Set(o.coins.map(c => c.cls));
    if (r.messy) { o.note = "התמונה עמוסה מדי לזיהוי אמין: רקע מעוצב (כמו שטרות) או מטבעות בערימה. פזרו את המטבעות בשכבה אחת על משטח חלק וצלמו שוב, או תקנו בהקשה."; o.check = true; }
    else if (r.failed) o.note = "קשה להבדיל בין המטבעות לרקע. נסו לצלם על משטח בצבע שונה מהמטבעות.";
    else if (!o.coins.length) o.note = "לא זוהו מטבעות. הקישו על המטבעות בתמונה כדי להוסיף אותם, או צלמו שוב קרוב יותר.";
    else if (cl.size === 1 && o.uncertain && Math.max(...o.coins.map(c => c.r)) / Math.min(...o.coins.map(c => c.r)) < 1.08) { // same colour AND same size: only then is the type really unknown
      const only = [...cl][0], memo = lastChoice[only];
      if (only !== "B" && memo && by[memo] && by[memo].cls === only) {
        o.coins.forEach(c => (c.d = memo)); o.mode = memo;
        o.note = `סימנתי את כולם כ־${by[memo].n}, כמו בפעם הקודמת. אם זה לא נכון, בחרו את הסוג הנכון למעלה.`;
      } else if (only !== "B") { o.mode = null; o.note = only === "G" ? "כל המטבעות זהובים. בחרו למעלה אם הם 10 אגורות או ½ שקל." : "כל המטבעות כסופים. בחרו למעלה אם הם 1, 2 או 5 שקלים."; }
    } else if (o.uncertain) o.note = "בדקו שסוגי המטבעות נכונים, ותקנו בהקשה אם צריך.";
    const nU = o.coins.filter(c => c.u || c.n).length;
    if (nU && !r.messy && !r.failed && o.mode !== null && (!o.note || o.uncertain && o.note.startsWith("בדקו"))) { o.note = checkMsg(o.coins); o.uNote = true; o.check = true; }
    o.check = o.check || o.mode === null;
    if (forced && by[forced] && o.coins.length) { o.coins.forEach(c => { c.d = forced; c.u = false; c.n = false; }); o.mode = forced; o.note = ""; o.uNote = false; o.check = false; o.taught = true; }
  } catch { o.note = "הזיהוי נכשל. אפשר לסמן את המטבעות בהקשה."; }
  return o;
}
async function nextInQueue(first) {
  const f = queue.shift();
  const pos = qTotal - queue.length;
  if (first) { cur = { id: null, url: "", coins: [], isNew: true, mode: null, note: "" }; hist = []; openReview(); }
  $("rTitle").textContent = qTotal > 1 ? `תמונה ${pos} מתוך ${qTotal}` : "בדיקת התמונה";
  $("rAll").classList.toggle("hide", queue.length === 0);
  $("busy").classList.remove("hide"); $("busyTxt").textContent = "מזהה מטבעות…";
  let o;
  try { o = await analyzeFile(f); } catch { $("busy").classList.add("hide"); toast("לא הצלחתי לפתוח את התמונה"); return queue.length ? nextInQueue(false) : finishQueue(); }
  cur = o; hist = []; $("rUndo").disabled = true; $("rImg").src = cur.url; hidePop();
  $("busy").classList.add("hide"); renderReview();
}
function finishQueue() { queue = []; qTotal = 0; cur = null; history.back(); }
$("galPick").addEventListener("change", async e => {
  const files = [...(e.target.files || [])]; e.target.value = "";
  files.forEach((f, i) => analyseInBackground(f, null, files.length > 1 ? `מזהה מטבעות… (${i + 1} מתוך ${files.length})` : ""));
});
// fallback when the in-page camera is unavailable: phone camera app, photo saved straight to the count
$("natCam").addEventListener("change", async e => {
  const f = e.target.files && e.target.files[0]; e.target.value = ""; if (!f) return;
  analyseInBackground(f, camType);
});

/* ---------- burst camera ---------- */
let stream = null, camType = null, camJobs = Promise.resolve(), camPending = 0, camShots = [];
$("cChips").innerHTML = `<button type="button" data-k="" class="on">סוג: אוטומטי</button>` + D.map(d => `<button type="button" data-k="${d.k}">${d.n}</button>`).join("");
$("cChips").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  camType = b.dataset.k || null;
  for (const x of $("cChips").children) x.classList.toggle("on", x === b);
});
function camStats() {
  const all = photos.flatMap(p => p.coins);
  $("cAmt").textContent = money(sumA(all));
  $("cSub").textContent = `${photos.length} תמונות · ${all.length} מטבעות`;
  $("cQ").textContent = camPending ? `מזהה ${camPending}…` : "";
  const last = camShots[camShots.length - 1], p = last && photos.find(p => p.id === last);
  $("cLast").classList.toggle("has", !!p);
  if (p) { $("cLastImg").src = urlOf(p); $("cLastN").textContent = `${p.coins.length} · ${money(sumA(p.coins))}`; }
}
// full-resolution stills: the browser's photo API (whole sensor, 12–50 MP) instead of a frame of the preview video
let imgCap = null, photoSize = null;
const CAM_HINT = "צלמו, והתמונה תופיע במסך הבית בזמן שהיא מנותחת. בחרו סוג למעלה אם כל המטבעות בצילום מאותו סוג.";
async function openCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 4096 }, height: { ideal: 3072 } }, audio: false });
  } catch { stream = null; $("natCam").click(); return; }
  $("vid").srcObject = stream; camShots = [];
  imgCap = null; photoSize = null;
  const track = stream.getVideoTracks()[0];
  try {
    const caps = track.getCapabilities ? track.getCapabilities() : {};
    if (caps.focusMode && caps.focusMode.includes("continuous")) await track.applyConstraints({ advanced: [{ focusMode: "continuous" }] });
  } catch {}
  if ("ImageCapture" in window) {
    try {
      imgCap = new ImageCapture(track);
      const pc = await imgCap.getPhotoCapabilities();
      if (pc && pc.imageWidth && pc.imageWidth.max) photoSize = { imageWidth: pc.imageWidth.max, imageHeight: pc.imageHeight.max };
    } catch { imgCap = null; }
  }
  $("cHint").textContent = CAM_HINT;
  $("cam").classList.remove("hide"); history.pushState({ v: "cam" }, ""); camStats();
}
async function stillPhoto() {
  if (imgCap) {
    try {
      const shot = imgCap.takePhoto(photoSize || {});
      const blob = await Promise.race([shot, new Promise((_, no) => setTimeout(() => no(new Error("slow")), 6000))]);
      if (blob && blob.size > 20000) return blob;
    } catch {}
  }
  const v = $("vid"); if (!v.videoWidth) return null;   // fallback: the sharpest the preview offers
  const cv = document.createElement("canvas"); cv.width = v.videoWidth; cv.height = v.videoHeight;
  cv.getContext("2d").drawImage(v, 0, 0);
  return await new Promise(r => cv.toBlob(r, "image/jpeg", 0.95));
}
function stopCamera() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  $("cam").classList.add("hide");
}
$("openCam").onclick = openCamera;
$("shutter").onclick = async () => {
  const sh = $("shutter"); if (sh.disabled) return;
  sh.disabled = true; $("cHint").textContent = "מצלם באיכות מלאה… החזיקו יציב";
  $("flash").classList.add("on"); setTimeout(() => $("flash").classList.remove("on"), 60);
  if (navigator.vibrate) navigator.vibrate(30);
  const forced = camType;
  const blob = await stillPhoto();
  sh.disabled = false;
  if (!blob) return;
  history.back();                       // straight back to the home screen (stops the camera)
  analyseInBackground(blob, forced);    // the photo appears there as a skeleton until its result is ready
};
$("cLast").onclick = async () => {
  const id = camShots[camShots.length - 1]; if (!id) return;
  if (!confirm("למחוק את הצילום האחרון מהספירה?")) return;
  camShots.pop(); photos = photos.filter(p => p.id !== id); await dbDel(id); camStats(); renderHome();
};
$("camDone").onclick = () => history.back();

document.addEventListener("visibilitychange", () => { if (document.hidden && stream) { /* keep it simple: close camera when app goes to background */ stopCamera(); history.back(); } });

async function savePhoto(o) {
  const coins = o.coins.map(c => ({ x: c.x, y: c.y, r: c.r, d: c.d, a: c.a || null, cls: c.cls || by[c.d].cls, db: c.db || null, fv: c.fv || null, cid: c.cid || null, u: !!c.u, n: !!c.n }));
  const crops = {}; for (const c of coins) if (c.cid && o.crops && o.crops[c.cid]) crops[c.cid] = o.crops[c.cid];
  // a photo the user touched (picked a type, fixed or deleted a coin) counts as reviewed: learn from all of it
  const reviewed = o.taught || (o.removed && o.removed.length) || o.coins.some(c => c.a && c.d !== c.a) || !o.isNew;
  if (reviewed) learnCoins(coins.filter(c => c.fv).map(c => [c.d, c.fv]).concat((o.removed || []).map(fv => ["x", fv])));
  learn(coins.filter(c => c.db && (o.taught || (c.a && c.d !== c.a))).map(c => [c.d, c.db]));
  if (o.isNew) {
    const p = { id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6), t: Date.now(), blob: o.blob, w: o.w, h: o.h, coins, crops, check: !!o.check};
    photos.push(p); urls.set(p.id, o.url); await dbPut(p);
  } else {
    const p = photos.find(p => p.id === o.id); p.coins = coins; p.check = false; await dbPut(p);
  }
  return coins;
}

// what the user should check: circles that may not be coins at all, and coins whose type is unsure
function checkMsg(coins) {
  const nN = coins.filter(c => c.n).length, nU = coins.filter(c => c.u && !c.n).length, out = [];
  if (nN) out.push(nN === 1 ? "יש לוודא שעיגול אחד הוא באמת מטבע" : `יש לוודא ש־${nN} עיגולים הם באמת מטבעות`);
  if (nU) out.push(nU === 1 ? "יש לוודא סוג של מטבע אחד" : `יש לוודא סוג של ${nU} מטבעות`);
  return out.join(" · ");
}
/* ---------- review ---------- */
function openReview() {
  $("rImg").src = cur.url || ""; $("rTitle").textContent = cur.isNew ? "בדיקת התמונה" : "עריכת תמונה"; $("rAll").classList.add("hide");
  hidePop(); show("review", true);
}
$("chips").innerHTML = `<button type="button" data-k="auto">אוטומטי</button>` + D.map(d => `<button type="button" data-k="${d.k}">${d.n}</button>`).join("");
function snap() { hist.push(JSON.stringify(cur.coins)); if (hist.length > 60) hist.shift(); $("rUndo").disabled = false; }
function renderReview() {
  if (!cur) return;
  const n = counts(cur.coins);
  const left = cur.coins.filter(c => c.u || c.n).length;
  $("rCnt").textContent = cur.coins.length; $("rAmt").textContent = left ? `❗ עוד ${left} לבדיקה` : money(sumA(cur.coins));
  $("rBd").innerHTML = D.filter(d => n[d.k]).map(d => `<span>${n[d.k]} × ${d.n}</span>`).join("");
  const ds = new Set(cur.coins.map(c => c.d));
  const on = cur.mode == null ? null : cur.mode !== "auto" ? (ds.size === 1 && ds.has(cur.mode) ? cur.mode : null) : (cur.coins.length ? "auto" : null);
  for (const b of $("chips").children) b.classList.toggle("on", b.dataset.k === on);
  if (cur.uNote) { cur.note = checkMsg(cur.coins); if (!cur.note) cur.uNote = false; }
  $("warn").textContent = cur.note || ""; $("warn").classList.toggle("hide", !cur.note);
  const med = medR();
  $("marks").innerHTML = cur.coins.map((c, i) => {
    const r = c.r || med, cls = by[c.d].cls.toLowerCase();
    return `<button type="button" class="mk ${cls}${c.n ? " nq" : c.u ? " uq" : ""}" data-i="${i}" style="right:${((1 - c.x) * 100).toFixed(2)}%;top:${(c.y * 100).toFixed(2)}%;width:${(r * 200).toFixed(2)}%;aspect-ratio:1" aria-label="${by[c.d].n}"><span>${by[c.d].t}</span></button>`;
  }).join("");
}
function medR() { const rs = cur.coins.map(c => c.r).filter(Boolean).sort((a, b) => a - b); return rs.length ? rs[rs.length >> 1] : 0.04; }
$("chips").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b || !cur || !cur.coins.length) return;
  snap(); const k = b.dataset.k;
  cur.mode = k; cur.taught = k !== "auto";
  if (k === "auto") cur.coins.forEach(c => { if (c.a) c.d = c.a; });
  else {
    cur.coins.forEach(c => { c.d = k; c.u = false; c.n = false; });
    if (by[k].cls !== "B") { lastChoice[by[k].cls] = k; saveLast(); }
  }
  cur.note = ""; renderReview();
});
function hidePop() { $("pop").classList.add("hide"); popAt = null; }
function showPop(x, y, i) {
  popAt = { x, y, i }; const p = $("pop");
  const now = i != null ? cur.coins[i].d : null; // the type it has now: tap it to confirm it is right
  p.innerHTML = D.map(d => `<button type="button" data-k="${d.k}"${d.k === now ? ' class="on"' : ""}>${d.k === now ? "✓ " : ""}${d.n}</button>`).join("") + (i != null ? `<button type="button" class="del" data-del="1">${cur.coins[i].n ? "לא מטבע – מחק" : "מחק מטבע"}</button>` : "");
  p.classList.remove("hide");
  const W = $("photo").clientWidth, H = $("photo").clientHeight;
  p.style.right = Math.min(Math.max((1 - x) * W - p.offsetWidth / 2, 4), Math.max(4, W - p.offsetWidth - 4)) + "px";
  let top = y * H + 24; if (top + p.offsetHeight > H) top = Math.max(4, y * H - p.offsetHeight - 24); p.style.top = top + "px";
}
$("pop").addEventListener("click", e => {
  e.stopPropagation(); const b = e.target.closest("button"); if (!b || !popAt) return;
  snap();
  if (b.dataset.del) { const gone = cur.coins.splice(popAt.i, 1)[0]; if (gone && gone.fv && gone.a) (cur.removed = cur.removed || []).push(gone.fv); }
  else if (popAt.i != null) { cur.coins[popAt.i].d = b.dataset.k; cur.coins[popAt.i].u = false; cur.coins[popAt.i].n = false; }
  else cur.coins.push({ x: popAt.x, y: popAt.y, r: medR(), d: b.dataset.k, a: null });
  hidePop(); renderReview();
});
$("photo").addEventListener("click", e => {
  if (!cur || !$("busy").classList.contains("hide") || e.target.closest(".pop")) return;
  const mk = e.target.closest(".mk");
  if (mk) { const c = cur.coins[+mk.dataset.i]; showPop(c.x, c.y, +mk.dataset.i); return; }
  if (popAt) { hidePop(); return; }
  const r = $("rImg").getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
  if (x >= 0 && x <= 1 && y >= 0 && y <= 1) showPop(x, y, null);
});
$("rUndo").onclick = () => { if (!hist.length) return; cur.coins = JSON.parse(hist.pop()); $("rUndo").disabled = !hist.length; hidePop(); renderReview(); };
$("rCancel").onclick = () => {
  if (!$("busy").classList.contains("hide")) return;
  if (cur && cur.isNew && cur.url) URL.revokeObjectURL(cur.url);
  if (queue.length) { nextInQueue(false); return; }
  queue = []; qTotal = 0; cur = null; history.back();
};
$("rSave").onclick = async () => {
  if (!cur || !$("busy").classList.contains("hide")) return;
  const coins = await savePhoto(cur);
  toast(`נשמר: ${coins.length} מטבעות, ${money(sumA(coins))}`);
  if (queue.length) { nextInQueue(false); return; }
  queue = []; qTotal = 0; cur = null; history.back();
};
$("rAll").onclick = async () => {
  if (!cur || !$("busy").classList.contains("hide")) return;
  await savePhoto(cur);
  $("busy").classList.remove("hide");
  let done = qTotal - queue.length, n = 0;
  while (queue.length) {
    done++; $("busyTxt").textContent = `מעבד תמונה ${done} מתוך ${qTotal}…`;
    try { const o = await analyzeFile(queue.shift()); await savePhoto(o); n++; } catch {}
  }
  $("busy").classList.add("hide"); toast(`נשמרו כל התמונות`); finishQueue();
};

/* ---------- report ---------- */
const SHORT = { "0.1": "10 אג׳", "0.5": "½ שקל", "1": "1 שקל", "2": "2 ש״ח", "5": "5 ש״ח", "10": "10 ש״ח" };
function ordered(p) {
  const rs = p.coins.map(c => c.r).filter(Boolean).sort((a, b) => a - b), mr = rs.length ? rs[rs.length >> 1] : 0.04;
  const row = c => Math.round((c.y * p.h) / (p.w * mr * 2.2));
  return p.coins.map(c => c).sort((a, b) => row(a) - row(b) || b.x - a.x);
}
function analysisHTML() {
  let n = 0;
  return photos.map((p, pi) => {
    const list = ordered(p), from = n + 1;
    const marks = list.map(c => {
      n++; const d = by[c.d], r = c.r || 0.04;
      return `<div class="ac ${d.cls.toLowerCase()}" style="right:${((1 - c.x) * 100).toFixed(2)}%;top:${(c.y * 100).toFixed(2)}%;width:${(r * 200).toFixed(2)}%"></div>` +
        `<div class="al" style="right:${((1 - c.x) * 100).toFixed(2)}%;top:${((c.y + (r * p.w) / p.h) * 100).toFixed(2)}%"><b>${n}</b>${SHORT[c.d]}</div>`;
    }).join("");
    return `<div class="anb"><div class="anhd"><b>תמונה ${pi + 1}</b><span>${list.length ? `מטבעות ${from}–${n}` : "אין מטבעות"} · ${money(sumA(p.coins))}</span><button type="button" class="noprint zm">הגדל</button></div>
      <div class="ansc"><div class="anw"><img src="${urlOf(p)}" alt="תמונה ${pi + 1}">${marks}</div></div></div>`;
  }).join("");
}
const bmCache = new Map();
async function cropFor(k) {
  for (const p of photos) {
    const c = p.coins.find(c => c.d === k && c.a); if (!c) continue;
    try {
      if (!bmCache.has(p.id)) bmCache.set(p.id, await loadBitmap(p.blob));
      const bm = bmCache.get(p.id), S = 160, cv = document.createElement("canvas"); cv.width = cv.height = S;
      const ctx = cv.getContext("2d"), r = c.r * bm.width * 1.08, cx = c.x * bm.width, cy = c.y * bm.height;
      ctx.beginPath(); ctx.arc(S / 2, S / 2, S / 2, 0, Math.PI * 2); ctx.clip();
      ctx.drawImage(bm, cx - r, cy - r, 2 * r, 2 * r, 0, 0, S, S);
      return cv;
    } catch {}
  }
  return null;
}
let repData = null;
async function buildReport() {
  const all = photos.flatMap(p => p.coins), n = counts(all), rows = D.filter(d => n[d.k]).reverse();
  const crops = {};
  for (const d of rows) crops[d.k] = await cropFor(d.k);
  const when = new Date().toLocaleString("he-IL", { dateStyle: "full", timeStyle: "short" });
  const nrows = NOTES.filter(b => notes[b.k]).reverse();
  repData = { rows, n, crops, when, total: sumA(all) + notesSum(), count: all.length, nrows, nn: notesCount() };
  $("rep").innerHTML = `<h2>דוח ספירת מטבעות</h2><div class="when">${esc(when)}</div>` +
    rows.map(d => `<div class="rl"><div class="n">${n[d.k]}</div>${crops[d.k] ? `<img src="${crops[d.k].toDataURL("image/jpeg", .85)}" alt="${d.n}">` : `<div class="ic ${d.c}">${d.t}</div>`}<div class="nm">${d.n}</div><div class="v">${money(n[d.k] * d.a)}</div></div>`).join("") +
    nrows.map(b => `<div class="rl"><div class="n">${notes[b.k]}</div><img class="note" src="img/note${b.k}.jpg" alt="₪${b.k}"><div class="nm">שטר ${b.n}</div><div class="v">${money(notes[b.k] * b.a)}</div></div>`).join("") +
    `<div class="tot"><div>סה״כ ${[all.length ? all.length + " מטבעות" : "", repData.nn ? repData.nn + " שטרות" : ""].filter(Boolean).join(" · ")}</div><div class="amt">${money(repData.total)}</div></div>
     <h3 class="anh">איך התמונות נותחו</h3><p class="anp">ליד כל מטבע כתוב המספר שלו בספירה והסוג שזוהה. הקישו "הגדל" כדי לראות מקרוב.</p>` + analysisHTML();
  show("report", true);
}
$("mkReport").onclick = () => {
  const p = photos.find(needsCheck);
  if (p) { toast("קודם צריך לבדוק את המטבעות המסומנים"); const b = document.querySelector(`[data-ed="${p.id}"]`); if (b) b.click(); return; }
  buildReport();
};
$("rep").addEventListener("click", e => {
  const b = e.target.closest(".zm"); if (!b) return;
  const w = b.closest(".anb").querySelector(".anw"), on = w.classList.toggle("big");
  b.textContent = on ? "הקטן" : "הגדל";
});
$("pBack").onclick = () => history.back();
$("pPrint").onclick = () => window.print();
function reportText() {
  const r = repData;
  return `דוח ספירת מטבעות – ${r.when}\n` + r.rows.map(d => `${r.n[d.k]} × ${d.n} = ${money(r.n[d.k] * d.a)}`).concat(r.nrows.map(b => `${notes[b.k]} × שטר ${b.n} = ${money(notes[b.k] * b.a)}`)).join("\n") + `\nסה״כ: ${[r.count ? r.count + " מטבעות" : "", r.nn ? r.nn + " שטרות" : ""].filter(Boolean).join(" · ")} – ${money(r.total)}`;
}
async function reportImage() {
  const r = repData, W = 1080, rowH = 150, NR = r.rows.length + r.nrows.length, H = 260 + NR * rowH + 180;
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H; const x = cv.getContext("2d");
  try { await document.fonts.load('60px "Secular One"'); } catch {}
  x.fillStyle = "#fff"; x.fillRect(0, 0, W, H); x.direction = "rtl"; x.textBaseline = "middle";
  x.fillStyle = "#1c2226"; x.fillRect(0, 0, W, 200);
  x.fillStyle = "#fff"; x.textAlign = "right"; x.font = '64px "Secular One", sans-serif'; x.fillText("דוח ספירת מטבעות", W - 60, 85);
  x.fillStyle = "#b9c1c7"; x.font = "34px Assistant, sans-serif"; x.fillText(r.when, W - 60, 150);
  r.rows.forEach((d, i) => {
    const y = 230 + i * rowH + rowH / 2;
    x.fillStyle = "#16181b"; x.textAlign = "center"; x.font = '72px "Secular One", sans-serif'; x.fillText(String(r.n[d.k]), W - 110, y);
    if (r.crops[d.k]) x.drawImage(r.crops[d.k], W - 320, y - 60, 120, 120);
    else { x.fillStyle = d.cls === "G" ? "#d9a441" : "#c5cad0"; x.beginPath(); x.arc(W - 260, y, 60, 0, 7); x.fill(); x.fillStyle = "#16181b"; x.font = '40px "Secular One"'; x.fillText(d.t, W - 260, y); }
    x.textAlign = "right"; x.fillStyle = "#16181b"; x.font = "600 44px Assistant, sans-serif"; x.fillText(d.n, W - 360, y);
    x.textAlign = "left"; x.font = "700 44px Assistant, sans-serif"; x.fillText(money(r.n[d.k] * d.a), 60, y);
    x.fillStyle = "#eee"; x.fillRect(60, y + rowH / 2 - 1, W - 120, 2);
  });
  r.nrows.forEach((b, j) => {
    const y = 230 + (r.rows.length + j) * rowH + rowH / 2;
    x.fillStyle = "#16181b"; x.textAlign = "center"; x.font = '72px "Secular One", sans-serif'; x.fillText(String(notes[b.k]), W - 110, y);
    const im = noteImgs[b.k];
    if (im && im.complete && im.naturalWidth) { const h = 92, w = h * im.naturalWidth / im.naturalHeight; x.save(); x.beginPath(); x.roundRect ? x.roundRect(W - 200 - w, y - h / 2, w, h, 10) : x.rect(W - 200 - w, y - h / 2, w, h); x.clip(); x.drawImage(im, W - 200 - w, y - h / 2, w, h); x.restore(); }
    else { x.fillStyle = "#cfe3d2"; x.fillRect(W - 330, y - 40, 140, 80); x.fillStyle = "#1f5130"; x.font = '38px "Secular One"'; x.fillText("₪" + b.k, W - 260, y); }
    x.textAlign = "right"; x.fillStyle = "#16181b"; x.font = "600 44px Assistant, sans-serif"; x.fillText("שטר " + b.n, W - 360, y);
    x.textAlign = "left"; x.font = "700 44px Assistant, sans-serif"; x.fillText(money(notes[b.k] * b.a), 60, y);
    x.fillStyle = "#eee"; x.fillRect(60, y + rowH / 2 - 1, W - 120, 2);
  });
  const ty = 230 + NR * rowH + 90;
  x.textAlign = "right"; x.fillStyle = "#5d646b"; x.font = "40px Assistant, sans-serif"; x.fillText(`סה״כ ${[r.count ? r.count + " מטבעות" : "", r.nn ? r.nn + " שטרות" : ""].filter(Boolean).join(" · ")}`, W - 60, ty);
  x.textAlign = "left"; x.fillStyle = "#8a6512"; x.font = '84px "Secular One", sans-serif'; x.fillText(money(r.total), 60, ty);
  return new Promise(res => cv.toBlob(res, "image/png"));
}
$("pShare").onclick = async () => {
  if (!repData) return;
  const text = reportText();
  try {
    const blob = await reportImage(), file = new File([blob], "coin-report.png", { type: "image/png" });
    if (navigator.canShare && navigator.canShare({ files: [file] })) { await navigator.share({ files: [file], text }); return; }
    if (navigator.share) { await navigator.share({ text }); return; }
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "coin-report.png"; a.click();
    toast("התמונה של הדוח הורדה");
  } catch (e) {
    if (e && e.name === "AbortError") return;
    try { await navigator.clipboard.writeText(text); toast("הדוח הועתק כטקסט"); } catch { toast("השיתוף לא הצליח"); }
  }
};

/* ---------- training export (zip: images/, labels/ in YOLO format, coins/<type>/ cut-outs) ---------- */
const CRC = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
function crc32(u8) { let c = 0xffffffff; for (let i = 0; i < u8.length; i++) c = CRC[(c ^ u8[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
function zip(files) { // STORE-only zip
  const enc = new TextEncoder(), parts = [], cen = []; let off = 0;
  for (const f of files) {
    const name = enc.encode(f.name), crc = crc32(f.data), sz = f.data.length;
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true); lh.setUint16(4, 20, true); lh.setUint32(14, crc, true); lh.setUint32(18, sz, true); lh.setUint32(22, sz, true); lh.setUint16(26, name.length, true);
    parts.push(new Uint8Array(lh.buffer), name, f.data);
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 20, true); ch.setUint16(6, 20, true); ch.setUint32(16, crc, true); ch.setUint32(20, sz, true); ch.setUint32(24, sz, true); ch.setUint16(28, name.length, true); ch.setUint32(42, off, true);
    cen.push(new Uint8Array(ch.buffer), name);
    off += 30 + name.length + sz;
  }
  const cs = cen.reduce((p, c) => p + c.length, 0), e = new DataView(new ArrayBuffer(22));
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true); e.setUint32(12, cs, true); e.setUint32(16, off, true);
  return new Blob([...parts, ...cen, new Uint8Array(e.buffer)], { type: "application/zip" });
}
if ($("exportTrain")) $("exportTrain").onclick = async () => {
  const ok = photos.filter(p => !p.check && p.coins.length);
  if (!ok.length) { toast("אין עדיין תמונות מאושרות לייצוא"); return; }
  const tt = document.createElement("div"); tt.className = "toast"; document.body.append(tt);
  const files = []; let nc = 0;
  for (const [pi, p] of ok.entries()) {
    tt.textContent = `מכין ${pi + 1} מתוך ${ok.length}…`;
    const id = p.id;
    files.push({ name: `images/${id}.jpg`, data: new Uint8Array(await p.blob.arrayBuffer()) });
    const lines = p.coins.map(c => {
      const ci = D.findIndex(d => d.k === c.d), r = c.r || 0.04;
      const x0 = Math.max(0, c.x - r), x1 = Math.min(1, c.x + r), y0 = Math.max(0, c.y - (r * p.w) / p.h), y1 = Math.min(1, c.y + (r * p.w) / p.h);
      return `${ci} ${((x0 + x1) / 2).toFixed(6)} ${((y0 + y1) / 2).toFixed(6)} ${(x1 - x0).toFixed(6)} ${(y1 - y0).toFixed(6)}`;
    });
    files.push({ name: `labels/${id}.txt`, data: new TextEncoder().encode(lines.join("\n") + "\n") });
    try {
      const bm = await loadBitmap(p.blob);
      for (const [k, c] of p.coins.entries()) {
        const r = (c.r || 0) * bm.width * 1.04; if (r < 20 || k >= 60) continue;
        const S2 = Math.min(256, Math.round(2 * r)), cv = document.createElement("canvas"); cv.width = cv.height = S2;
        const x = cv.getContext("2d"); x.beginPath(); x.arc(S2 / 2, S2 / 2, S2 / 2, 0, 7); x.clip();
        x.drawImage(bm, c.x * bm.width - r, c.y * bm.height - r, 2 * r, 2 * r, 0, 0, S2, S2);
        const b = await new Promise(res => cv.toBlob(res, "image/png"));
        files.push({ name: `coins/${c.d}/${id}_${k}.png`, data: new Uint8Array(await b.arrayBuffer()) }); nc++;
      }
    } catch {}
  }
  // sharp close-ups (from the full-resolution photo) for the engraving model, labelled with the final type
  for (const p of ok) if (p.crops) for (const [k, c] of p.coins.entries()) {
    const b = c.cid && p.crops[c.cid]; if (!b) continue;
    files.push({ name: `crops/${c.d}/${p.id}_${k}.jpg`, data: new Uint8Array(await b.arrayBuffer()) }); nc++;
  }
  files.push({ name: "personal.json", data: new TextEncoder().encode(JSON.stringify(learningData())) });
  const blob = zip(files), name = `coin-training-${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "")}.zip`;
  tt.remove();
  const file = new File([blob], name, { type: "application/zip" });
  try {
    if (navigator.canShare && navigator.canShare({ files: [file] }) && confirm("לשתף את הקובץ (למשל לדרייב)? ביטול = הורדה לטלפון")) { await navigator.share({ files: [file] }); return; }
  } catch (e) { if (e && e.name === "AbortError") return; }
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; document.body.append(a); a.click(); a.remove();
  toast(`נשמר ${name}: ${ok.length} תמונות, ${nc} מטבעות`);
};

showLearned();
$("ghSetup").onclick = async () => {
  const cur = ghToken();
  const t = prompt(cur ? "הטוקן שמור. כדי להחליף, הדביקו טוקן חדש (או השאירו ריק כדי לנתק):" : "הדביקו טוקן של GitHub עם הרשאת gist בלבד:", "");
  if (t === null) return;
  try { if (t.trim()) localStorage.setItem("cc-gh-token", t.trim()); else { localStorage.removeItem("cc-gh-token"); localStorage.removeItem("cc-gist"); showSync("גיבוי לגיטהאב: כבוי"); return; } } catch {}
  showSync("גיבוי לגיטהאב: מתחבר…"); await pullGist(); await pushGist(); showLearned();
};

/* ---------- start ---------- */
(async () => {
  db = await openDB();
  photos = ((await dbAll()) || []).sort((a, b) => a.t - b.t);
  renderHome();
  showSync(ghToken() ? "גיבוי לגיטהאב: מתחבר…" : "גיבוי לגיטהאב: כבוי (הלמידה נשמרת בטלפון)");
  restoreLearning();
  // which detector is active? (trained model if model/coins.onnx exists)
  const id = ++reqId;
  let one = false; try { one = localStorage.getItem("cc-onecore") === "1"; } catch {}
  const multi = self.crossOriginIsolated && !one;
  const probe = wait => new Promise(done => { const id = ++reqId; const t = wait ? setTimeout(() => { pending.delete(id); done("timeout"); }, wait) : 0; pending.set(id, { res: x => { clearTimeout(t); done(x); }, rej: () => { clearTimeout(t); done(null); } }); getWorker().postMessage({ id, probe: true }); });
  let r = await probe(multi ? 120000 : 0);
  // several cores failed to start the models on this phone (error or no answer): go back to one core for good
  if (multi && (r === "timeout" || (r && !r.model))) { try { localStorage.setItem("cc-onecore", "1"); } catch {} if (worker) worker.terminate(); worker = null; for (const p of pending.values()) p.rej(new Error("restart")); pending.clear(); r = await probe(); }
  if (r && r !== "timeout") showEngines(r); else $("engine").textContent = "מנוע זיהוי: מודל מובנה ✓";
})();
if ("serviceWorker" in navigator && location.protocol === "https:") navigator.serviceWorker.register("sw.js").catch(() => {});
}
