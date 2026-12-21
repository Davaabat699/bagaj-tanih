"use strict";
const $ = id => document.getElementById(id);
const CAT_MN = {};          // English -> Mongolian ангилал
let TOOLS = [], META = null, session = null, ortLib = null;
let stream = null, facing = "environment", running = false, pinned = null;
const hist = [];            // сүүлийн фреймүүдийн таамаг (тогтворжуулах)

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function setStatus(t, cls) { const s = $("status"); s.textContent = t; s.className = "status " + (cls || ""); }

/* ---------- Лавлах ---------- */
function toolCard(t) {
  const kits = (t.kits || []).map(k => `<li>${esc(k.job)} <span>· ${esc(k.level)}${k.time ? ", " + esc(k.time) : ""}</span></li>`).join("");
  return `<div class="card"><span class="tag">№${t.id} · ${esc(t.category_mn)}</span>
    <h3 id="dlgTitle">${esc(t.name_mn)}</h3><p class="en">${esc(t.name_en)}</p>
    <dl><dt>Зориулалт</dt><dd>${esc(t.purpose)}</dd>
    <dt>Материал</dt><dd>${esc(t.material)}</dd>
    <dt>Аюулгүй ажиллагаа</dt><dd class="safety">${esc(t.safety)}</dd>
    ${kits ? `<dt>Ажлын иж бүрдэл</dt><dd><ul class="kits">${kits}</ul></dd>` : ""}</dl></div>`;
}
function showInCard(t) { $("card").innerHTML = t ? toolCard(t) : '<p class="placeholder">Багажаа камерт үзүүлбэл мэдээлэл энд гарна.</p>'; }

function renderGrid() {
  const q = $("q").value.trim().toLowerCase(), cat = $("cats").dataset.cat || "";
  const list = TOOLS.filter(t => (!cat || t.category === cat) &&
    (!q || (t.name_mn + " " + t.name_en + " " + t.purpose).toLowerCase().includes(q)));
  $("grid").innerHTML = list.length ? list.map(t =>
    `<li><button data-id="${t.id}"><span class="n">${t.id}</span><span class="t">${esc(t.name_mn)}</span>
     <span class="c">${esc(t.name_en)} · ${esc(t.category_mn)}</span></button></li>`).join("")
    : '<li class="empty-grid">Илэрц олдсонгүй.</li>';
}
function initCatalog() {
  const cats = [...new Map(TOOLS.map(t => [t.category, t.category_mn]))];
  const box = $("cats");
  box.innerHTML = `<button class="cat" aria-pressed="true" data-c="">Бүгд</button>` +
    cats.map(([en, mn]) => `<button class="cat" aria-pressed="false" data-c="${esc(en)}">${esc(mn)}</button>`).join("");
  box.dataset.cat = "";
  box.addEventListener("click", e => {
    const b = e.target.closest(".cat"); if (!b) return;
    box.dataset.cat = b.dataset.c;
    box.querySelectorAll(".cat").forEach(x => x.setAttribute("aria-pressed", x === b));
    renderGrid();
  });
  $("q").addEventListener("input", renderGrid);
  $("grid").addEventListener("click", e => {
    const b = e.target.closest("button[data-id]"); if (!b) return;
    $("dlgBody").innerHTML = toolCard(TOOLS.find(t => t.id == b.dataset.id));
    $("dlg").showModal();
  });
  $("dlgClose").onclick = () => $("dlg").close();
  $("dlg").addEventListener("click", e => { if (e.target === $("dlg")) $("dlg").close(); });
  renderGrid();
  const nCat = cats.length, nKit = new Set(TOOLS.flatMap(t => (t.kits || []).map(k => k.job))).size;
  $("stats").innerHTML = [[TOOLS.length, "багаж"], [nCat, "ангилал"], [nKit, "ажлын иж бүрдэл"]]
    .map(([n, l]) => `<li><b>${n}</b><span>${l}</span></li>`).join("");
}

/* ---------- Загвар ---------- */
const ORT_CDNS = [
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/",
  "https://unpkg.com/onnxruntime-web@1.18.0/dist/",
  "https://cdnjs.cloudflare.com/ajax/libs/onnxruntime-web/1.18.0/"
];
function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src; s.onload = res; s.onerror = () => rej(new Error("script " + src));
    document.head.appendChild(s);
  });
}
async function loadModel() {
  let step = "meta.json";
  try {
    setStatus("Загвар ачаалж байна…");
    const mr = await fetch("meta.json", { cache: "no-cache" });
    if (!mr.ok) throw new Error("meta.json " + mr.status);
    META = await mr.json();
    step = "tools.onnx";
    const head = await fetch("tools.onnx", { method: "HEAD" });
    if (!head.ok) throw new Error("tools.onnx " + head.status);
    step = "onnxruntime";
    let base = null;
    if (!window.ort) {
      for (const b of ORT_CDNS) {
        try { await loadScript(b + "ort.min.js"); if (window.ort) { base = b; break; } } catch (_) {}
      }
      if (!window.ort) throw new Error("onnxruntime-web татагдсангүй (интернет эсвэл сүлжээний хязгаарлалт)");
    }
    ortLib = window.ort;
    ortLib.env.wasm.numThreads = 1;
    if (base) ortLib.env.wasm.wasmPaths = base;
    step = "загвар ачаалах";
    session = await ortLib.InferenceSession.create("tools.onnx", { executionProviders: ["wasm"] });
    setStatus("Загвар бэлэн.");
  } catch (e) {
    session = null;
    console.error("loadModel:", step, e);
    setStatus("Загвар ачаалагдсангүй (" + step + "): " + (e && e.message ? e.message : e) + ". Хуудсыг Ctrl+F5-аар шинэчилж, интернетээ шалгана уу. Лавлах хэсэг ажиллана.", "warn");
  }
}

const work = document.createElement("canvas");
async function infer(src, sw, sh, minConf) {
  const S = META.imgsz, p = Detector.letterbox(sw, sh, S);
  work.width = work.height = S;
  const g = work.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "rgb(114,114,114)"; g.fillRect(0, 0, S, S);
  g.drawImage(src, 0, 0, sw, sh, p.padX, p.padY, p.w, p.h);
  const px = g.getImageData(0, 0, S, S).data, A = S * S, f = new Float32Array(3 * A);
  for (let i = 0, j = 0; i < A; i++, j += 4) { f[i] = px[j] / 255; f[A + i] = px[j + 1] / 255; f[2 * A + i] = px[j + 2] / 255; }
  const r = await session.run({ [session.inputNames[0]]: new ortLib.Tensor("float32", f, [1, 3, S, S]) });
  const o = r[session.outputNames[0]], nc = o.dims[1] - 4, N = o.dims[2];
  return Detector.decode(o.data, N, nc, p, minConf != null ? minConf : +$("conf").value, 0.45);
}

/* ---------- Харуулах ---------- */
const OTHER_MIN = 0.25;      // босгоос доош ч гэсэн энэ оноотой "багаж шиг" зүйл байвал «Өөр багаж», үгүй бол «Багаж танигдсангүй»
function drawTag(ctx, W, x, y, label) {
  const fs = Math.round(Math.max(14, W / 45));
  ctx.font = `bold ${fs}px system-ui, sans-serif`; ctx.textBaseline = "top";
  const tw = ctx.measureText(label).width + 10, th = fs + 8, ly = y - th < 0 ? y : y - th;
  ctx.fillStyle = "#ffd333"; ctx.fillRect(x, ly, tw, th);
  ctx.fillStyle = "#14120b"; ctx.fillText(label, x + 5, ly + 4);
}
const CAN_BLUR = (() => { try { const g = document.createElement("canvas").getContext("2d"); g.filter = "blur(2px)"; return g.filter === "blur(2px)"; } catch (_) { return false; } })();
const small = document.createElement("canvas");
/* Ар талыг бүдгэрүүлж харлуулна. Камерын дүрсэнд хөнгөн арга (жижигсгээд томруулах), зурагт жинхэнэ blur */
function drawBlurred(ctx, src, W, H, live) {
  if (CAN_BLUR && !live) {
    ctx.save(); ctx.filter = `blur(${Math.max(8, Math.round(W / 70))}px)`;
    ctx.drawImage(src, -24, -24, W + 48, H + 48); ctx.restore();
  } else {
    const s = live ? 72 : Math.max(10, Math.round(W / 28));
    small.width = s; small.height = Math.max(10, Math.round(H * s / W));
    small.getContext("2d").drawImage(src, 0, 0, small.width, small.height);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(small, 0, 0, W, H);
  }
  ctx.fillStyle = "rgba(10,9,5,0.5)"; ctx.fillRect(0, 0, W, H);
}
/* Таньсан НЭГ багажийн хэсгийг л тод үлдээж, шар хүрээ, гэрлээр тодруулна */
const MAX_FOCUS = 0.78;   // загвар бүх зургийг хамарсан хайрцаг өгвөл тод хэсгийг голын 78%-д багтааж, ар тал нь бүдэг харагдана
function focusBox(d) {
  let { x1, y1, x2, y2 } = d, w = x2 - x1, h = y2 - y1;
  if (w > MAX_FOCUS) { const m = (x1 + x2) / 2; x1 = m - MAX_FOCUS / 2; x2 = m + MAX_FOCUS / 2; }
  if (h > MAX_FOCUS) { const m = (y1 + y2) / 2; y1 = m - MAX_FOCUS / 2; y2 = m + MAX_FOCUS / 2; }
  return { cls: d.cls, score: d.score, x1, y1, x2, y2 };
}
function drawFocused(ctx, src, srcW, srcH, W, H, d0) {
  const d = focusBox(d0), t = TOOLS[d.cls]; if (!t) return;
  const pad = 0.015, kx = srcW / W, ky = srcH / H;
  const x1 = Math.max(0, (d.x1 - pad) * W), y1 = Math.max(0, (d.y1 - pad) * H);
  const x2 = Math.min(W, (d.x2 + pad) * W), y2 = Math.min(H, (d.y2 + pad) * H), w = x2 - x1, h = y2 - y1;
  if (w < 4 || h < 4) return;
  ctx.save(); ctx.shadowColor = "rgba(255,211,51,0.95)"; ctx.shadowBlur = Math.max(14, W / 45);
  ctx.fillStyle = "#000"; ctx.fillRect(x1, y1, w, h); ctx.restore();
  ctx.drawImage(src, x1 * kx, y1 * ky, w * kx, h * ky, x1, y1, w, h);
  ctx.lineWidth = Math.max(3, W / 240); ctx.strokeStyle = "#ffd333"; ctx.strokeRect(x1, y1, w, h);
  drawTag(ctx, W, x1, y1, `${t.name_mn} ${Math.round(d.score * 100)}%`);
}
function drawUnknownBadge(ctx, W, H, text) {
  ctx.fillStyle = "rgba(10,9,5,0.35)"; ctx.fillRect(0, 0, W, H);
  drawTag(ctx, W, 16, 16 + Math.round(Math.max(14, W / 45)) + 8, text);
}
/* Үр дүнг 3 ангилна: tool (таньсан) / other (өөр багаж байж магадгүй) / none (багаж танигдсангүй) */
function classify(all) {
  const thr = +$("conf").value, dets = all.filter(d => d.score >= thr);
  if (dets.length) return { kind: "tool", dets, near: all[0] };
  return { kind: all[0] && all[0].score >= OTHER_MIN ? "other" : "none", dets: [], near: all[0] };
}
const KIND_LABEL = { other: "Өөр багаж", none: "Багаж танигдсангүй" };
function showUnknown(kind, near) {
  $("chips").innerHTML = ""; pinned = null; hist.length = 0;
  const nearTxt = near && TOOLS[near.cls] ? `<p class="en">Хамгийн ойр таамаг: ${esc(TOOLS[near.cls].name_mn)} ${Math.round(near.score * 100)}%</p>` : "";
  $("card").innerHTML = kind === "other"
    ? `<div class="card unknown"><span class="tag">Өөр багаж</span><h3>Өөр багаж</h3>
       <p>Энэ нь манай датасетийн 30 багажид ороогүй өөр багаж байж магадгүй.</p>${nearTxt}</div>`
    : `<div class="card unknown"><span class="tag">Танигдсангүй</span><h3>Багаж танигдсангүй</h3>
       <p>Багаж биш эсвэл тод харагдсангүй. Багажаа бүтнээр нь, тод гэрэлд харуулж үзнэ үү.</p></div>`;
}
function showResult(dets) {
  const top = dets.slice(0, 4);
  $("chips").innerHTML = top.map(d => `<button class="chip${pinned === d.cls ? " pinned" : ""}" data-c="${d.cls}">${esc(TOOLS[d.cls].name_mn)}<small>${Math.round(d.score * 100)}%</small></button>`).join("");
  let id = pinned;
  if (id == null) {   // сүүлийн фреймүүдэд хамгийн их давтагдсан/итгэлтэй ангилал
    hist.push(top[0] ? top[0].cls : -1); if (hist.length > 6) hist.shift();
    const cnt = {}; hist.forEach(c => { if (c >= 0) cnt[c] = (cnt[c] || 0) + 1; });
    const best = Object.entries(cnt).sort((a, b) => b[1] - a[1])[0];
    id = best && best[1] >= 2 ? +best[0] : (top[0] ? top[0].cls : null);
  }
  if (id != null) showInCard(TOOLS[id]);
}
$("chips").addEventListener("click", e => {
  const b = e.target.closest(".chip"); if (!b) return;
  const c = +b.dataset.c; pinned = pinned === c ? null : c; if (pinned != null) showInCard(TOOLS[c]);
});

/* ---------- Камер ---------- */
async function startCam() {
  if (!session) { setStatus("Загвар олдсонгүй тул таних боломжгүй (README-г үзнэ үү).", "warn"); return; }
  if (!navigator.mediaDevices?.getUserMedia) { setStatus("Энэ хөтөч камер дэмжихгүй байна (HTTPS шаардлагатай).", "err"); return; }
  stopCam();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 1280 } }, audio: false });
  } catch (e) { setStatus("Камерт хандах зөвшөөрөл олгогдсонгүй эсвэл камер олдсонгүй.", "err"); return; }
  const v = $("video"); v.srcObject = stream; await v.play();
  $("stage").style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`; $("stage").classList.add("live");
  $("btnCam").textContent = "Камер зогсоох"; setStatus(""); running = true; loop();
}
function stopCam() {
  running = false; cand = { key: null, t: 0 }; lastLoggedKey = null; latest = null; shownKey = null; if (stream) stream.getTracks().forEach(t => t.stop()); stream = null;
  $("video").srcObject = null; $("stage").classList.remove("live"); $("btnCam").textContent = "Камер асаах";
  const c = $("overlay"); c.getContext("2d").clearRect(0, 0, c.width, c.height);
}
let latest = null, latestT = 0, shownKey = null, shownT = 0, renderBox = null;
const sleep = ms => new Promise(r => setTimeout(r, ms));
/* Таних давталт (удаан, тус тусдаа) ба зурах давталт (rAF, жигд) тусдаа ажиллана — тиймээс дүрс гацахгүй */
async function loop() {
  const v = $("video");
  renderLoop();
  while (running) {
    if (v.readyState >= 2) {
      const t0 = performance.now();
      try {
        const cls = classify(await infer(v, v.videoWidth, v.videoHeight, 0.05));
        if (!running) break;
        latest = cls; latestT = performance.now();
        const dwell = trackLog(cls);
        const key = cls.kind === "tool" ? "t" + cls.dets[0].cls : cls.kind;
        if (cls.kind === "tool") {
          if (key !== shownKey || performance.now() - shownT > 500) { shownKey = key; shownT = performance.now(); showResult(cls.dets); setStatus(""); }
        } else if (dwell >= 1000 && key !== shownKey) { shownKey = key; showUnknown(cls.kind, cls.near); setStatus(KIND_LABEL[cls.kind] + "."); }
      } catch (e) { setStatus("Таних алдаа: " + e.message, "err"); running = false; break; }
      const dt = performance.now() - t0; if (dt < 60) await sleep(60 - dt);
    } else await sleep(50);
  }
}
function renderLoop() {
  const v = $("video"), c = $("overlay"), ctx = c.getContext("2d");
  const frame = () => {
    if (!running) return;
    requestAnimationFrame(frame);
    if (v.readyState < 2) return;
    const vw = v.videoWidth, vh = v.videoHeight, W = Math.min(vw, 640), H = Math.round(vh * W / vw);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    if (latest && latest.kind === "tool" && performance.now() - latestT < 700) {
      const t = latest.dets[0];
      if (!renderBox || renderBox.cls !== t.cls) renderBox = { ...t };
      else for (const k of ["x1", "y1", "x2", "y2", "score"]) renderBox[k] += (t[k] - renderBox[k]) * 0.4;
      drawBlurred(ctx, v, W, H, true); drawFocused(ctx, v, vw, vh, W, H, renderBox);
    } else { renderBox = null; ctx.clearRect(0, 0, W, H); }
  };
  requestAnimationFrame(frame);
}

/* ---------- Google Sheet-д бүртгэх (зураг биш, зөвхөн текст мэдээлэл) ---------- */
async function sendLog(dets, opt = {}) {
  const url = window.SHEET_URL;
  if (!url || !$("consent").checked) return;
  try {
    const top = dets[0], t = top ? TOOLS[top.cls] : null, kind = opt.kind || "none";
    const [date, time] = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Ulaanbaatar", year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date()).split(" ");
    const near = opt.near && TOOLS[opt.near.cls] ? ` Хамгийн ойр: ${TOOLS[opt.near.cls].name_mn} ${Math.round(opt.near.score * 100)}%.` : "";
    const payload = { date, time, toolId: t ? t.id : "", toolName: t ? t.name_mn : KIND_LABEL[kind],
      category: t ? t.category_mn : (kind === "other" ? "Өөр багаж" : "Танигдаагүй"), safety: t ? t.safety : "",
      source: opt.source || "Вэб (камер)",
      observation: t ? t.purpose : (kind === "other" ? "Манай 30 багажид ороогүй өөр багаж байж магадгүй." : "Багаж биш эсвэл тод харагдсангүй.") + near };
    if (top) payload.confidence = Math.round(top.score * 100);
    await fetch(url, { method: "POST", mode: "no-cors", headers: { "Content-Type": "text/plain;charset=utf-8" }, body: JSON.stringify(payload) });
  } catch (e) { /* бүртгэл амжилтгүй болсон ч таних ажил үргэлжилнэ */ }
}

/* Камераар бүртгэх дүрэм: үр дүн (тухайн багаж / «Өөр багаж» / «Багаж танигдсангүй») 2 секунд тогтвортой байвал
   нэг мөр бичнэ. Дараагийн мөр нь зөвхөн үр дүн ӨӨРЧЛӨГДӨХӨД л орно (ижил багажийг удаан харуулахад давтахгүй). */
const LOG_AFTER_MS = 2000;
let cand = { key: null, t: 0 }, lastLoggedKey = null;
function trackLog(c) {
  const now = Date.now(), key = c.kind === "tool" ? "t" + c.dets[0].cls : c.kind;
  if (key !== cand.key) cand = { key, t: now };
  if (now - cand.t >= LOG_AFTER_MS && key !== lastLoggedKey) {
    lastLoggedKey = key;
    if (c.kind === "tool") sendLog(c.dets); else sendLog([], { kind: c.kind, near: c.near });
  }
  return now - cand.t;
}

async function fromFile(file) {
  if (!file) return;
  if (!session) { setStatus("Загвар олдсонгүй тул таних боломжгүй (README-г үзнэ үү).", "warn"); return; }
  stopCam();
  const img = new Image(); img.src = URL.createObjectURL(file); await img.decode();
  const k = Math.min(1, 1280 / Math.max(img.naturalWidth, img.naturalHeight)), W = Math.round(img.naturalWidth * k), H = Math.round(img.naturalHeight * k);
  const c = $("overlay"), ctx = c.getContext("2d"); c.width = W; c.height = H;
  $("stage").style.aspectRatio = `${W} / ${H}`; $("stage").classList.add("live");
  ctx.drawImage(img, 0, 0, W, H);
  try {
    const all = await infer(img, img.naturalWidth, img.naturalHeight, 0.05);   // хамгийн ойр таамгийг ялгахын тулд бага босгоор
    const c2 = classify(all);
    ctx.clearRect(0, 0, W, H);
    if (c2.kind === "tool") { drawBlurred(ctx, img, W, H, false); drawFocused(ctx, img, img.naturalWidth, img.naturalHeight, W, H, c2.dets[0]); }
    else { ctx.drawImage(img, 0, 0, W, H); drawUnknownBadge(ctx, W, H, KIND_LABEL[c2.kind]); }
    pinned = null; hist.length = 0;
    if (c2.kind === "tool") showResult(c2.dets); else showUnknown(c2.kind, c2.near);
    sendLog(c2.dets, { kind: c2.kind, near: c2.near, source: "Вэб (зураг)" });
    setStatus(c2.kind === "tool" ? "" : KIND_LABEL[c2.kind] + ".");
  } catch (e) { setStatus("Таних алдаа: " + e.message, "err"); }
  URL.revokeObjectURL(img.src);
}

/* ---------- Эхлүүлэх ---------- */
$("btnCam").onclick = () => (running ? stopCam() : startCam());
$("btnFlip").onclick = () => { facing = facing === "environment" ? "user" : "environment"; if (running) startCam(); };
$("file").onchange = e => { fromFile(e.target.files[0]); e.target.value = ""; };
$("conf").oninput = e => { $("confVal").textContent = Math.round(e.target.value * 100) + "%"; };
(async () => {
  TOOLS = await (await fetch("tools.json")).json();
  try {   // names.json дахь шинэ нэрс tools.json-ийн нэрийг солино (вэб болон Google Sheet-д хоёуланд нь хэрэглэгдэнэ)
    const r = await fetch("names.json", { cache: "no-cache" });
    if (r.ok) { const nm = await r.json(); TOOLS.forEach(t => { const v = nm[String(t.id)]; if (typeof v === "string" && v.trim()) t.name_mn = v.trim(); }); }
  } catch (_) { /* names.json байхгүй бол анхны нэрээр */ }
  initCatalog(); showInCard(null); loadModel();
})();
