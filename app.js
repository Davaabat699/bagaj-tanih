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
async function loadModel() {
  try {
    setStatus("Загвар ачаалж байна…");
    META = await (await fetch("meta.json", { cache: "no-cache" })).json();
    const head = await fetch("tools.onnx", { method: "HEAD" });
    if (!head.ok) throw new Error("no model");
    await new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/ort.min.js";
      s.onload = res; s.onerror = () => rej(new Error("ort")); document.head.appendChild(s);
    });
    ortLib = window.ort;
    ortLib.env.wasm.numThreads = 1;
    ortLib.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";
    session = await ortLib.InferenceSession.create("tools.onnx", { executionProviders: ["wasm"] });
    setStatus("Загвар бэлэн.");
  } catch (e) {
    session = null;
    setStatus("Таних загвар (tools.onnx) энд байхгүй байна. Лавлах хэсэг ажиллана; таних хэсгийг идэвхжүүлэхийн тулд README-г үзнэ үү.", "warn");
  }
}

const work = document.createElement("canvas");
async function infer(src, sw, sh) {
  const S = META.imgsz, p = Detector.letterbox(sw, sh, S);
  work.width = work.height = S;
  const g = work.getContext("2d", { willReadFrequently: true });
  g.fillStyle = "rgb(114,114,114)"; g.fillRect(0, 0, S, S);
  g.drawImage(src, 0, 0, sw, sh, p.padX, p.padY, p.w, p.h);
  const px = g.getImageData(0, 0, S, S).data, A = S * S, f = new Float32Array(3 * A);
  for (let i = 0, j = 0; i < A; i++, j += 4) { f[i] = px[j] / 255; f[A + i] = px[j + 1] / 255; f[2 * A + i] = px[j + 2] / 255; }
  const r = await session.run({ [session.inputNames[0]]: new ortLib.Tensor("float32", f, [1, 3, S, S]) });
  const o = r[session.outputNames[0]], nc = o.dims[1] - 4, N = o.dims[2];
  return Detector.decode(o.data, N, nc, p, +$("conf").value, 0.45);
}

/* ---------- Харуулах ---------- */
function drawBoxes(ctx, W, H, dets) {
  ctx.lineWidth = Math.max(2, W / 320); ctx.font = `bold ${Math.max(14, W / 45)}px system-ui, sans-serif`; ctx.textBaseline = "top";
  for (const d of dets) {
    const t = TOOLS[d.cls]; if (!t) continue;
    const x = d.x1 * W, y = d.y1 * H, w = (d.x2 - d.x1) * W, h = (d.y2 - d.y1) * H;
    ctx.strokeStyle = "#ffd333"; ctx.strokeRect(x, y, w, h);
    const label = `${t.name_mn} ${Math.round(d.score * 100)}%`, tw = ctx.measureText(label).width + 10, th = parseInt(ctx.font) + 8;
    const ly = y - th < 0 ? y : y - th;
    ctx.fillStyle = "#ffd333"; ctx.fillRect(x, ly, tw, th);
    ctx.fillStyle = "#14120b"; ctx.fillText(label, x + 5, ly + 4);
  }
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
  running = false; stable = { cls: -1, n: 0 }; if (stream) stream.getTracks().forEach(t => t.stop()); stream = null;
  $("video").srcObject = null; $("stage").classList.remove("live"); $("btnCam").textContent = "Камер асаах";
  const c = $("overlay"); c.getContext("2d").clearRect(0, 0, c.width, c.height);
}
async function loop() {
  const v = $("video"), c = $("overlay"), ctx = c.getContext("2d");
  while (running) {
    if (v.readyState >= 2) {
      const t0 = performance.now();
      try {
        const dets = await infer(v, v.videoWidth, v.videoHeight);
        c.width = v.videoWidth; c.height = v.videoHeight; ctx.clearRect(0, 0, c.width, c.height);
        drawBoxes(ctx, c.width, c.height, dets); showResult(dets); maybeLogCamera(dets);
        setStatus(dets.length ? "" : "Багаж илрээгүй. Багажаа камерт ойртуулж, тод гэрэлд үзүүлнэ үү.");
      } catch (e) { setStatus("Таних алдаа: " + e.message, "err"); running = false; break; }
      const dt = performance.now() - t0; if (dt < 80) await new Promise(r => setTimeout(r, 80 - dt));
    } else await new Promise(r => setTimeout(r, 50));
  }
}

/* ---------- Google Sheet-д бүртгэх (зураг биш, зөвхөн таньсан багажийн мэдээлэл) ---------- */
async function sendLog(dets) {
  const url = window.SHEET_URL;
  if (!url || !$("consent").checked) return;
  try {
    const top = dets[0], t = top ? TOOLS[top.cls] : null;
    // Улаанбаатарын цагаар: "2026-12-12 16:51"
    const [date, time] = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Ulaanbaatar", year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date()).split(" ");
    const payload = { date, time, toolId: t ? t.id : "", toolName: t ? t.name_mn : "(илрээгүй)", category: t ? t.category_mn : "",
      safety: t ? t.safety : "", source: "Вэб", observation: t ? t.purpose : "" };
    if (top) payload.confidence = Math.round(top.score * 100);
    await fetch(url, { method: "POST", mode: "no-cors", headers: { "Content-Type": "text/plain;charset=utf-8" }, body: JSON.stringify(payload) });
  } catch (e) { /* бүртгэл амжилтгүй болсон ч таних ажил үргэлжилнэ */ }
}


/* Камераар: нэг багаж ~5 фрейм дараалан тогтвортой илрэхэд бүртгэнэ, ижил багажийг 30 секундэд нэг л удаа */
let stable = { cls: -1, n: 0 };
const lastLogged = {};
function maybeLogCamera(dets) {
  const top = dets[0];
  if (!top) { stable = { cls: -1, n: 0 }; return; }
  if (stable.cls === top.cls) stable.n++; else stable = { cls: top.cls, n: 1 };
  if (stable.n >= 5) {
    const now = Date.now();
    if (!lastLogged[top.cls] || now - lastLogged[top.cls] > 30000) { lastLogged[top.cls] = now; sendLog(dets); }
  }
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
    const dets = await infer(img, img.naturalWidth, img.naturalHeight);
    drawBoxes(ctx, W, H, dets); pinned = null; hist.length = 0; showResult(dets);
    sendLog(dets);
    setStatus(dets.length ? "" : "Багаж илрээгүй. Итгэлийн хязгаарыг бууруулж үзнэ үү.");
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
  initCatalog(); showInCard(null); loadModel();
})();
