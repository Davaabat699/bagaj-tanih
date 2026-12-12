/**
 * sheetLogger.js — Таны GitHub Pages (davaabat699.github.io/bagaj-tanih/)
 * сайт дээр таньсан багажийн мэдээллийг зураггүйгээр Google Sheet рүү бичих файл.
 *
 * Суулгах заавар:
 * 1. Энэ файлыг өөрийн сайтны хавтсанд (index.html-ийн хажууд) хуулна.
 * 2. index.html дотор <script src="sheetLogger.js"></script> гэж холбоно.
 * 3. Таны YOLO загвар багаж таних үед:
 *    window.BagajSheetLogger.logToolToGoogleSheet(toolObj, confidencePercent, "Камер");
 *    функцийг дуудна.
 */
(function (global) {
  const APPS_SCRIPT_URL = "https://script.google.com/macros/s/AKfycbxmNGo9V2rEdTLvxbkShwXlBR9X53hCBgX-o7uV5YuAtbxgGFoZhTWDjAuD0LCDYjW75g/exec";
  const COOLDOWN_MS = 10000; // Ижил багажийг 10 секунд дотор давхар бүртгэхгүй
  const lastLoggedAt = new Map();

  function pad2(n) {
    return String(n).padStart(2, "0");
  }

  function shouldLogNow(toolKey) {
    const nowMs = Date.now();
    const prevMs = lastLoggedAt.get(toolKey) || 0;
    if (nowMs - prevMs < COOLDOWN_MS) {
      return false;
    }
    lastLoggedAt.set(toolKey, nowMs);
    return true;
  }

  async function logToolToGoogleSheet(recognizedTool, confidencePercent, sourceLabel, options) {
    if (!recognizedTool || !recognizedTool.name) {
      return { ok: false, reason: "missing_tool" };
    }

    const opts = options || {};
    if (opts.consentCheckboxSelector) {
      const cb = document.querySelector(opts.consentCheckboxSelector);
      if (cb && !cb.checked) {
        return { ok: false, reason: "consent_unchecked" };
      }
    }

    const dedupeKey = recognizedTool.id || recognizedTool.name;
    if (!opts.skipCooldown && !shouldLogNow(dedupeKey)) {
      return { ok: false, reason: "cooldown" };
    }

    const url = (opts.webhookUrl || APPS_SCRIPT_URL || "").trim();
    if (!url || url.indexOf("https://script.google.com/macros/") !== 0) {
      console.warn("Apps Script Web App URL тохируулаагүй байна.");
      return { ok: false, reason: "invalid_url" };
    }

    const now = new Date();
    const payload = {
      date: now.getFullYear() + "-" + pad2(now.getMonth() + 1) + "-" + pad2(now.getDate()),
      time: pad2(now.getHours()) + ":" + pad2(now.getMinutes()),
      toolId: recognizedTool.id || "",
      toolName: recognizedTool.name,
      category: recognizedTool.category || "",
      safety: recognizedTool.safety || "",
      initialDate: recognizedTool.initialDate || "",
      confidence: Math.round(Number(confidencePercent) || 0),
      source: sourceLabel || "Камер",
      observation: recognizedTool.notes || recognizedTool.observation || ""
    };

    // GitHub Pages-ээс CORS алдаагүй илгээхийн тулд no-cors + text/plain ашиглана
    await fetch(url, {
      method: "POST",
      mode: "no-cors",
      headers: { "Content-Type": "text/plain;charset=utf-8" },
      body: JSON.stringify(payload)
    });

    return { ok: true, payload: payload };
  }

  global.BagajSheetLogger = {
    logToolToGoogleSheet: logToolToGoogleSheet,
    shouldLogNow: shouldLogNow
  };
})(window);
