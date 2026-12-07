/* YOLO (ultralytics ONNX) гаралтын декодер. Браузер болон node дээр ажиллана. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Detector = factory();
})(typeof self !== "undefined" ? self : this, function () {
  // Зургийг S×S дөрвөлжинд харьцаа алдагдуулахгүй байрлуулах параметр
  function letterbox(srcW, srcH, S) {
    const scale = Math.min(S / srcW, S / srcH);
    const w = Math.round(srcW * scale), h = Math.round(srcH * scale);
    return { scale, w, h, padX: Math.floor((S - w) / 2), padY: Math.floor((S - h) / 2), srcW, srcH, S };
  }
  function iou(a, b) {
    const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
    const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return u > 0 ? inter / u : 0;
  }
  function nms(dets, thr) {
    dets.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const d of dets) {
      if (keep.every(k => k.cls !== d.cls || iou(k, d) < thr)) keep.push(d);
    }
    return keep;
  }
  // data: [4+nc, N] (channel-major). Буцаах: хэвийн (0..1) координаттай хайрцгууд
  function decode(data, N, nc, p, conf, iouThr) {
    const out = [];
    for (let i = 0; i < N; i++) {
      let best = -1, bs = conf;
      for (let c = 0; c < nc; c++) {
        const s = data[(4 + c) * N + i];
        if (s > bs) { bs = s; best = c; }
      }
      if (best < 0) continue;
      const cx = data[i], cy = data[N + i], w = data[2 * N + i], h = data[3 * N + i];
      const cl = v => Math.min(1, Math.max(0, v));
      out.push({
        cls: best, score: bs,
        x1: cl((cx - w / 2 - p.padX) / p.scale / p.srcW), y1: cl((cy - h / 2 - p.padY) / p.scale / p.srcH),
        x2: cl((cx + w / 2 - p.padX) / p.scale / p.srcW), y2: cl((cy + h / 2 - p.padY) / p.scale / p.srcH),
      });
    }
    return nms(out, iouThr == null ? 0.45 : iouThr);
  }
  return { letterbox, iou, nms, decode };
});
