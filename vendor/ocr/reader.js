/* Strip reader: finds lines of print in a picture and reads them, wherever they are and whichever way they run.
   Two small models do the work (one finds text, one reads it); both run in the page, nothing is sent anywhere.
   Usage: await StripReader.load(); const lines = await StripReader.read(source, sx, sy, sw, sh);
   Each line is { text, conf (0..1), h (letter height in source pixels) }.
   read() can be given onLine(line): it is called as each line is read, and returning true stops the read early.
   StripReader.stats holds how long the last read took. */
(function () {
  const BASE = new URL('.', document.currentScript.src).href;
  window.StripReader = window.StripReader || {};
  const DET_SIDE = 960;      // the picture is shrunk so its longer side is at most this before looking for text
  const MAX_LINES = 40;      // lines considered per picture (largest first)
  const BUDGET_MS = 260;     // time spent reading lines per picture; lines not reached are read first next time
  const WIDTHS = [64, 96, 128, 176, 240, 320, 432, 576];   // line pictures are padded to one of these widths
  const TH = 0.22;           // how sure the finder must be that a spot is print (lower finds fainter print)
  const REC_H = 48;          // height the reading model expects
  let ready = null, det = null, rec = null, dict = null;
  const stats = { det: 0, rec: 0, lines: 0, runs: 0, total: 0, provider: 'wasm' };
  let cursor = 0;
  const work = document.createElement('canvas'), small = document.createElement('canvas'), line = document.createElement('canvas');

  function load() {
    if (!ready) ready = (async () => {
      ort.env.wasm.wasmPaths = BASE; ort.env.wasm.numThreads = 1;
      // Use the graphics card where the browser offers it (much faster); otherwise the ordinary route, in a background worker.
      let gpu = false;
      try { gpu = StripReader.allowGpu !== false && !!navigator.gpu && !/iPhone|iPad|iPod/.test(navigator.userAgent) && !!(await navigator.gpu.requestAdapter()); } catch (e) {}
      const make = async providers => { const opt = { executionProviders: providers, graphOptimizationLevel: 'all' };
        return Promise.all([ort.InferenceSession.create(BASE + 'en_det.onnx', opt), ort.InferenceSession.create(BASE + 'en_rec.onnx', opt)]); };
      const triedGpu = gpu;
      if (gpu) { try { [det, rec] = await make(['webgpu']); stats.provider = 'webgpu'; } catch (e) { gpu = false; stats.gpuError = String(e && e.message || e).slice(0, 200); } }
      if (!gpu) { if (!triedGpu) ort.env.wasm.proxy = true; [det, rec] = await make(['wasm']); stats.provider = 'wasm'; }
      const txt = await (await fetch(BASE + 'en_dict.txt')).text();
      dict = [''].concat(txt.replace(/\r/g, '').split('\n').filter((l, i, a) => i < a.length - 1 || l.length)); dict.push(' ');
      // on the graphics card each picture size is slow the first time; run the usual sizes once now, out of sight
      if (stats.provider === 'webgpu') { try {
        for (const [h, w] of [[704, 960], [736, 960], [544, 960], [960, 544], [1152, 1536], [1024, 1376], [1056, 1376]]) try { await det.run({ [det.inputNames[0]]: new ort.Tensor('float32', new Float32Array(3 * h * w), [1, 3, h, w]) }); } catch (e) {}
        for (const w of WIDTHS) await rec.run({ [rec.inputNames[0]]: new ort.Tensor('float32', new Float32Array(3 * REC_H * w), [1, 3, REC_H, w]) });
      } catch (e) {} }
    })();
    ready.catch(() => { ready = null; });
    return ready;
  }

  /* Picture -> numbers the models take (blue, green, red planes; scaled as the models were trained). */
  function planes(ctx, w, h, mean, std) {
    const d = ctx.getImageData(0, 0, w, h).data, n = w * h, out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = (d[i * 4 + 2 - c] / 255 - mean[c]) / std[c];
    return out;
  }

  /* Blobs of "this is print" in the finder's output, each turned into a tilted rectangle. */
  function boxes(prob, w, h) {
    const lab = new Int32Array(w * h), found = [], stack = [];
    for (let s = 0; s < w * h; s++) {
      if (prob[s] < TH || lab[s]) continue;
      let n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sp = 0; const pts = [];
      stack.push(s); lab[s] = 1;
      while (stack.length) {
        const p = stack.pop(), x = p % w, y = (p / w) | 0; n++; sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; sp += prob[p]; pts.push(p);
        if (x > 0 && !lab[p - 1] && prob[p - 1] >= TH) { lab[p - 1] = 1; stack.push(p - 1); }
        if (x < w - 1 && !lab[p + 1] && prob[p + 1] >= TH) { lab[p + 1] = 1; stack.push(p + 1); }
        if (y > 0 && !lab[p - w] && prob[p - w] >= TH) { lab[p - w] = 1; stack.push(p - w); }
        if (y < h - 1 && !lab[p + w] && prob[p + w] >= TH) { lab[p + w] = 1; stack.push(p + w); }
      }
      if (n < 12 || sp / n < 0.4) continue;
      const mx = sx / n, my = sy / n, a = sxx / n - mx * mx, c = syy / n - my * my, b = sxy / n - mx * my;
      const ang = 0.5 * Math.atan2(2 * b, a - c), ca = Math.cos(ang), sa = Math.sin(ang);
      let u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
      for (const p of pts) { const x = p % w - mx, y = ((p / w) | 0) - my, u = x * ca + y * sa, v = -x * sa + y * ca; if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v; }
      let L = u1 - u0 + 1, H = v1 - v0 + 1; if (H < 3) continue;
      const grow = L * H * 1.7 / (2 * (L + H));            // the finder marks the core of each line; widen to cover whole letters
      const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2;
      found.push({ cx: mx + cu * ca - cv * sa, cy: my + cu * sa + cv * ca, ang, L: L + 2 * grow, H: H + 2 * grow, area: L * H });
    }
    return found.sort((p, q) => q.area - p.area).slice(0, MAX_LINES);
  }

  function decode(data, T, C) {
    let text = '', last = 0, sum = 0, n = 0;
    for (let t = 0; t < T; t++) {
      let best = 0, bp = -1; const o = t * C;
      for (let c = 0; c < C; c++) if (data[o + c] > bp) { bp = data[o + c]; best = c; }
      if (best !== 0 && best !== last) { text += dict[best] || ''; sum += bp; n++; }
      last = best;
    }
    return { text: text.trim(), conf: n ? sum / n : 0 };
  }

  /* Reads one line. Print may be upside down; `flipFirst` says which way up worked for the line before, so most
     lines need only one pass. */
  async function readLine(w, used, flipFirst) {
    const ctx = line.getContext('2d', { willReadFrequently: true });
    const base = planes(ctx, w, REC_H, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
    const run = async flip => {
      const p = base.slice();   // a fresh copy each time: the numbers are handed over to the model and cannot be reused
      if (flip) { const n = w * REC_H; for (let c = 0; c < 3; c++) for (let y = 0; y < REC_H; y++) { const o = c * n + y * w, o2 = c * n + (REC_H - 1 - y) * w; for (let x = 0; x < used; x++) p[o + x] = base[o2 + used - 1 - x]; } }
      const out = (await rec.run({ [rec.inputNames[0]]: new ort.Tensor('float32', p, [1, 3, REC_H, w]) }))[rec.outputNames[0]];
      stats.runs++;
      return Object.assign(decode(out.data, out.dims[1], out.dims[2]), { flip });
    };
    let r = await run(flipFirst);
    if (r.conf < 0.85 || r.text.length < 3) { const f = await run(!flipFirst); if (f.conf > r.conf && f.text.length >= r.text.length - 1) r = f; }
    return r;
  }

  /* Reads the print inside the given part of a video frame, image or canvas. */
  async function read(source, sx, sy, sw, sh, onLine, detSide) {
    await load(); const t0 = performance.now(); stats.runs = 0;
    work.width = Math.round(sw); work.height = Math.round(sh);
    work.getContext('2d', { willReadFrequently: true }).drawImage(source, sx, sy, sw, sh, 0, 0, work.width, work.height);
    const k = Math.min(1, (detSide || DET_SIDE) / Math.max(sw, sh)), dw = Math.max(32, Math.round(sw * k / 32) * 32), dh = Math.max(32, Math.round(sh * k / 32) * 32);
    small.width = dw; small.height = dh; const sctx = small.getContext('2d', { willReadFrequently: true });
    sctx.imageSmoothingQuality = 'high'; sctx.drawImage(work, 0, 0, dw, dh);
    const out = (await det.run({ [det.inputNames[0]]: new ort.Tensor('float32', planes(sctx, dw, dh, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]), [1, 3, dh, dw]) }))[det.outputNames[0]];
    const fx = work.width / dw, fy = work.height / dh, lines = []; const t1 = performance.now(); let flip = false;
    const found = boxes(out.data, dw, dh).filter(b => b.H * fy >= 7 && b.L * fx >= b.H * fy * 1.5), n = found.length;
    // start where the last read left off, so a strip covered in print has every line read within a few pictures
    let done = 0;
    for (let i = 0; i < n; i++) {
      if (done >= 3 && performance.now() - t1 > BUDGET_MS) break;
      const b = found[(cursor + i) % n], L = b.L * fx, H = b.H * fy; done++;
      const want = Math.max(24, Math.round(L / H * REC_H)), w = WIDTHS.find(x => x >= want) || WIDTHS[WIDTHS.length - 1], used = Math.min(want, w);
      line.width = w; line.height = REC_H; const c = line.getContext('2d', { willReadFrequently: true });
      c.imageSmoothingQuality = 'high'; c.setTransform(1, 0, 0, 1, 0, 0); c.fillStyle = '#808080'; c.fillRect(0, 0, w, REC_H);
      c.save(); c.beginPath(); c.rect(0, 0, used, REC_H); c.clip();
      c.translate(used / 2, REC_H / 2); c.scale(used / L, REC_H / H); c.rotate(-b.ang); c.translate(-b.cx * fx, -b.cy * fy); c.drawImage(work, 0, 0); c.restore();
      const r = await readLine(w, used, flip);
      if (r.conf >= 0.85) flip = r.flip;
      if (r.text.length >= 2 && r.conf >= 0.5) { const ln = { text: r.text, conf: r.conf, h: Math.round(H) }; lines.push(ln); if (onLine && onLine(ln)) break; }
    }
    cursor = n ? (cursor + done) % n : 0;
    const t2 = performance.now(); stats.det = Math.round(t1 - t0); stats.rec = Math.round(t2 - t1); stats.total = Math.round(t2 - t0); stats.lines = lines.length;
    return lines;
  }

  window.StripReader.load = load; window.StripReader.read = read; window.StripReader.stats = stats;
})();
