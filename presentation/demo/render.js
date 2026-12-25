/* Night map renderer shared by the demo page, the deck stills and the video frames.
   Terrain: Imhof-style illuminated relief at night. Fire: emitted light. Plans: cut grooves. */
(function (root) {
  const N = 64;
  const C = {
    night: [10, 13, 18], low: [12, 16, 30], high: [42, 47, 58],
    lit: [132, 140, 162], shade: [6, 5, 20],
    contour: 'rgba(200,206,222,0.11)', index: 'rgba(200,206,222,0.26)',
    groove: '#050607', edge: 'rgba(236,230,214,0.92)',
  };
  /* emission ramp for burned fuel: ember to white heat */
  const RAMP = [[0, [0, 0, 0]], [0.15, [46, 8, 3]], [0.4, [120, 26, 8]], [0.65, [196, 66, 16]], [0.85, [240, 128, 42]], [1, [255, 214, 150]]];
  function ramp(v) {
    v = Math.min(1, Math.max(0, v));
    for (let i = 1; i < RAMP.length; i++) if (v <= RAMP[i][0]) {
      const [a, ca] = RAMP[i - 1], [b, cb] = RAMP[i], t = (v - a) / (b - a);
      return ca.map((c, k) => c + (cb[k] - c) * t);
    }
    return RAMP[RAMP.length - 1][1];
  }
  const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  /* monochrome: neutral relief, light from black to white */
  function setMono(on) {
    if (!on) return;
    Object.assign(C, { low: [18, 18, 18], high: [58, 58, 58], lit: [150, 150, 150], shade: [4, 4, 4],
      contour: 'rgba(220,220,220,0.10)', index: 'rgba(220,220,220,0.24)', edge: 'rgba(245,245,245,0.95)', mono: true });
    RAMP.splice(0, RAMP.length, [0, [0, 0, 0]], [0.15, [14, 14, 14]], [0.4, [40, 40, 40]], [0.65, [72, 72, 72]], [0.85, [100, 100, 100]], [1, [128, 128, 128]]);
  }

  function bicubic(src, S) {
    /* Catmull-Rom upsampling of a 64x64 grid to SxS (cell centers at (i+.5)*S/N) */
    const out = new Float32Array(S * S), cr = (p0, p1, p2, p3, t) =>
      p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
    const g = (y, x) => src[Math.min(N - 1, Math.max(0, y)) * N + Math.min(N - 1, Math.max(0, x))];
    for (let py = 0; py < S; py++) {
      const fy = (py + 0.5) * N / S - 0.5, y = Math.floor(fy), ty = fy - y;
      for (let px = 0; px < S; px++) {
        const fx = (px + 0.5) * N / S - 0.5, x = Math.floor(fx), tx = fx - x;
        const r = [-1, 0, 1, 2].map(d => cr(g(y + d, x - 1), g(y + d, x), g(y + d, x + 1), g(y + d, x + 2), tx));
        out[py * S + px] = cr(r[0], r[1], r[2], r[3], ty);
      }
    }
    return out;
  }

  function smooth(src) {
    const out = new Float32Array(N * N), w = [1, 2, 1];
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      let s = 0, t = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = Math.min(N - 1, Math.max(0, y + dy)), xx = Math.min(N - 1, Math.max(0, x + dx)), ww = w[dy + 1] * w[dx + 1];
        s += ww * src[yy * N + xx]; t += ww;
      }
      out[y * N + x] = s / t;
    }
    return out;
  }
  function terrain(elev, S) {
    const z = bicubic(smooth(elev), S), cv = mk(S), ctx = cv.getContext('2d'), img = ctx.createImageData(S, S);
    let lo = Infinity, hi = -Infinity; for (const v of z) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const az = 315 * Math.PI / 180, alt = 38 * Math.PI / 180;
    const lx = Math.cos(alt) * Math.sin(az), ly = -Math.cos(alt) * Math.cos(az), lz = Math.sin(alt);
    const k = 18 * S / 64; /* vertical exaggeration in pixel units */
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const i = y * S + x;
      const zx = (z[y * S + Math.min(S - 1, x + 1)] - z[y * S + Math.max(0, x - 1)]) * k / 2;
      const zy = (z[Math.min(S - 1, y + 1) * S + x] - z[Math.max(0, y - 1) * S + x]) * k / 2;
      const nl = Math.hypot(zx, zy, 1), d = (-zx * lx - zy * ly + lz) / nl;
      const e = (z[i] - lo) / (hi - lo + 1e-9);
      let c = mix(C.low, C.high, Math.pow(e, 0.9));
      const flat = lz; /* shade relative to a flat surface */
      c = d >= flat ? mix(c, C.lit, Math.min(1, (d - flat) * 2.0) * (0.16 + 0.22 * e))
                    : mix(c, C.shade, Math.min(1, (flat - d) * 2.0) * 0.85);
      img.data.set([c[0], c[1], c[2], 255], 4 * i);
    }
    ctx.putImageData(img, 0, 0);
    contours(ctx, elev, S, lo, hi);
    return cv;
  }

  function isoSegments(f, n, lv, cs, off) {
    const segs = [];
    for (let y = 0; y < n - 1; y++) for (let x = 0; x < n - 1; x++) {
      const a = f[y * n + x], b = f[y * n + x + 1], c = f[(y + 1) * n + x + 1], d = f[(y + 1) * n + x];
      const p = [], t = (u, v) => (lv - u) / (v - u);
      if ((a < lv) !== (b < lv)) p.push([x + t(a, b), y]);
      if ((b < lv) !== (c < lv)) p.push([x + 1, y + t(b, c)]);
      if ((d < lv) !== (c < lv)) p.push([x + t(d, c), y + 1]);
      if ((a < lv) !== (d < lv)) p.push([x, y + t(a, d)]);
      for (let i = 0; i + 1 < p.length; i += 2)
        segs.push([(p[i][0] + off) * cs, (p[i][1] + off) * cs, (p[i + 1][0] + off) * cs, (p[i + 1][1] + off) * cs]);
    }
    return segs;
  }
  function contours(ctx, elev, S, lo, hi) {
    const n = 128, z = bicubic(elev, n), cs = S / n;
    const step = (hi - lo) / 22;
    for (let i = 1; i < 22; i++) {
      const lv = lo + i * step, idx = i % 5 === 0;
      ctx.strokeStyle = idx ? C.index : C.contour; ctx.lineWidth = Math.max(0.7, S / 900) * (idx ? 1.5 : 1);
      ctx.beginPath();
      for (const [x1, y1, x2, y2] of isoSegments(z, n, lv, cs, 0.5)) { ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); }
      ctx.stroke();
    }
  }

  /* light emitted by burned fuel (consumed in [0, ~0.83]) or by the active front */
  function light(field, S, { gain = 1, hot = false, thr = 0.1 } = {}) {
    const small = mk(N), sx = small.getContext('2d'), im = sx.createImageData(N, N);
    for (let k = 0; k < N * N; k++) {
      const f = field[k];
      let v = f >= thr * 0.5 ? 0.25 + 0.6 * (f - thr * 0.5) / 0.78 : 0;
      v = Math.min(1, v * gain);
      if (hot) v = f >= 0.05 ? 0.75 + 0.25 * Math.min(1, f / 0.7) : 0;
      let c = ramp(v);
      if (hot && C.mono && v > 0) c = [150, 150, 150];
      im.data.set([c[0], c[1], c[2], 255], 4 * k);
    }
    sx.putImageData(im, 0, 0);
    const cv = mk(S), ctx = cv.getContext('2d');
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(small, 0, 0, S, S);
    return cv;
  }

  function compose(ctx, S, base, lightCv, glowScale = 1) {
    ctx.drawImage(base, 0, 0, S, S);
    if (!lightCv) return;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.filter = `blur(${(S / 64) * 1.2 * glowScale}px)`; ctx.globalAlpha = 0.55; ctx.drawImage(lightCv, 0, 0);
    ctx.filter = `blur(${(S / 64) * 6 * glowScale}px)`; ctx.globalAlpha = 0.35; ctx.drawImage(lightCv, 0, 0);
    ctx.filter = 'none'; ctx.globalAlpha = 0.8; ctx.drawImage(lightCv, 0, 0);
    ctx.restore();
  }

  /* a plan as grooves cut into the land: dark cells, a thin light edge on the outline only */
  function grooves(ctx, S, mask, { edge = C.edge, fill = C.groove, width = null, alpha = 1 } = {}) {
    const cs = S / N; ctx.save(); ctx.globalAlpha = alpha;
    if (fill) {
      ctx.fillStyle = fill;
      for (let k = 0; k < N * N; k++) if (mask[k]) ctx.fillRect((k % N) * cs, Math.floor(k / N) * cs, cs + 0.5, cs + 0.5);
    }
    ctx.strokeStyle = edge; ctx.lineWidth = width || Math.max(1, S / 480); ctx.lineCap = 'square';
    ctx.beginPath();
    const m = (y, x) => y >= 0 && y < N && x >= 0 && x < N && mask[y * N + x];
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if (m(y, x)) {
      const X = x * cs, Y = y * cs;
      if (!m(y - 1, x)) { ctx.moveTo(X, Y); ctx.lineTo(X + cs, Y); }
      if (!m(y + 1, x)) { ctx.moveTo(X, Y + cs); ctx.lineTo(X + cs, Y + cs); }
      if (!m(y, x - 1)) { ctx.moveTo(X, Y); ctx.lineTo(X, Y + cs); }
      if (!m(y, x + 1)) { ctx.moveTo(X + cs, Y); ctx.lineTo(X + cs, Y + cs); }
    }
    ctx.stroke(); ctx.restore();
  }

  /* the model's promise as a dashed line where its predicted burn crosses the threshold */
  function promiseLine(ctx, S, field, color, thr = 0.1) {
    const cs = S / N; ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = Math.max(1.5, S / 320);
    ctx.setLineDash([S / 110, S / 160]); ctx.lineCap = 'round';
    ctx.shadowColor = 'rgba(0,0,0,0.85)'; ctx.shadowBlur = S / 160;
    ctx.beginPath();
    for (const [x1, y1, x2, y2] of isoSegments(field, N, thr, cs, 0.5)) { ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); }
    ctx.stroke(); ctx.restore();
  }

  /* cells too close to the fire to treat */
  function closedZone(ctx, S, eligible) {
    const cs = S / N; ctx.save(); ctx.fillStyle = 'rgba(236,230,214,0.07)';
    for (let k = 0; k < N * N; k++) if (!eligible[k]) ctx.fillRect((k % N) * cs, Math.floor(k / N) * cs, cs, cs);
    ctx.restore();
  }

  function mk(S) {
    if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(S, S);
    const c = document.createElement('canvas'); c.width = c.height = S; return c;
  }

  root.NightMap = { setMono, terrain, light, compose, grooves, promiseLine, closedZone, ramp, colors: C };
})(typeof window !== 'undefined' ? window : globalThis);
